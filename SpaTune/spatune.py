"""High-level SpaTune user interface backed by the exact frozen scientific core."""

from __future__ import annotations

import random

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import PCA
from torch_geometric.utils import coalesce

from ._core.adapter import ACMInputGAT, spatial_channels
from ._core.backbone import utils as bb_utils
from ._core.backbone.genenet import obtain_genenet
from ._core.backbone.spot_model import SPOT, SignedProteinSPOT
from ._core.backbone.svg_select import signed_low_pass_enhancement
from ._core.bridge import build_expression_block, fuse_representation
from ._core.readout import run_exact_readout
from .sparse_model import amplify_markers_spatune, train_fast_dual_spatune, train_sparse_spatune


def _is_count_like(x_mat) -> bool:
    arr = x_mat.data if sparse.issparse(x_mat) else np.asarray(x_mat).ravel()
    if arr.size == 0:
        return True
    sample = arr[: min(len(arr), 50_000)]
    if np.any(sample < 0):
        return False
    return bool(np.nanmax(sample) > 25.0 or np.allclose(sample, np.round(sample), atol=1e-4))


class SpaTune:
    """Unsupervised frequency-adaptive dual-graph learning framework for spatial omics."""

    def __init__(
        self,
        adata: ad.AnnData,
        modality: str = "transcriptomics",
        spatial_key: str = "spatial",
        k: int | None = None,
        rad_cutoff: float | None = None,
        n_top_genes: int = 3000,
        csvg: float = 1e-4,
        louvain_resolution: float = 0.6,
        gene_corr_threshold: float = 0.5,
        max_fourier_modes: int | None = None,
        discard_gene_modes: int | None = None,
        c_gene: float = 0.05,
        c_spot: float | None = None,
        hidden_dim: int = 256,
        latent_dim: int = 30,
        pca_dim: int | None = None,
        high_scale: float = 0.5,
        rho_spec: float = 20.0,
        lr: float = 1e-3,
        epochs: int = 600,
        z_scale: float = 1.0,
        ablation: str | None = None,
        engine: str = "auto",
        sparse_threshold: int = 100_000,
        device: str | torch.device = "auto",
        seed: int = 0,
    ):
        self.raw_adata = adata
        self.modality = modality
        self.spatial_key = spatial_key
        self.k = k
        self.rad_cutoff = rad_cutoff
        self.n_top_genes = n_top_genes
        self.csvg = csvg
        self.louvain_resolution = louvain_resolution
        self.gene_corr_threshold = gene_corr_threshold
        self.max_fourier_modes = (
            max_fourier_modes if max_fourier_modes is not None else (1500 if rad_cutoff is not None else 1024)
        )
        self.discard_gene_modes = (
            discard_gene_modes if discard_gene_modes is not None else (3 if rad_cutoff is not None else 10)
        )
        self.c_gene = c_gene
        self.c_spot = c_spot if c_spot is not None else (0.005 if rad_cutoff is not None else 0.05)
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.pca_dim = pca_dim if pca_dim is not None else 30
        self.high_scale = high_scale
        self.rho_spec = rho_spec
        self.lr = lr
        self.epochs = epochs
        self.z_scale = z_scale
        self.ablation = ablation
        self.engine = engine
        self.sparse_threshold = sparse_threshold
        self.seed = seed

        self.device_spec = device
        if device == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            dev_req = torch.device(device)
            # Exact PyG GATv2 + torch.spmm core runs on CUDA or CPU; sparse engine supports MPS directly
            self.device = torch.device("cpu") if dev_req.type == "mps" else dev_req

        self.model = None
        self.loss_history: list[float] = []

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def train(self, verbose: bool = True) -> ad.AnnData:
        """Run exact SpaTune preprocessing, dual-graph GFT, and frequency-adaptive training."""
        self._set_seed()
        a_in = self.raw_adata.copy()
        if not sparse.issparse(a_in.X):
            a_in.X = sparse.csr_matrix(np.asarray(a_in.X))
        else:
            a_in.X = a_in.X.tocsr()
        a_in.var_names_make_unique()
        if not a_in.obs_names.is_unique:
            a_in.obs_names_make_unique()

        coords = np.asarray(a_in.obsm[self.spatial_key], dtype=np.float64).copy()
        if coords.shape[1] == 3 and self.z_scale != 1.0:
            coords[:, 2] *= self.z_scale
        a_in.obsm["spatial"] = coords

        use_sparse = (self.engine in ("sparse", "fast_dual")) or (
            self.engine == "auto" and a_in.n_obs > self.sparse_threshold
        )
        if use_sparse:
            return self._train_sparse(a_in, coords, verbose=verbose)

        if self.modality == "proteomics":
            return self._train_exact_proteomics(a_in, coords, verbose=verbose)
        return self._train_exact_transcriptomics(a_in, coords, verbose=verbose)

    def _train_sparse(self, a_in: ad.AnnData, coords: np.ndarray, verbose: bool) -> ad.AnnData:
        """Exact HPC sparse dual-graph engine for 100k+ spatial atlases."""
        import scanpy as sc

        work = a_in.copy()
        if self.modality != "proteomics" and _is_count_like(work.X):
            if work.n_vars > self.n_top_genes:
                sc.pp.filter_genes(work, min_cells=max(3, work.n_obs // 2000))
                n_top = min(self.n_top_genes, work.n_vars)
                sc.pp.highly_variable_genes(work, flavor="seurat_v3", n_top_genes=n_top, subset=True)
            sc.pp.normalize_total(work, target_sum=1e4)
            sc.pp.log1p(work)

        x_dense = work.X.toarray().astype(np.float32) if sparse.issparse(work.X) else np.asarray(work.X, dtype=np.float32)
        n_pcs = min(50, x_dense.shape[0] - 1, x_dense.shape[1] - 1)
        pca_obj = PCA(n_components=n_pcs, svd_solver="randomized", random_state=self.seed).fit(x_dense)
        pcs = pca_obj.transform(x_dense).astype(np.float32)
        store_recon = (work.n_obs * work.n_vars) <= 60_000_000
        if not store_recon:
            del x_dense

        if self.engine == "fast_dual":
            ep_fd = 240 if self.epochs == 600 else self.epochs
            lr_fd = 1.8e-3 if self.lr == 1e-3 else self.lr
            z_np, alpha_np, graphs, self.loss_history = train_fast_dual_spatune(
                pcs=pcs,
                xy=coords,
                k=self.k or 8,
                hid_dim=128,
                lat_dim=36,
                high_scale=0.55 if self.high_scale == 0.5 else self.high_scale,
                epochs=ep_fd,
                lr=lr_fd,
                ablation=self.ablation,
                device=self.device_spec,
                seed=self.seed,
                verbose=verbose,
            )
            self._fast_dual_graphs = graphs
            work.obsm["X_spatune"] = z_np
            work.obsm["X_spatune_joint"] = z_np
            work.obsm["spatune_freq_weights"] = alpha_np
            if store_recon:
                nbr_idx, w_prun, w_full = graphs
                work.layers["spatune_reconstructed"] = amplify_markers_spatune(
                    x_dense, alpha_np, nbr_idx, w_prun, w_full, device=self.device_spec
                )
            return work

        ep_sparse = min(self.epochs, 200) if self.engine == "auto" else self.epochs
        lr_sparse = 2.0e-3 if self.lr == 1e-3 else self.lr
        z_np, alpha_np, rec_pcs, self.loss_history = train_sparse_spatune(
            pcs=pcs,
            xy=coords,
            k=self.k or 10,
            hid_dim=128,
            lat_dim=36,
            epochs=ep_sparse,
            lr=lr_sparse,
            ablation=self.ablation,
            device=self.device_spec,
            seed=self.seed,
            verbose=verbose,
        )
        work.obsm["X_spatune"] = z_np
        work.obsm["X_spatune_joint"] = z_np
        work.obsm["spatune_freq_weights"] = alpha_np
        if store_recon:
            rec_expr = pca_obj.inverse_transform(rec_pcs)
            if self.modality != "proteomics":
                rec_expr = np.maximum(rec_expr, 0.0)
            work.layers["spatune_reconstructed"] = rec_expr.astype(np.float32)
        return work

    def _train_exact_transcriptomics(self, a_in: ad.AnnData, coords: np.ndarray, verbose: bool) -> ad.AnnData:
        """Exact frozen production transcriptomics pipeline (rna3000_v673 / raw_dlpfc_v683)."""
        import scanpy as sc

        obs_df = a_in.obs.copy()
        is_counts = _is_count_like(a_in.X)
        if is_counts and a_in.n_vars > 30:
            bb_utils.prefilter_genes(a_in, min_cells=3)

        expr_block, _ = build_expression_block(a_in.X, n_components=self.pca_dim, is_counts=is_counts)
        selected_budget = min(self.n_top_genes, a_in.n_vars)

        if selected_budget < a_in.n_vars:
            if is_counts:
                b, raw = bb_utils.svg(
                    a_in.copy(),
                    svg_method="gft_top",
                    n_top=selected_budget,
                    csvg=self.csvg,
                    smoothing=True,
                )
                b = b.copy()
            else:
                work = a_in.copy()
                gene_df = bb_utils.rank_gene_smooth(
                    work,
                    spatial_info="spatial",
                    ratio_low_freq=1,
                    ratio_high_freq=1,
                    ratio_neighbors=1,
                    filter_peaks=True,
                    S=6,
                    _allow_unused_knee_none=True,
                )
                svg_list = gene_df.index[:selected_budget].tolist()
                b = work[:, svg_list].copy()
                raw = b.copy()
                bb_utils.low_pass_enhancement(
                    b,
                    ratio_low_freq=15,
                    c=self.csvg,
                    spatial_info="spatial",
                    ratio_neighbors=0.3,
                    inplace=True,
                )
        else:
            # Targeted spatial panel (G <= n_top_genes): retain all QC-passing genes without SVG ranking
            b = a_in.copy()
            if is_counts:
                sc.pp.normalize_total(b)
                sc.pp.log1p(b)
            raw = b.copy()
            bb_utils.low_pass_enhancement(
                b,
                ratio_low_freq=15,
                c=self.csvg,
                spatial_info="spatial",
                ratio_neighbors=0.3,
                inplace=True,
            )

        use_sparse_gft = (self.rad_cutoff is None) and (b.n_obs > 5000)
        if self.rad_cutoff is not None:
            bb_utils.obtain_spotnet(b, knn_method="Radius", rad_cutoff=self.rad_cutoff)
        elif use_sparse_gft:
            bb_utils.obtain_spotnet_sparse(b, k_cutoff=self.k or 6)
        else:
            bb_utils.obtain_spotnet(b, knn_method="KNN", k_cutoff=self.k or 6, prune=True)

        g_sig = min(self.max_fourier_modes, max(2, b.n_obs - 1))
        gf, ge, _ = bb_utils.f2s_gene(b, gene_signal=g_sig, c1=self.c_gene, fast_mode=(not use_sparse_gft))
        np.random.seed(self.seed)
        obtain_genenet(b, cut=self.gene_corr_threshold, verbose=verbose)
        mid = min(self.discard_gene_modes, max(0, b.n_vars - 4))
        s_sig = min(self.max_fourier_modes, b.n_vars)
        sf, se, _ = bb_utils.f2s_spot(b, spot_signal=s_sig, middle=mid, c2=self.c_spot)
        self._set_seed()
        bb_utils.obtain_pre_spotnet(b, raw, res_pre=self.louvain_resolution)

        u_raw = raw[b.obs_names, b.var_names].X
        u_raw = np.asarray(u_raw.toarray() if sparse.issparse(u_raw) else u_raw, dtype=np.float32)
        s_smooth = np.asarray(b.X.toarray() if sparse.issparse(b.X) else b.X, dtype=np.float32)

        k_pca = min(self.pca_dim, u_raw.shape[0] - 1, u_raw.shape[1])
        pc = PCA(n_components=k_pca, svd_solver="randomized", random_state=self.seed).fit(u_raw.astype(np.float64))
        u_pcs = pc.transform(u_raw.astype(np.float64))
        u_scale = float(np.sqrt(np.mean(u_pcs * u_pcs))) + 1e-12
        u_feat = (u_pcs / u_scale).astype(np.float32)

        out = self._fit_spot_acm(
            b=b,
            u_raw=u_raw,
            s_smooth=s_smooth,
            u_feat=u_feat,
            expr_block=expr_block,
            gf=gf,
            ge=ge,
            sf=sf,
            se=se,
            signed=False,
            verbose=verbose,
        )
        out.obs = obs_df.reindex(out.obs_names)
        return out

    def _train_exact_proteomics(self, a_in: ad.AnnData, coords: np.ndarray, verbose: bool) -> ad.AnnData:
        """Exact frozen production multiplexed spatial proteomics pipeline (protein_signed_preflight_v707)."""
        obs_df = a_in.obs.copy()
        x_raw = a_in.X.toarray() if sparse.issparse(a_in.X) else np.asarray(a_in.X)
        x_raw = np.asarray(x_raw, dtype=np.float64)
        if np.any(x_raw < -1e-6):
            # Already signed standardized fluorescence intensities (e.g. HuBMAP CODEX v718)
            x_std = x_raw.astype(np.float32)
        else:
            col_std = x_raw.std(axis=0, keepdims=True)
            col_std = np.where(col_std > 1e-8, col_std, 1.0)
            x_std = ((x_raw - x_raw.mean(axis=0, keepdims=True)) / col_std).astype(np.float32)

        work = ad.AnnData(
            X=sparse.csr_matrix(x_std),
            obs=pd.DataFrame(index=a_in.obs_names),
            var=pd.DataFrame(index=a_in.var_names),
            obsm={"spatial": coords},
        )
        raw = work.copy()
        b = work.copy()

        expr_block, _ = build_expression_block(x_std, n_components=min(self.pca_dim, x_std.shape[1]), is_counts=False)
        signed_low_pass_enhancement(
            b,
            ratio_low_freq=15,
            c=self.csvg,
            spatial_info="spatial",
            ratio_neighbors=0.3,
            inplace=True,
        )

        use_sparse_gft = (self.rad_cutoff is None) and (b.n_obs > 5000)
        if self.rad_cutoff is not None:
            bb_utils.obtain_spotnet(b, knn_method="Radius", rad_cutoff=self.rad_cutoff)
        elif use_sparse_gft:
            bb_utils.obtain_spotnet_sparse(b, k_cutoff=self.k or 6)
        else:
            bb_utils.obtain_spotnet(b, knn_method="KNN", k_cutoff=self.k or 6, prune=True)

        g_sig = min(self.max_fourier_modes, max(2, b.n_obs - 1))
        gf, ge, _ = bb_utils.f2s_gene(b, gene_signal=g_sig, c1=self.c_gene, fast_mode=(not use_sparse_gft))
        np.random.seed(self.seed)
        obtain_genenet(b, cut=self.gene_corr_threshold, verbose=verbose)
        mid = min(self.discard_gene_modes, max(0, b.n_vars - 4))
        s_sig = min(self.max_fourier_modes, b.n_vars)
        sf, se, _ = bb_utils.f2s_spot(b, spot_signal=s_sig, middle=mid, c2=self.c_spot)
        self._set_seed()
        bb_utils.obtain_pre_spotnet(b, raw, res_pre=self.louvain_resolution)

        s_smooth = np.asarray(b.X.toarray() if sparse.issparse(b.X) else b.X, dtype=np.float32)
        k_pca = min(self.pca_dim, x_std.shape[0] - 1, x_std.shape[1])
        u_pcs = PCA(n_components=k_pca, svd_solver="full").fit_transform(x_std.astype(np.float64))
        u_scale = float(np.sqrt(np.mean(u_pcs * u_pcs))) + 1e-12
        u_feat = (u_pcs / u_scale).astype(np.float32)

        out = self._fit_spot_acm(
            b=b,
            u_raw=x_std,
            s_smooth=s_smooth,
            u_feat=u_feat,
            expr_block=expr_block,
            gf=gf,
            ge=ge,
            sf=sf,
            se=se,
            signed=True,
            verbose=verbose,
        )
        out.obs = obs_df.reindex(out.obs_names)
        return out

    def _fit_spot_acm(
        self,
        b: ad.AnnData,
        u_raw: np.ndarray,
        s_smooth: np.ndarray,
        u_feat: np.ndarray,
        expr_block: np.ndarray,
        gf: np.ndarray,
        ge: np.ndarray,
        sf: np.ndarray,
        se: np.ndarray,
        signed: bool,
        verbose: bool,
    ) -> ad.AnnData:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False

        dev = self.device
        data_cpu = bb_utils.Transfer_pytorch_Data(b, "cpu", ["spotnet", "spotnet_cluster"])
        edges_cpu = [coalesce(d.edge_index, num_nodes=b.n_obs).flip(0) for d in data_cpu]

        # Initialize identically on CPU RNG first (matching frozen training_core), then migrate to device
        self._set_seed()
        spot_cls = SignedProteinSPOT if signed else SPOT
        model = spot_cls(
            dim=b.n_vars,
            dims_spot=[sf.shape[1], self.hidden_dim, self.latent_dim],
            device="cpu",
            cluster=True,
        )
        low_cpu, high_cpu = spatial_channels(edges_cpu[0], b.n_obs)

        self._set_seed()
        model.GATE_spot = ACMInputGAT(
            model.GATE_spot,
            torch.as_tensor(u_feat, dtype=torch.float32, device="cpu"),
            low_cpu,
            high_cpu,
            latent_dim=self.latent_dim,
            high_scale=self.high_scale,
            ablation=self.ablation,
        )
        model = model.to(dev)

        gf_t = torch.as_tensor(gf, dtype=torch.float32, device=dev)
        ge_t = torch.as_tensor(ge, dtype=torch.float32, device=dev)
        sf_t = torch.as_tensor(sf, dtype=torch.float32, device=dev)
        se_t = torch.as_tensor(se, dtype=torch.float32, device=dev)
        s_t = torch.as_tensor(s_smooth, dtype=torch.float32, device=dev)
        edges = [e.to(dev) for e in edges_cpu]
        args = (gf_t, ge_t, sf_t, se_t, *edges)

        self._set_seed()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=0.0)
        self.loss_history = []

        for epoch in range(1, self.epochs + 1):
            model.train()
            optimizer.zero_grad()
            res, _, z, spectral = model(*args)
            loss_expr = F.mse_loss(res, s_t)
            loss_spec = F.mse_loss(spectral, sf_t)
            loss = loss_expr + self.rho_spec * loss_spec
            loss.backward()
            optimizer.step()
            self.loss_history.append(float(loss.detach().cpu()))
            if verbose and (epoch == 1 or epoch % 100 == 0 or epoch == self.epochs):
                print(f"[SpaTune] Epoch {epoch:4d}/{self.epochs} | loss={self.loss_history[-1]:.5f}")

        self.model = model.eval()
        with torch.no_grad():
            rec, _, z_out, _ = self.model(*args)
            freq_w = self.model.GATE_spot.get_frequency_weights()

        z_np = z_out.detach().cpu().numpy().astype(np.float32)
        if self.ablation in ("low_only", "high_only"):
            y_joint = z_np.copy()
        elif signed:
            k_prot = min(20, z_np.shape[0] - 1, z_np.shape[1])
            y_joint = PCA(n_components=k_prot, random_state=42).fit_transform(z_np).astype(np.float32)
        else:
            y_joint_64, _ = fuse_representation(z_np, expr_block, learned_weight=0.8)
            y_joint = y_joint_64.astype(np.float32)

        out = ad.AnnData(
            X=sparse.csr_matrix(u_raw) if not signed else u_raw.copy(),
            obs=pd.DataFrame(index=b.obs_names.copy()),
            var=pd.DataFrame(index=b.var_names.copy()),
            obsm={
                self.spatial_key: np.asarray(b.obsm["spatial"]).copy(),
                "X_spatune": z_np,
                "X_spatune_joint": y_joint,
                "spatune_freq_weights": freq_w.detach().cpu().numpy().astype(np.float32),
            },
            layers={
                "spatune_reconstructed": rec.detach().cpu().numpy().astype(np.float32),
            },
        )
        return out

    def cluster(
        self,
        adata: ad.AnnData,
        n_clusters: int | None = None,
        method: str = "auto",
        refine: bool = True,
        k_ref: int | None = None,
        resolution: float = 0.8,
        key_added: str = "spatune_domain",
    ) -> ad.AnnData:
        """Run exact 5-seed EEE BIC-selected initial clustering + guard + 5-seed subsampling gate."""
        y_mat = adata.obsm["X_spatune_joint"]
        coords = np.asarray(adata.obsm[self.spatial_key], dtype=np.float64)
        obs_ids = adata.obs_names.astype(str).to_numpy()
        heads = run_exact_readout(
            y=y_mat,
            coords=coords,
            obs_ids=obs_ids,
            n_clusters=n_clusters,
            method=method,
            refine=refine,
            k_ref=k_ref,
            resolution=resolution,
            proteomics_mode=(self.modality == "proteomics"),
            seed=self.seed,
        )
        adata.obs[f"{key_added}_initial"] = heads["raw"].astype(str)
        adata.obs[f"{key_added}_raw"] = heads["raw"].astype(str)
        adata.obs[f"{key_added}_guard"] = heads["guard"].astype(str)
        adata.obs[key_added] = heads["gate"].astype(str)
        return adata
