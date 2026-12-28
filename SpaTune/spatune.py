"""High-level SpaTune user interface backed by the unified spectral and sparse scientific core."""

from __future__ import annotations

import random
import warnings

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
from .sparse_model import (
    VALID_SPARSE_ABLATIONS,
    _normalize_sparse_ablation,
    train_sparse_spatune,
)


def _is_count_like(x_mat) -> bool:
    arr = x_mat.data if sparse.issparse(x_mat) else np.asarray(x_mat).ravel()
    if arr.size == 0:
        return True
    sample = arr[: min(len(arr), 50_000)]
    if np.any(sample < 0):
        return False
    return bool(np.nanmax(sample) > 25.0 or np.allclose(sample, np.round(sample), atol=1e-4))


def _build_reconstructed_layer(
    rec_pcs: np.ndarray,
    components: np.ndarray,
    pca_mean: np.ndarray,
    modality: str = "transcriptomics",
    dense_limit: int = 60_000_000,
    chunk_size: int = 10_000,
) -> np.ndarray | sparse.csr_matrix:
    """Reconstruct expression layer as dense float32 (<=60M entries) or chunked CSR (>60M entries)."""
    rec_pcs_32 = np.asarray(rec_pcs, dtype=np.float32)
    comp_32 = np.asarray(components, dtype=np.float32)
    mean_32 = np.asarray(pca_mean, dtype=np.float32)
    n_obs = rec_pcs_32.shape[0]
    n_vars = comp_32.shape[1]

    if n_obs * n_vars <= dense_limit:
        rec_expr = rec_pcs_32 @ comp_32 + mean_32
        if modality != "proteomics":
            np.maximum(rec_expr, 0.0, out=rec_expr)
        return rec_expr.astype(np.float32, copy=False)

    chunks: list[sparse.csr_matrix] = []
    for start in range(0, n_obs, chunk_size):
        stop = min(start + chunk_size, n_obs)
        block = rec_pcs_32[start:stop] @ comp_32 + mean_32
        if modality != "proteomics":
            np.maximum(block, 0.0, out=block)
            block[block < 1e-3] = 0.0
        else:
            block[np.abs(block) < 1e-3] = 0.0
        chunks.append(sparse.csr_matrix(block.astype(np.float32, copy=False)))
    return sparse.vstack(chunks, format="csr")


class SpaTune:
    """Unsupervised frequency-adaptive dual-graph learning framework for spatial omics."""

    def __init__(
        self,
        adata: ad.AnnData,
        modality: str = "transcriptomics",
        spatial_key: str = "spatial",
        section_key: str | None = None,
        k: int | None = None,
        rad_cutoff: float | None = None,
        n_top_genes: int = 3000,
        gene_selection: str = "gft",
        gene_graph: str = "threshold",
        pre_smooth: bool = True,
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
        ablation_mode: str | None = None,
        engine: str = "auto",
        sparse_threshold: int = 100_000,
        allow_large_dense_eigh: bool = False,
        device: str | torch.device = "auto",
        seed: int = 0,
    ):
        """Initialize SpaTune model configuration.

        Supports standalone single-frequency ablations (``"low_only"``, ``"high_only"``) across
        both engines, plus strictly controlled single-factor sparse ablations
        (``"full"``, ``"fixed_gate"``, ``"no_high"``, ``"no_pruned_graph"``, ``"no_align_loss"``)
        when ``engine="sparse"``.

        Multi-slice stacks can be modeled either as full 3D volumetric tissue (``section_key=None``
        with 3D ``(x, y, z)`` coordinates) or as a disconnected within-slice 2D baseline
        (``section_key="slice_ID"``, which restricts spatial graphs, block-diagonal 2D GFT modes,
        preprocessing, and spatial label refinement strictly within each 2D section).
        """
        if engine not in ("auto", "spectral", "sparse"):
            raise ValueError(f"Unsupported engine {engine!r}. Choose from 'auto', 'spectral', or 'sparse'.")
        norm_ablation = _normalize_sparse_ablation(ablation=ablation, ablation_mode=ablation_mode)
        if gene_selection not in ("gft", "variance"):
            raise ValueError(f"Unsupported gene_selection {gene_selection!r}. Choose from 'gft' or 'variance'.")
        if gene_graph not in ("threshold", "knn"):
            raise ValueError(f"Unsupported gene_graph {gene_graph!r}. Choose from 'threshold' or 'knn'.")

        self.raw_adata = adata
        self.modality = modality
        self.spatial_key = spatial_key
        self.section_key = section_key
        self.k = k
        self.rad_cutoff = rad_cutoff
        self.n_top_genes = n_top_genes
        self.gene_selection = gene_selection
        self.gene_graph = gene_graph
        self.pre_smooth = bool(pre_smooth)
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
        self.ablation = norm_ablation
        self.engine = engine
        self.sparse_threshold = sparse_threshold
        self.allow_large_dense_eigh = bool(allow_large_dense_eigh)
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
        """Run SpaTune preprocessing, dual-graph spectral/sparse encoding, and frequency-adaptive training."""
        self._set_seed()
        a_in = self.raw_adata.copy()
        if not sparse.issparse(a_in.X):
            a_in.X = sparse.csr_matrix(np.asarray(a_in.X))
        else:
            a_in.X = a_in.X.tocsr()
        a_in.var_names_make_unique()
        if not a_in.obs_names.is_unique:
            a_in.obs_names_make_unique()
        if self.section_key is not None and self.section_key not in a_in.obs:
            raise KeyError(f"section_key {self.section_key!r} not found in adata.obs")

        coords = np.asarray(a_in.obsm[self.spatial_key], dtype=np.float64).copy()
        if coords.shape[1] == 3 and self.z_scale != 1.0:
            coords[:, 2] *= self.z_scale
        a_in.obsm["spatial"] = coords
        if self.spatial_key != "spatial":
            a_in.obsm[self.spatial_key] = coords.copy()

        use_sparse = (self.engine == "sparse") or (
            self.engine == "auto" and a_in.n_obs > self.sparse_threshold
        )
        if use_sparse:
            return self._train_sparse(a_in, coords, verbose=verbose)

        if self.ablation is not None and self.ablation not in ("low_only", "high_only"):
            raise ValueError(
                f"Single-factor sparse ablation {self.ablation!r} requires engine='sparse' "
                f"(valid spectral ablations: None, 'full', 'low_only', 'high_only'; "
                f"valid sparse ablations: {VALID_SPARSE_ABLATIONS})."
            )
        if self.rad_cutoff is not None and self.section_key is None:
            bb_utils.check_dense_eigh_memory(
                a_in.n_obs,
                allow_large_dense=self.allow_large_dense_eigh,
                context="Radius-graph dense spectral eigendecomposition",
            )

        if self.modality == "proteomics":
            return self._train_exact_proteomics(a_in, coords, verbose=verbose)
        return self._train_exact_transcriptomics(a_in, coords, verbose=verbose)

    def _train_sparse(self, a_in: ad.AnnData, coords: np.ndarray, verbose: bool) -> ad.AnnData:
        """Scalable sparse k-NN dual-graph engine for >10^5 spatial atlases."""
        import scanpy as sc

        work = a_in.copy()
        work.obsm["spatial"] = coords.copy()
        if self.spatial_key != "spatial":
            work.obsm[self.spatial_key] = coords.copy()
        if sparse.issparse(work.X):
            if work.X.nnz == 0 or float(np.max(np.abs(work.X.data))) == 0.0:
                raise ValueError("Input expression matrix contains all zeros")
        else:
            x_chk = np.asarray(work.X)
            if x_chk.size == 0 or float(np.max(np.abs(x_chk))) == 0.0:
                raise ValueError("Input expression matrix contains all zeros")
        is_counts = _is_count_like(work.X)
        if self.modality != "proteomics":
            if is_counts:
                if work.n_vars > self.n_top_genes:
                    sc.pp.filter_genes(work, min_cells=max(3, work.n_obs // 2000))
                    if work.n_vars == 0:
                        raise ValueError(
                            "No genes remain after gene filtering (n_vars == 0); "
                            "check expression sparsity or min_cells threshold."
                        )
                    if work.n_vars > self.n_top_genes:
                        sc.pp.highly_variable_genes(
                            work,
                            flavor="seurat_v3",
                            n_top_genes=self.n_top_genes,
                            subset=True,
                        )
                        if work.n_vars > self.n_top_genes:
                            work = work[:, : self.n_top_genes].copy()
                sc.pp.normalize_total(work, target_sum=1e4)
                sc.pp.log1p(work)
            elif work.n_vars > self.n_top_genes:
                sc.pp.filter_genes(work, min_cells=max(1, min(3, work.n_obs // 2000)))
                if work.n_vars == 0:
                    raise ValueError(
                        "No genes remain after gene filtering (n_vars == 0); "
                        "check expression sparsity or min_cells threshold."
                    )
                if work.n_vars > self.n_top_genes:
                    try:
                        sc.pp.highly_variable_genes(
                            work,
                            flavor="seurat",
                            n_top_genes=self.n_top_genes,
                            subset=True,
                        )
                    except Exception:
                        x_csr = work.X.tocsr()
                        n_o = max(x_csr.shape[0], 1)
                        mu = np.asarray(x_csr.sum(axis=0)).ravel() / n_o
                        x_sq = x_csr.copy()
                        x_sq.data = x_sq.data ** 2
                        var = np.asarray(x_sq.sum(axis=0)).ravel() / n_o - mu ** 2
                        top_idx = np.argsort(-np.nan_to_num(var, nan=-1.0))[: self.n_top_genes]
                        work = work[:, np.sort(top_idx)].copy()
                    if work.n_vars > self.n_top_genes:
                        work = work[:, : self.n_top_genes].copy()

        x_dense = (
            work.X.toarray().astype(np.float32)
            if sparse.issparse(work.X)
            else np.asarray(work.X, dtype=np.float32)
        )
        if self.modality == "proteomics" and not np.any(x_dense < -1e-6):
            col_std = x_dense.std(axis=0, keepdims=True)
            col_std = np.where(col_std > 1e-8, col_std, 1.0)
            x_dense = ((x_dense - x_dense.mean(axis=0, keepdims=True)) / col_std).astype(np.float32)
            work.X = sparse.csr_matrix(x_dense)

        n_pcs = max(1, min(50, x_dense.shape[0] - 1, x_dense.shape[1] - 1))
        pca_obj = PCA(n_components=n_pcs, svd_solver="randomized", random_state=self.seed)
        pcs = pca_obj.fit_transform(x_dense).astype(np.float32)
        components = pca_obj.components_.astype(np.float32, copy=True)
        pca_mean = pca_obj.mean_.astype(np.float32, copy=True)
        del x_dense

        ep_sparse = min(self.epochs, 200) if self.engine == "auto" else self.epochs
        lr_sparse = 2.0e-3 if self.lr == 1e-3 else self.lr
        sections_arr = (
            work.obs[self.section_key].astype(str).to_numpy()
            if self.section_key is not None
            else None
        )
        z_np, alpha_np, rec_pcs, self.loss_history = train_sparse_spatune(
            pcs=pcs,
            xy=coords,
            k=self.k or 10,
            hid_dim=128,
            lat_dim=36,
            epochs=ep_sparse,
            lr=lr_sparse,
            ablation=self.ablation,
            sections=sections_arr,
            observation_ids=work.obs_names.to_numpy(dtype=str),
            device=self.device_spec,
            seed=self.seed,
            verbose=verbose,
        )
        gates_32 = np.asarray(alpha_np, dtype=np.float32)
        work.obsm["X_spatune"] = z_np
        work.obsm["X_spatune_joint"] = z_np
        work.obsm["X_spatune_gates"] = gates_32
        work.obsm["spatune_freq_weights"] = gates_32.copy()
        work.layers["spatune_reconstructed"] = _build_reconstructed_layer(
            rec_pcs=rec_pcs,
            components=components,
            pca_mean=pca_mean,
            modality=self.modality,
        )
        return work

    def _rank_genes_within_sections(self, work: ad.AnnData, budget: int) -> list[str]:
        """Rank spatially smooth genes strictly within each 2D section without cross-slice pooling."""
        sections = work.obs[self.section_key].astype(str).to_numpy()
        score_acc = pd.Series(0.0, index=work.var_names, dtype=np.float64)
        weight_acc = 0.0
        xy_all = np.asarray(work.obsm["spatial"], dtype=np.float64)
        for sec in np.unique(sections):
            rows = np.flatnonzero(sections == sec)
            if len(rows) < 4:
                continue
            sub = work[rows].copy()
            sub.obsm["spatial"] = xy_all[rows, : min(2, xy_all.shape[1])].copy()
            gdf = bb_utils.rank_gene_smooth(
                sub,
                spatial_info="spatial",
                ratio_low_freq=1,
                ratio_high_freq=1,
                ratio_neighbors=1,
                filter_peaks=True,
                S=6,
                cal_pval=False,
                _allow_unused_knee_none=True,
            )
            w = float(len(rows))
            score_acc.loc[gdf.index] += w * gdf["gft_score"].astype(np.float64)
            weight_acc += w
        if weight_acc > 0:
            score_acc /= weight_acc
        order = np.lexsort((work.var_names.to_numpy(dtype=str), -score_acc.to_numpy()))
        return work.var_names[order[:budget]].tolist()

    def _low_pass_within_sections(self, b: ad.AnnData, signed: bool = False) -> None:
        """Apply spectral low-pass pre-enhancement strictly within each 2D section."""
        sections = b.obs[self.section_key].astype(str).to_numpy()
        xy_all = np.asarray(b.obsm["spatial"], dtype=np.float64)
        x_out = (b.X.toarray() if sparse.issparse(b.X) else np.asarray(b.X)).astype(np.float32, copy=True)
        for sec in np.unique(sections):
            rows = np.flatnonzero(sections == sec)
            if len(rows) < 4:
                continue
            sub = b[rows].copy()
            sub.obsm["spatial"] = xy_all[rows, : min(2, xy_all.shape[1])].copy()
            if signed:
                signed_low_pass_enhancement(
                    sub,
                    ratio_low_freq=15,
                    c=self.csvg,
                    spatial_info="spatial",
                    ratio_neighbors=0.3,
                    inplace=True,
                )
            else:
                bb_utils.low_pass_enhancement(
                    sub,
                    ratio_low_freq=15,
                    c=self.csvg,
                    spatial_info="spatial",
                    ratio_neighbors=0.3,
                    inplace=True,
                )
            col_idx = b.var_names.get_indexer(sub.var_names)
            sub_x = sub.X.toarray() if sparse.issparse(sub.X) else np.asarray(sub.X)
            block = np.zeros((len(rows), b.n_vars), dtype=np.float32)
            valid_cols = col_idx >= 0
            block[:, col_idx[valid_cols]] = np.asarray(sub_x[:, valid_cols], dtype=np.float32)
            x_out[rows] = block
        b.X = sparse.csr_matrix(x_out) if sparse.issparse(b.X) else x_out

    def _train_exact_transcriptomics(self, a_in: ad.AnnData, coords: np.ndarray, verbose: bool) -> ad.AnnData:
        """Exact dual-graph spectral transcriptomics pipeline (N <= 10^5)."""
        import scanpy as sc

        obs_df = a_in.obs.copy()
        is_counts = _is_count_like(a_in.X)
        if is_counts and a_in.n_vars > 30:
            bb_utils.prefilter_genes(a_in, min_cells=3)
        elif self.gene_selection == "variance" and is_counts:
            keep_mask = np.asarray((a_in.X.getnnz(axis=0) if sparse.issparse(a_in.X) else (a_in.X > 0).sum(axis=0))).ravel() >= 3
            if int(keep_mask.sum()) >= 2:
                a_in._inplace_subset_var(keep_mask)

        if a_in.n_vars == 0:
            raise ValueError(
                "No genes remain after prefilter_genes(min_cells=3) (n_vars == 0); "
                "check that the expression matrix has expressed features."
            )

        selected_budget = min(self.n_top_genes, a_in.n_vars)
        selected_f64: sparse.csr_matrix | None = None

        if self.gene_selection == "variance":
            x_f64 = a_in.X.tocsr().astype(np.float64)
            if is_counts:
                libraries = np.asarray(x_f64.sum(axis=1)).ravel()
                pos_lib = libraries[libraries > 0]
                med_lib = float(np.median(pos_lib)) if pos_lib.size > 0 else 1.0
                safe_lib = np.where(libraries > 0, libraries, 1.0)
                x_norm = sparse.diags(med_lib / safe_lib) @ x_f64
                x_norm.data = np.log1p(x_norm.data)
            else:
                x_norm = x_f64.copy()
            mean = np.asarray(x_norm.mean(axis=0)).ravel()
            variance = np.asarray(x_norm.power(2).mean(axis=0)).ravel() - mean ** 2
            genes = a_in.var_names.to_numpy(dtype=str)
            chosen = np.lexsort((genes, -variance))[:selected_budget]
            selected_f64 = x_norm[:, chosen].tocsr()
            b = ad.AnnData(
                X=selected_f64.astype(np.float32),
                obs=a_in.obs.copy(),
                var=a_in.var.iloc[chosen].copy(),
                obsm={"spatial": coords.copy()},
            )
            raw = b.copy()
            if self.pre_smooth:
                if self.section_key is not None:
                    self._low_pass_within_sections(b)
                else:
                    bb_utils.low_pass_enhancement(
                        b,
                        ratio_low_freq=15,
                        c=self.csvg,
                        spatial_info="spatial",
                        ratio_neighbors=0.3,
                        inplace=True,
                    )
            expr_block = None
        else:
            expr_block, _ = build_expression_block(a_in.X, n_components=self.pca_dim, is_counts=is_counts)
            if self.section_key is not None:
                work = a_in.copy()
                if is_counts:
                    sc.pp.normalize_total(work)
                    sc.pp.log1p(work)
                if selected_budget < work.n_vars:
                    svg_list = self._rank_genes_within_sections(work, selected_budget)
                    b = work[:, svg_list].copy()
                else:
                    b = work
                raw = b.copy()
                if self.pre_smooth:
                    self._low_pass_within_sections(b)
            elif selected_budget < a_in.n_vars:
                if is_counts:
                    b, raw = bb_utils.svg(
                        a_in.copy(),
                        svg_method="gft_top",
                        n_top=selected_budget,
                        csvg=self.csvg,
                        smoothing=self.pre_smooth,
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
                        cal_pval=False,
                        _allow_unused_knee_none=True,
                    )
                    svg_list = gene_df.index[:selected_budget].tolist()
                    b = work[:, svg_list].copy()
                    raw = b.copy()
                    if self.pre_smooth:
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
                if self.pre_smooth:
                    bb_utils.low_pass_enhancement(
                        b,
                        ratio_low_freq=15,
                        c=self.csvg,
                        spatial_info="spatial",
                        ratio_neighbors=0.3,
                        inplace=True,
                    )

        use_sparse_gft = (self.rad_cutoff is None) and (b.n_obs > 5000)
        if self.rad_cutoff is not None and self.section_key is not None:
            bb_utils.obtain_spotnet_within_sections_radius(
                b, rad_cutoff=self.rad_cutoff, section_key=self.section_key
            )
        elif self.rad_cutoff is not None:
            bb_utils.obtain_spotnet(b, knn_method="Radius", rad_cutoff=self.rad_cutoff)
        elif self.section_key is not None or not self.pre_smooth:
            bb_utils.obtain_spotnet_exact_knn(
                b,
                k_cutoff=self.k or 6,
                section_key=self.section_key,
                prune=self.pre_smooth,
            )
        elif use_sparse_gft:
            bb_utils.obtain_spotnet_sparse(b, k_cutoff=self.k or 6, prune=True)
        else:
            bb_utils.obtain_spotnet(b, knn_method="KNN", k_cutoff=self.k or 6, prune=True)

        g_sig = min(self.max_fourier_modes, max(2, b.n_obs - 1))
        if self.section_key is not None:
            gf, ge, _ = bb_utils.f2s_gene_within_sections(
                b,
                section_key=self.section_key,
                gene_signal=g_sig,
                c1=self.c_spot,
                allow_large_dense=self.allow_large_dense_eigh,
            )
        else:
            gf, ge, _ = bb_utils.f2s_gene(
                b,
                gene_signal=g_sig,
                c1=self.c_spot,
                fast_mode=(not use_sparse_gft),
                v0_seed=(self.seed if not self.pre_smooth else None),
                allow_large_dense=self.allow_large_dense_eigh,
            )
        np.random.seed(self.seed)
        obtain_genenet(
            b,
            cut=self.gene_corr_threshold,
            mode=self.gene_graph,
            k_gene=6,
            seed=self.seed,
            verbose=verbose,
        )
        mid = min(self.discard_gene_modes, max(0, b.n_vars - 4))
        s_sig = min(self.max_fourier_modes, b.n_vars)
        sf, se, _ = bb_utils.f2s_spot(
            b,
            spot_signal=s_sig,
            middle=mid,
            c2=self.c_gene,
            raw_eigh=(not self.pre_smooth or self.section_key is not None),
        )
        self._set_seed()
        bb_utils.obtain_pre_spotnet(
            b,
            raw,
            res_pre=self.louvain_resolution,
            section_key=self.section_key,
            canonical_order=self.pre_smooth,
        )

        u_raw = raw[b.obs_names, b.var_names].X
        u_raw = np.asarray(u_raw.toarray() if sparse.issparse(u_raw) else u_raw, dtype=np.float32)
        s_smooth = np.asarray(b.X.toarray() if sparse.issparse(b.X) else b.X, dtype=np.float32)
        if b.n_vars == 0 or u_raw.shape[1] == 0:
            raise ValueError(
                "No expressed genes remain after preprocessing/enhancement (n_vars == 0)."
            )

        k_pca = min(self.pca_dim, u_raw.shape[0] - 1, u_raw.shape[1])
        if self.gene_selection == "variance" and selected_f64 is not None and k_pca < min(selected_f64.shape):
            u_pcs = PCA(n_components=k_pca, svd_solver="arpack", random_state=self.seed).fit_transform(
                selected_f64.toarray()
            )
            u_scale = float(np.sqrt(np.mean(u_pcs * u_pcs))) + 1e-12
            u_feat = (u_pcs / u_scale).astype(np.float32)
        else:
            svd_u = "full" if min(u_raw.shape) <= 2500 else "randomized"
            pc = PCA(n_components=k_pca, svd_solver=svd_u, random_state=self.seed).fit(u_raw.astype(np.float64))
            u_pcs = pc.transform(u_raw.astype(np.float64))
            u_scale = float(np.sqrt(np.mean(u_pcs * u_pcs))) + 1e-12
            u_feat = (u_pcs / u_scale).astype(np.float32)
        if expr_block is None:
            expr_block = u_feat.astype(np.float64)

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
        """Exact multiplexed spatial proteomics pipeline (Methods Section 4.9)."""
        obs_df = a_in.obs.copy()
        x_raw = a_in.X.toarray() if sparse.issparse(a_in.X) else np.asarray(a_in.X)
        x_raw = np.asarray(x_raw, dtype=np.float64)
        if np.any(x_raw < -1e-6):
            # Already signed standardized fluorescence intensities (e.g. HuBMAP CODEX)
            x_std = x_raw.astype(np.float32)
        else:
            col_std = x_raw.std(axis=0, keepdims=True)
            col_std = np.where(col_std > 1e-8, col_std, 1.0)
            x_std = ((x_raw - x_raw.mean(axis=0, keepdims=True)) / col_std).astype(np.float32)

        work = ad.AnnData(
            X=sparse.csr_matrix(x_std),
            obs=a_in.obs.copy(),
            var=pd.DataFrame(index=a_in.var_names),
            obsm={"spatial": coords},
        )
        raw = work.copy()
        b = work.copy()

        expr_block, _ = build_expression_block(x_std, n_components=min(self.pca_dim, x_std.shape[1]), is_counts=False)
        if self.pre_smooth:
            if self.section_key is not None:
                self._low_pass_within_sections(b, signed=True)
            else:
                signed_low_pass_enhancement(
                    b,
                    ratio_low_freq=15,
                    c=self.csvg,
                    spatial_info="spatial",
                    ratio_neighbors=0.3,
                    inplace=True,
                )

        use_sparse_gft = (self.rad_cutoff is None) and (b.n_obs > 5000)
        if self.rad_cutoff is not None and self.section_key is not None:
            bb_utils.obtain_spotnet_within_sections_radius(
                b, rad_cutoff=self.rad_cutoff, section_key=self.section_key
            )
        elif self.rad_cutoff is not None:
            bb_utils.obtain_spotnet(b, knn_method="Radius", rad_cutoff=self.rad_cutoff)
        elif self.section_key is not None or not self.pre_smooth:
            bb_utils.obtain_spotnet_exact_knn(
                b,
                k_cutoff=self.k or 6,
                section_key=self.section_key,
                prune=self.pre_smooth,
            )
        elif use_sparse_gft:
            bb_utils.obtain_spotnet_sparse(b, k_cutoff=self.k or 6, prune=True)
        else:
            bb_utils.obtain_spotnet(b, knn_method="KNN", k_cutoff=self.k or 6, prune=True)

        g_sig = min(self.max_fourier_modes, max(2, b.n_obs - 1))
        if self.section_key is not None:
            gf, ge, _ = bb_utils.f2s_gene_within_sections(
                b,
                section_key=self.section_key,
                gene_signal=g_sig,
                c1=self.c_spot,
                allow_large_dense=self.allow_large_dense_eigh,
            )
        else:
            gf, ge, _ = bb_utils.f2s_gene(
                b,
                gene_signal=g_sig,
                c1=self.c_spot,
                fast_mode=(not use_sparse_gft),
                allow_large_dense=self.allow_large_dense_eigh,
            )
        np.random.seed(self.seed)
        obtain_genenet(
            b,
            cut=self.gene_corr_threshold,
            mode=self.gene_graph,
            k_gene=6,
            seed=self.seed,
            verbose=verbose,
        )
        mid = min(self.discard_gene_modes, max(0, b.n_vars - 4))
        s_sig = min(self.max_fourier_modes, b.n_vars)
        sf, se, _ = bb_utils.f2s_spot(b, spot_signal=s_sig, middle=mid, c2=self.c_gene)
        self._set_seed()
        bb_utils.obtain_pre_spotnet(
            b,
            raw,
            res_pre=self.louvain_resolution,
            section_key=self.section_key,
            canonical_order=self.pre_smooth,
        )

        s_smooth = np.asarray(b.X.toarray() if sparse.issparse(b.X) else b.X, dtype=np.float32)
        k_pca = min(self.pca_dim, x_std.shape[0] - 1, x_std.shape[1])
        u_pcs = PCA(n_components=k_pca, svd_solver="full", random_state=self.seed).fit_transform(
            x_std.astype(np.float64)
        )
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
        is_volumetric = (np.asarray(b.obsm["spatial"]).shape[1] >= 3) or (self.section_key is not None)
        data_cpu = bb_utils.Transfer_pytorch_Data(b, "cpu", ["spotnet", "spotnet_cluster"])
        edges_cpu = [coalesce(d.edge_index, num_nodes=b.n_obs).flip(0) for d in data_cpu]

        # Initialize identically on CPU RNG first, then migrate to device
        self._set_seed()
        spot_cls = SignedProteinSPOT if signed else SPOT
        model = spot_cls(
            dim=b.n_vars,
            dims_spot=[sf.shape[1], self.hidden_dim, self.latent_dim],
            device="cpu",
            cluster=True,
        )
        low_cpu, high_cpu = spatial_channels(edges_cpu[0], b.n_obs)

        if not is_volumetric:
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
            y_joint = PCA(n_components=k_prot, svd_solver="full", random_state=self.seed).fit_transform(
                z_np.astype(np.float64)
            ).astype(np.float32)
        else:
            y_joint_64, _ = fuse_representation(z_np, expr_block, learned_weight=0.8)
            y_joint = y_joint_64 if is_volumetric else y_joint_64.astype(np.float32)

        gates_np = freq_w.detach().cpu().numpy().astype(np.float32)
        out = ad.AnnData(
            X=sparse.csr_matrix(u_raw) if not signed else u_raw.copy(),
            obs=pd.DataFrame(index=b.obs_names.copy()),
            var=pd.DataFrame(index=b.var_names.copy()),
            obsm={
                self.spatial_key: np.asarray(b.obsm["spatial"]).copy(),
                "X_spatune": z_np,
                "X_spatune_joint": y_joint,
                "X_spatune_gates": gates_np,
                "spatune_freq_weights": gates_np.copy(),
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
        """Run 5-seed EEE BIC-selected initial clustering + guard + 5-seed subsampling gate."""
        y_mat = adata.obsm["X_spatune_joint"]
        coords = np.asarray(adata.obsm[self.spatial_key], dtype=np.float64)
        obs_ids = adata.obs_names.astype(str).to_numpy()
        sections = (
            adata.obs[self.section_key].astype(str).to_numpy()
            if (self.section_key is not None and self.section_key in adata.obs)
            else None
        )
        volumetric_mode = (coords.shape[1] >= 3) or (self.section_key is not None)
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
            volumetric_mode=volumetric_mode,
            sections=sections,
            seed=self.seed,
        )
        raw_arr = np.asarray(heads["raw"]).astype(str)
        guard_arr = np.asarray(heads["guard"]).astype(str)
        gate_arr = np.asarray(heads["gate"]).astype(str)
        adata.obs[f"{key_added}_initial"] = raw_arr
        adata.obs[f"{key_added}_raw"] = raw_arr.copy()
        adata.obs[f"{key_added}_guard"] = guard_arr
        adata.obs[key_added] = gate_arr
        adata.uns["spatune_cluster_info"] = {
            "backend": str(heads["backend"]),
            "requested_method": str(method),
            "n_clusters": int(n_clusters) if n_clusters is not None else int(len(np.unique(gate_arr))),
            "refine": bool(refine),
            "volumetric_mode": bool(volumetric_mode),
            "seed": int(self.seed),
        }
        return adata
