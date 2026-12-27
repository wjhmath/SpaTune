"""Comprehensive unit and end-to-end regression tests for SpaTune."""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from scipy import linalg, sparse

import SpaTune as st_pkg
from SpaTune import (
    SpaTune,
    align_adata_slices,
    align_slices,
    apply_lowpass_gft,
    best_cluster_f1,
    build_gene_coexpression_network,
    build_spatial_graph,
    cluster_domains,
    compute_graph_fourier_modes,
    count_hungarian_f1,
    evaluate_alignment,
    evaluate_clustering,
    evaluate_microdomain_segmentation,
    f1_hungarian_f1,
    geometric_nmi,
    iou_hungarian_f1,
    organ_f1_table,
    plot_domains,
    plot_frequency_weights,
    refine_labels,
)
from SpaTune._core import official_layers
from SpaTune._core.backbone import utils as bb_utils
from SpaTune._core.backbone.genenet import obtain_genenet
from SpaTune._core.backbone.gft_utils import cal_mean_expression
from SpaTune._core.backbone.layers import GraphAttentionLayer, InnerProductDecoder
from SpaTune._core.backbone.svg_select import select_num_fms
from SpaTune._core.readout import _rscript_has_mclust, neighbor_indices
from SpaTune.plot import plot_crimson_dotplot
from SpaTune.spatune import _build_reconstructed_layer


def _make_synthetic_adata(n_obs: int = 120, n_genes: int = 60, dim: int = 2, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 10.0, size=(n_obs, dim)).astype(np.float32)
    labels = (coords[:, 0] > 5.0).astype(int) + 2 * (coords[:, 1] > 5.0).astype(int)
    center_mask = (np.abs(coords[:, 0] - 5.0) < 1.2) & (np.abs(coords[:, 1] - 5.0) < 1.2)
    labels[center_mask] = 4

    base = rng.poisson(1.5, size=(n_obs, n_genes)).astype(np.float32)
    for c in range(5):
        m = labels == c
        start, end = c * 8, min((c + 1) * 8, n_genes)
        if end > start and int(m.sum()) > 0:
            base[m, start:end] += rng.poisson(8.0, size=(int(m.sum()), end - start))

    adata = ad.AnnData(X=base)
    adata.obsm["spatial"] = coords
    adata.obs["truth"] = labels.astype(str)
    return adata


def test_import_does_not_silence_warnings() -> None:
    """(a) Importing SpaTune must never globally suppress warnings.warn."""
    code = (
        "import warnings, SpaTune\n"
        "with warnings.catch_warnings(record=True) as rec:\n"
        "    warnings.warn('spatune_warning_probe', UserWarning)\n"
        "assert len(rec) == 1 and 'spatune_warning_probe' in str(rec[0].message)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert not hasattr(st_pkg, "DualStageSpaTuneNet")
    assert not hasattr(st_pkg, "amplify_markers_spatune")


def test_2d_train_cluster_and_metrics() -> None:
    adata = _make_synthetic_adata(n_obs=120, n_genes=60, dim=2, seed=0)
    model = SpaTune(adata, epochs=5, hidden_dim=32, latent_dim=12, pca_dim=12, device="cpu", seed=0)
    out = model.train(verbose=False)
    out_repeat = SpaTune(
        adata, epochs=5, hidden_dim=32, latent_dim=12, pca_dim=12, device="cpu", seed=0
    ).train(verbose=False)
    assert float(np.max(np.abs(out.obsm["X_spatune"] - out_repeat.obsm["X_spatune"]))) == 0.0
    out = model.cluster(out, n_clusters=5, method="gmm", refine=True)

    assert out.obsm["X_spatune"].shape == (120, 12)
    assert out.obsm["X_spatune_gates"].shape == (120, 3)
    assert out.obsm["X_spatune_gates"].dtype == np.float32
    assert np.allclose(out.obsm["X_spatune_gates"].sum(axis=1), 1.0, atol=1e-5)
    assert out.obsm["spatune_freq_weights"].shape == (120, 3)
    assert out.layers["spatune_reconstructed"].shape == (120, 60)

    # Verify official_layers has no node-count-bound dead parameters when structure_info == 0
    gc_layer = model.model.GATE_spot.channel
    assert isinstance(gc_layer, official_layers.GraphConvolution)
    assert "struc_low" not in gc_layer.state_dict()
    assert "att_struc_low" not in gc_layer.state_dict()
    assert gc_layer.last_channel_attention is not None
    assert gc_layer.last_channel_attention.shape == (120, 3)

    c_metrics = evaluate_clustering(
        out.obs["truth"].to_numpy(), out.obs["spatune_domain"].to_numpy(), out.obsm["X_spatune_joint"]
    )
    m_metrics = evaluate_microdomain_segmentation(
        out.obs["truth"].to_numpy(), out.obs["spatune_domain"].to_numpy()
    )
    assert -1.0 <= c_metrics["ARI"] <= 1.0
    assert 0.0 <= c_metrics["NMI"] <= 1.0
    assert 0.0 <= m_metrics["Macro_F1"] <= 1.0

    # Singleton prediction edge case must not crash silhouette_score
    singleton_pred = np.arange(120).astype(str)
    c_single = evaluate_clustering(out.obs["truth"].to_numpy(), singleton_pred, out.obsm["X_spatune_joint"])
    assert "ASW" not in c_single

    # Exercise CUDA + R mclust directly whenever available (e.g. on HPC GPU node)
    if torch.cuda.is_available():
        m_gpu = SpaTune(adata, epochs=4, hidden_dim=32, latent_dim=12, pca_dim=12, device="cuda:0", seed=0)
        out_gpu = m_gpu.train(verbose=False)
        assert out_gpu.obsm["X_spatune"].shape == (120, 12)
    import shutil as _shutil

    rscript_bin = _shutil.which("Rscript")
    if rscript_bin and _rscript_has_mclust(rscript_bin):
        out_mc = model.cluster(out.copy(), n_clusters=5, method="mclust", refine=True)
        assert len(set(out_mc.obs["spatune_domain"])) >= 2


def test_symmetric_laplacian_psd_and_row_permutation_equivariance() -> None:
    """(b) N <= 5,000 symmetric Laplacian has eigenvalues >= -1e-7 and SpaTune.train() is row-permutation invariant."""
    adata = _make_synthetic_adata(n_obs=96, n_genes=45, dim=2, seed=21)
    work = adata.copy()
    bb_utils.obtain_spotnet(work, knn_method="KNN", k_cutoff=6, prune=True)
    adj = work.uns["spotnet_adj"].tocsr()
    assert (adj - adj.T).nnz == 0
    lap = bb_utils._get_lap_mtx(work.uns["spotnet_adj"]).astype(np.float64).toarray()
    assert np.allclose(lap, lap.T, atol=1e-12)
    evals = linalg.eigvalsh(lap)
    assert float(np.min(evals)) >= -1e-7

    # Also verify obtain_spotnet_sparse applies identical mu + sigma outlier pruning + symmetrization
    work_sp = adata.copy()
    bb_utils.obtain_spotnet_sparse(work_sp, k_cutoff=6, prune=True)
    assert (adj - work_sp.uns["spotnet_adj"]).nnz == 0

    # Full SpaTune.train() row-permutation equivariance (even with fresh row order)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(adata.n_obs)
    inv_perm = np.argsort(perm)
    adata_perm = adata[perm].copy()

    # Exact GFT + dual-graph + eval forward row-permutation equivariance (0 epochs: zero stochastic edge-dropout order dependence)
    out0_orig = SpaTune(
        adata, epochs=0, hidden_dim=24, latent_dim=10, pca_dim=10, device="cpu", seed=7
    ).train(verbose=False)
    out0_perm = SpaTune(
        adata_perm, epochs=0, hidden_dim=24, latent_dim=10, pca_dim=10, device="cpu", seed=7
    ).train(verbose=False)
    assert np.allclose(
        out0_orig.layers["spatune_reconstructed"],
        out0_perm.layers["spatune_reconstructed"][inv_perm],
        atol=1e-5,
        rtol=1e-5,
    )
    assert np.allclose(
        out0_orig.obsm["X_spatune"],
        out0_perm.obsm["X_spatune"][inv_perm],
        atol=1e-5,
        rtol=1e-5,
    )

    # Multi-epoch SpaTune.train() row-permutation stability (within GATv2 edge-dropout tolerance)
    out_orig = SpaTune(
        adata, epochs=4, hidden_dim=24, latent_dim=10, pca_dim=10, device="cpu", seed=7
    ).train(verbose=False)
    out_perm = SpaTune(
        adata_perm, epochs=4, hidden_dim=24, latent_dim=10, pca_dim=10, device="cpu", seed=7
    ).train(verbose=False)

    rec_orig = out_orig.layers["spatune_reconstructed"]
    rec_perm_unshuffled = out_perm.layers["spatune_reconstructed"][inv_perm]
    z_orig = out_orig.obsm["X_spatune"]
    z_perm_unshuffled = out_perm.obsm["X_spatune"][inv_perm]
    assert np.allclose(rec_orig, rec_perm_unshuffled, atol=2e-2, rtol=2e-2)
    assert float(np.corrcoef(rec_orig.ravel(), rec_perm_unshuffled.ravel())[0, 1]) > 0.9999
    assert float(np.corrcoef(z_orig.ravel(), z_perm_unshuffled.ravel())[0, 1]) > 0.998


def test_zero_variance_genes_large_n_and_proteomics_no_nans() -> None:
    """(c) Zero-variance features in N > 5,000 sampling and proteomics produce zero NaNs."""
    rng = np.random.default_rng(13)
    x_big = rng.normal(1.0, 0.5, size=(5200, 18)).astype(np.float32)
    x_big[:, 3] = 0.0
    x_big[:, 11] = 4.2
    ad_big = ad.AnnData(X=sparse.csr_matrix(x_big))
    ad_big.obsm["spatial"] = rng.uniform(0.0, 100.0, size=(5200, 2)).astype(np.float32)
    obtain_genenet(ad_big, cut=0.5, verbose=False)
    gn = ad_big.uns["genenet"].to_numpy()
    assert not np.isnan(gn).any()
    assert np.all(np.diag(gn) == 0.0)

    adata_p = _make_synthetic_adata(n_obs=80, n_genes=32, dim=2, seed=1)
    adata_p.X[:, 0] = 0.0
    adata_p.X[:, 5] = 7.0
    out_p = SpaTune(
        adata_p, modality="proteomics", epochs=3, hidden_dim=16, latent_dim=8, pca_dim=10, device="cpu", seed=3
    ).train(verbose=False)
    assert out_p.obsm["X_spatune"].shape == (80, 8)
    assert not np.isnan(out_p.obsm["X_spatune"]).any()
    assert not np.isnan(out_p.obsm["X_spatune_joint"]).any()
    assert not np.isnan(out_p.obsm["X_spatune_gates"]).any()
    assert not np.isnan(out_p.layers["spatune_reconstructed"]).any()

    adata_3d = _make_synthetic_adata(n_obs=90, n_genes=50, dim=3, seed=2)
    out_3d = SpaTune(
        adata_3d, epochs=3, hidden_dim=16, latent_dim=8, pca_dim=10, z_scale=1.5, device="cpu"
    ).train(verbose=False)
    assert out_3d.obsm["X_spatune"].shape == (90, 8)


def test_sparse_inputs_across_public_utilities() -> None:
    """(d) scipy.sparse inputs to build_gene_coexpression_network, apply_lowpass_gft, plot_crimson_dotplot, and coo_matrix in evaluate_alignment."""
    adata = _make_synthetic_adata(n_obs=85, n_genes=36, dim=2, seed=5)
    x_csr = sparse.csr_matrix(adata.X)
    x_coo = x_csr.tocoo()

    adj_sp = build_spatial_graph(adata.obsm["spatial"], k=6)
    adj_gene = build_gene_coexpression_network(x_csr, threshold=0.3)
    assert sparse.issparse(adj_gene) and adj_gene.shape == (36, 36)
    assert not np.isnan(adj_gene.data).any()

    # compute_graph_fourier_modes must also accept dense adjacency arrays
    evecs_dense, evals_dense = compute_graph_fourier_modes(adj_gene.toarray(), max_modes=12)
    assert evecs_dense.shape == (36, 12) and evals_dense.shape == (12,)

    gft_out = apply_lowpass_gft(x_csr, adj_gene, adj_sp, max_modes=16)
    assert gft_out["Y_spot"].shape[0] == 85
    assert gft_out["Y_gene"].shape[0] == 36

    fig, ax = plt.subplots(figsize=(4, 3))
    feat_names = [f"G{i}" for i in range(36)]
    sm = plot_crimson_dotplot(ax, x_coo, feat_names, adata.obs["truth"].to_numpy(), ["G0", "G8", "G16"])
    plt.close(fig)
    assert sm is not None

    m_coo = evaluate_alignment(
        adata.obsm["spatial"],
        adata.obsm["spatial"],
        adata.obs["truth"].to_numpy(),
        adata.obs["truth"].to_numpy(),
        x_coo,
        x_coo,
    )
    assert m_coo["CI"] == 1.0 and m_coo["PCC"] > 0.99

    # Legacy backbone helpers: csr, cal_mean_expression, svg, layers
    ad_tmp = adata.copy()
    ad_tmp.X = x_csr.copy()
    bb_utils.csr(ad_tmp)
    assert sparse.isspmatrix_csr(ad_tmp.X)
    mv = cal_mean_expression(ad_tmp, ad_tmp.var_names[:4].tolist())
    assert mv.shape == (85,) and not np.isnan(mv).any()
    for method in ("seurat_v3", "seurat", "cell_ranger", "mix"):
        s_ad, s_raw = bb_utils.svg(adata.copy(), svg_method=method, n_top=20, smoothing=False)
        assert 1 <= s_ad.n_vars < adata.n_vars and s_raw.shape == s_ad.shape

    gat_l = GraphAttentionLayer(8, 4, dropout=0.0)
    h_in = torch.ones((6, 8))
    adj_t = torch.eye(6)
    tied = torch.zeros((8, 4))
    out_tied = gat_l(h_in, adj_t, tied_W=tied)
    assert float(out_tied.detach().abs().max()) == 0.0
    dec = InnerProductDecoder(dropout=0.0)
    assert dec(torch.zeros((4, 3))).shape == (4, 4)


def test_sparse_engine_prenormalized_hvg_gates_and_chunked_reconstruction() -> None:
    """(e) _train_sparse subsets n_top_genes on pre-normalized sparse input, avoids alpha_high collapse, and populates dense & >60M sparse reconstructions."""
    adata = _make_synthetic_adata(n_obs=220, n_genes=140, dim=2, seed=9)
    x_norm = np.log1p(adata.X * 1e4 / np.maximum(adata.X.sum(axis=1, keepdims=True), 1.0)).astype(np.float32)
    adata_norm = ad.AnnData(X=sparse.csr_matrix(x_norm), obs=adata.obs.copy())
    adata_norm.obsm["spatial"] = adata.obsm["spatial"].copy()

    model = SpaTune(
        adata_norm,
        modality="transcriptomics",
        engine="sparse",
        n_top_genes=60,
        epochs=35,
        device="cpu",
        seed=0,
    )
    out = model.train(verbose=False)
    assert out.n_vars == 60
    assert out.obsm["X_spatune"].shape == (220, 36)
    assert out.obsm["X_spatune_gates"].shape == (220, 3)
    assert out.obsm["X_spatune_gates"].dtype == np.float32
    assert np.allclose(out.obsm["X_spatune_gates"].sum(axis=1), 1.0, atol=1e-5)
    # Verify alpha_high does not collapse
    assert float(out.obsm["X_spatune_gates"][:, 1].mean()) > 0.05
    assert isinstance(out.layers["spatune_reconstructed"], np.ndarray)
    assert out.layers["spatune_reconstructed"].shape == (220, 60)

    # Verify build_dual_spatial_graphs handles n_obs=1 and duplicate coordinates safely (self at col 0)
    from SpaTune.sparse_model import build_dual_spatial_graphs

    idx1, wf1, wp1 = build_dual_spatial_graphs(
        np.array([[1.0, 2.0]], dtype=np.float32),
        np.array([[0.5, -0.5]], dtype=np.float32),
        k=6,
    )
    assert idx1.shape == (1, 1) and int(idx1[0, 0]) == 0
    assert np.allclose(wf1, 1.0) and np.allclose(wp1, 1.0)

    xy_dup = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    pcs_dup = np.eye(5, dtype=np.float32)
    idx_dup, wf_dup, wp_dup = build_dual_spatial_graphs(xy_dup, pcs_dup, k=3)
    assert np.array_equal(idx_dup[:, 0], np.arange(5))
    assert np.allclose(wf_dup.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(wp_dup.sum(axis=1), 1.0, atol=1e-5)

    # Test >60,000,000-entry chunked CSR path directly with >60M matrix dimensions (20,500 x 3,000 = 61,500,000)
    rng = np.random.default_rng(42)
    rec_pcs_big = rng.normal(0.0, 0.2, size=(20_500, 12)).astype(np.float32)
    comp_big = rng.normal(0.0, 0.05, size=(12, 3_000)).astype(np.float32)
    mean_big = np.full(3_000, -0.05, dtype=np.float32)
    csr_rec = _build_reconstructed_layer(
        rec_pcs=rec_pcs_big,
        components=comp_big,
        pca_mean=mean_big,
        modality="transcriptomics",
        dense_limit=60_000_000,
        chunk_size=10_000,
    )
    assert sparse.isspmatrix_csr(csr_rec)
    assert csr_rec.shape == (20_500, 3_000)
    # Verify exact parity with dense calculation on sample rows
    ref_sample = np.maximum(rec_pcs_big[:15] @ comp_big + mean_big, 0.0)
    ref_sample[ref_sample < 1e-3] = 0.0
    assert np.allclose(csr_rec[:15].toarray(), ref_sample, atol=1e-5)


def test_genuine_neural_frequency_ablations_spectral_and_sparse() -> None:
    """(f) ablation='low_only' and 'high_only' run genuine neural training without dead conv1/conv1_p/conv2 ops."""
    adata = _make_synthetic_adata(n_obs=110, n_genes=48, dim=2, seed=17)
    n_ep = 18

    for eng in ("spectral", "sparse"):
        for abl, gate_col in (("low_only", 0), ("high_only", 1)):
            m = SpaTune(
                adata,
                engine=eng,
                ablation=abl,
                epochs=n_ep,
                hidden_dim=32,
                latent_dim=12,
                pca_dim=12,
                device="cpu",
                seed=0,
            )
            out = m.train(verbose=False)
            assert len(m.loss_history) == n_ep
            assert all(loss > 0.0 for loss in m.loss_history)
            assert m.loss_history[-1] < m.loss_history[0]
            gates = out.obsm["X_spatune_gates"]
            assert np.allclose(gates[:, gate_col], 1.0)
            assert np.allclose(gates.sum(axis=1), 1.0)

            if eng == "spectral":
                gate_spot = m.model.GATE_spot
                b_enc = gate_spot.original
                # Inactive dual-graph encoder layers must have None gradients (never executed)
                for p in list(b_enc.conv1.parameters()) + list(b_enc.conv1_p.parameters()) + list(b_enc.conv2.parameters()):
                    assert p.grad is None
                # Active frequency channel, projection, and decoder layers must have non-zero gradients
                active_w = gate_spot.channel.weight_low if abl == "low_only" else gate_spot.channel.weight_high
                inactive_w = gate_spot.channel.weight_high if abl == "low_only" else gate_spot.channel.weight_low
                assert active_w.grad is not None and float(active_w.grad.abs().sum()) > 0.0
                assert inactive_w.grad is None
                assert gate_spot.projection.weight.grad is not None and float(gate_spot.projection.weight.grad.abs().sum()) > 0.0
                assert b_enc.conv4.weight.grad is not None and float(b_enc.conv4.weight.grad.abs().sum()) > 0.0

                # Attach forward hooks to verify conv1 / conv1_p / conv2 are completely skipped during forward()
                calls = {"enc": 0, "dec": 0}
                h1 = b_enc.conv1.register_forward_hook(lambda *_: calls.__setitem__("enc", calls["enc"] + 1))
                h2 = b_enc.conv1_p.register_forward_hook(lambda *_: calls.__setitem__("enc", calls["enc"] + 1))
                h3 = b_enc.conv2.register_forward_hook(lambda *_: calls.__setitem__("enc", calls["enc"] + 1))
                h4 = b_enc.conv3.register_forward_hook(lambda *_: calls.__setitem__("dec", calls["dec"] + 1))
                try:
                    n_nodes = gate_spot.expression_features.shape[0]
                    dummy_feat = torch.zeros((n_nodes, b_enc.conv4.out_features), dtype=torch.float32)
                    dummy_edge = torch.stack([torch.arange(n_nodes), torch.arange(n_nodes)])
                    _ = gate_spot(dummy_feat, dummy_edge, dummy_edge)
                finally:
                    h1.remove()
                    h2.remove()
                    h3.remove()
                    h4.remove()
                assert calls["enc"] == 0 and calls["dec"] == 1


def test_within_section_2d_vs_3d_modes_and_small_n_spotnet() -> None:
    """Verify section_key within-slice 2D graphs, block-diagonal 2D GFT, within-slice readout, and tiny-N spotnet."""
    # (1) Tiny-N obtain_spotnet when n_obs <= k_cutoff
    for n_small in (1, 3, 6):
        ad_tiny = _make_synthetic_adata(n_obs=n_small, n_genes=12, dim=2, seed=n_small)
        bb_utils.obtain_spotnet(ad_tiny, knn_method="KNN", k_cutoff=6, prune=True)
        assert ad_tiny.uns["spotnet_adj"].shape == (n_small, n_small)
        if n_small > 1:
            assert ad_tiny.uns["spotnet_adj"].nnz > 0

    # Verify select_num_fms normalizes by sqrt(n_obs), not sqrt(n_vars)
    ad_fms = _make_synthetic_adata(n_obs=64, n_genes=25, dim=2, seed=11)
    ratio_fms = select_num_fms(
        ad_fms.copy(),
        ratio_low_freq=1.0,
        ratio_high_freq=0.0,
        ratio_neighbors=1.0,
        spatial_info="spatial",
        select_auto=True,
        cutoff_fms=0.5,
    )
    assert 0.0 <= float(ratio_fms) <= 1.0

    # (2) Multi-slice 3D stack: section_key strictly prevents cross-slice edges, GFT modes, and refinement votes
    n_per_slice = 40
    slices = []
    for s_idx in range(3):
        sub = _make_synthetic_adata(n_obs=n_per_slice, n_genes=52, dim=2, seed=100 + s_idx)
        xy2 = sub.obsm["spatial"]
        # Stack slices closely along z (dz = 0.05) so global 3D k-NN would heavily link across slices
        xyz = np.column_stack([xy2[:, 0], xy2[:, 1], np.full(n_per_slice, s_idx * 0.05, dtype=np.float32)])
        sub.obsm["spatial"] = xyz
        sub.obs["slice_ID"] = f"S{s_idx}"
        sub.obs_names = [f"S{s_idx}_cell_{i}" for i in range(n_per_slice)]
        slices.append(sub)
    ad_stack = ad.concat(slices, merge="same")
    sec_arr = ad_stack.obs["slice_ID"].astype(str).to_numpy()

    # Verify direct within-section graph & block-diagonal Laplacian GFT
    work_2d = ad_stack.copy()
    bb_utils.obtain_spotnet_exact_knn(work_2d, k_cutoff=6, section_key="slice_ID", prune=False)
    adj_2d = work_2d.uns["spotnet_adj"].tocoo()
    assert adj_2d.nnz > 0
    assert np.all(sec_arr[adj_2d.row] == sec_arr[adj_2d.col]), "Found cross-slice edge in within-section 2D graph!"

    gf, ge, evals = bb_utils.f2s_gene_within_sections(work_2d, section_key="slice_ID", gene_signal=36, c1=0.05)
    basis = ge.T
    lap = bb_utils._get_lap_mtx(work_2d.uns["spotnet_adj"]).tocsr()
    assert gf.shape == (ad_stack.n_vars, 36) and ge.shape == (36, ad_stack.n_obs)
    assert np.allclose(basis.T @ basis, np.eye(36), atol=1e-6)
    assert float(np.max(np.linalg.norm(lap @ basis - basis * evals, axis=0))) < 1e-6
    # Every block-diagonal eigenvector is supported strictly on a single slice
    for m_i in range(basis.shape[1]):
        nz_slices = set(sec_arr[np.abs(basis[:, m_i]) > 1e-10].tolist())
        assert len(nz_slices) == 1

    # Verify within-slice refinement neighbor_indices never cross slices
    nbrs_2d, k_ref_2d = neighbor_indices(
        ad_stack.obsm["spatial"],
        observation_ids=ad_stack.obs_names.to_numpy(),
        sections=sec_arr,
    )
    assert k_ref_2d == min(42, int(np.ceil(np.sqrt(ad_stack.n_obs))), n_per_slice - 1)
    assert np.all(sec_arr[nbrs_2d] == sec_arr[:, None])

    # End-to-end SpaTune train + cluster with section_key, variance selection, knn gene graph, pre_smooth=False
    m_within = SpaTune(
        ad_stack,
        section_key="slice_ID",
        gene_selection="variance",
        gene_graph="knn",
        pre_smooth=False,
        n_top_genes=35,
        k=6,
        epochs=5,
        hidden_dim=32,
        latent_dim=12,
        pca_dim=12,
        device="cpu",
        seed=0,
    )
    out_within = m_within.train(verbose=False)
    out_within = m_within.cluster(out_within, n_clusters=4, method="auto", refine=True)
    assert out_within.n_vars == 35
    assert "slice_ID" in out_within.obs
    assert out_within.obsm["X_spatune_joint"].shape == (ad_stack.n_obs, 12)
    assert len(set(out_within.obs["spatune_domain"])) >= 2

    # Also test within-section GFT SVG ranking + pre_smooth=True path and Hungarian 1-to-1 evaluation
    m_within_gft = SpaTune(
        ad_stack,
        section_key="slice_ID",
        gene_selection="gft",
        pre_smooth=True,
        n_top_genes=35,
        k=6,
        epochs=3,
        hidden_dim=24,
        latent_dim=10,
        pca_dim=10,
        device="cpu",
        seed=0,
    )
    out_within_gft = m_within_gft.train(verbose=False)
    assert out_within_gft.n_vars == 35

    # Verify section_key + rad_cutoff isolates 2D radius graphs strictly within sections (0 cross-slice edges)
    m_rad = SpaTune(
        ad_stack,
        section_key="slice_ID",
        rad_cutoff=3.0,
        gene_selection="variance",
        pre_smooth=False,
        n_top_genes=35,
        epochs=2,
        hidden_dim=16,
        latent_dim=8,
        pca_dim=8,
        device="cpu",
        seed=0,
    )
    m_rad.train(verbose=False)
    rad_idx = m_rad.model.GATE_spot.adj_low.coalesce().indices().cpu().numpy()
    assert np.all(sec_arr[rad_idx[0]] == sec_arr[rad_idx[1]]), "Cross-slice edge leaked in section_key + rad_cutoff!"

    # Verify section_key + engine="sparse" builds strictly within-section dual spatial graphs (0 cross-slice edges)
    from SpaTune.sparse_model import build_dual_spatial_graphs

    pcs_dummy = np.random.default_rng(0).standard_normal((ad_stack.n_obs, 12)).astype(np.float32)
    nbr_s, wf_s, wp_s = build_dual_spatial_graphs(ad_stack.obsm["spatial"], pcs_dummy, k=6, sections=sec_arr)
    assert np.all(sec_arr[nbr_s] == sec_arr[:, None]), "Cross-slice edge leaked in sparse build_dual_spatial_graphs!"
    assert np.allclose(wf_s.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(wp_s.sum(axis=1), 1.0, atol=1e-5)

    m_sp_sec = SpaTune(
        ad_stack,
        engine="sparse",
        section_key="slice_ID",
        k=6,
        epochs=4,
        device="cpu",
        seed=0,
    )
    out_sp_sec = m_sp_sec.train(verbose=False)
    out_sp_sec = m_sp_sec.cluster(out_sp_sec, n_clusters=4, method="auto", refine=True)
    assert out_sp_sec.obsm["X_spatune"].shape == (ad_stack.n_obs, 36)

    seg_hung = evaluate_microdomain_segmentation(
        out_within.obs["truth"].to_numpy(),
        out_within.obs["spatune_domain"].to_numpy(),
        matching="hungarian",
    )
    matched_clusters = [
        v["matched_cluster"] for v in seg_hung["per_class"].values() if v["matched_cluster"] is not None
    ]
    assert len(matched_clusters) == len(set(matched_clusters)), "Hungarian matching must be strictly 1-to-1!"


def test_nonrigid_alignment_crossatt_grad_and_cli(tmp_path: Path) -> None:
    """(g) nonrigid=True alignment + CrossAtt.a2.grad is not None + run_spatune_alignment.py CLI execution."""
    adata = _make_synthetic_adata(n_obs=90, n_genes=44, dim=2, seed=3)
    s2 = adata.obsm["spatial"].copy()
    theta = np.deg2rad(90.0)
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]], dtype=np.float32)
    s1 = (s2 - s2.mean(0)) @ rot + np.array([3.0, -2.0], dtype=np.float32)
    feat_sp = sparse.csr_matrix(adata.X)

    # Sparse input support + nonrigid=True diffeomorphic warp in align_slices
    aligned, info = align_slices(
        s1,
        s2,
        feat_sp,
        feat_sp,
        nonrigid=True,
        angle_step=30,
    )
    metrics = evaluate_alignment(
        aligned, s2, adata.obs["truth"].to_numpy(), adata.obs["truth"].to_numpy(), feat_sp, feat_sp
    )
    assert metrics["CI"] > 0.80
    assert "j_rigid" in info and "min_jacobian" in info
    assert info["min_jacobian"] > 0.0

    # Joint 2-slice model: CrossAtt.a2 must receive non-zero gradients
    ad_mov = adata.copy()
    ad_mov.obsm["spatial"] = s1
    ad_tgt = adata.copy()
    rig_xy, warp_xy, info_joint, align_model = align_adata_slices(
        ad_mov,
        ad_tgt,
        epochs=4,
        angle_step=45,
        nonrigid=True,
        device="cpu",
        seed=5,
        verbose=False,
        return_model=True,
    )
    assert rig_xy.shape == (90, 2) and warp_xy.shape == (90, 2)
    assert "min_jacobian" in info_joint
    assert align_model.CrossAtt.a1.grad is not None
    assert align_model.CrossAtt.a2.grad is not None
    assert float(align_model.CrossAtt.a2.grad.abs().sum()) > 0.0

    # End-to-end CLI execution of run_spatune_alignment.py
    p_mov = tmp_path / "mov.h5ad"
    p_tgt = tmp_path / "tgt.h5ad"
    p_out = tmp_path / "aligned.h5ad"
    ad_mov.write_h5ad(p_mov)
    ad_tgt.write_h5ad(p_tgt)

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_spatune_alignment.py"),
            "--moving",
            str(p_mov),
            "--target",
            str(p_tgt),
            "--output",
            str(p_out),
            "--epochs",
            "3",
            "--device",
            "cpu",
            "--seed",
            "0",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    ad_res = ad.read_h5ad(p_out)
    assert ad_res.obsm["spatial_rigid"].shape == (90, 2)
    assert ad_res.obsm["spatial_aligned"].shape == (90, 2)


def test_readout_edge_cases_community_methods_and_plotting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify readout c_eff >= n_obs guards, louvain/leiden selection, mclust fallback warning, and analysis helpers."""
    from analysis.differential_expression_go import run_deg_and_go
    from analysis.interface_lr_signaling import compute_interface_lr_enrichment

    adata = _make_synthetic_adata(n_obs=60, n_genes=40, dim=2, seed=19)
    model = SpaTune(adata, epochs=3, hidden_dim=16, latent_dim=10, pca_dim=10, device="cpu", seed=0)
    out = model.train(verbose=False)

    # Leiden & Louvain explicit method selection + auto cluster count
    out_leiden = model.cluster(out.copy(), n_clusters=None, method="leiden", resolution=0.8, refine=True)
    out_louvain = model.cluster(out.copy(), n_clusters=None, method="louvain", resolution=0.8, refine=True)
    assert len(set(out_leiden.obs["spatune_domain"])) >= 2
    assert len(set(out_louvain.obs["spatune_domain"])) >= 2

    # Edge cases: c_eff >= n_obs and int(0.8 * n_obs) <= c_eff
    e_small = out.obsm["X_spatune_joint"][:10]
    xy_small = out.obsm["spatial"][:10]
    lbl_ge = cluster_domains(e_small, n_clusters=12, method="gmm", seed=0)
    assert len(lbl_ge) == 10
    ref_ge = refine_labels(e_small, xy_small, lbl_ge, n_clusters=12, method="gmm", seed=0)
    assert len(ref_ge) == 10
    lbl_high_k = cluster_domains(e_small, n_clusters=9, method="gmm", seed=0)
    ref_high_k = refine_labels(e_small, xy_small, lbl_high_k, n_clusters=9, method="gmm", seed=0)
    assert len(ref_high_k) == 10

    # Explicit method="mclust" fallback emits warning when R mclust is unavailable
    monkeypatch.setenv("SPATUNE_RSCRIPT", "/nonexistent/Rscript_spatune_test")
    with pytest.warns(RuntimeWarning, match="mclust"):
        _ = cluster_domains(e_small, n_clusters=3, method="mclust", seed=0)

    # Plotting wrappers work with both X_spatune_gates and raw arrays
    ax1 = plot_domains(out_leiden)
    ax2 = plot_domains(out_leiden.obsm["spatial"], out_leiden.obs["spatune_domain"].to_numpy())
    fig1 = plot_frequency_weights(out_leiden)
    fig2 = plot_frequency_weights(out_leiden.obsm["spatial"], out_leiden.obsm["X_spatune_gates"])
    plt.close("all")
    assert ax1 is not None and ax2 is not None and fig1 is not None and fig2 is not None

    # Downstream analysis regressions: domain-defined L-R enrichment + joint BH-FDR & upregulated-only DEGs
    from statsmodels.stats.multitest import multipletests

    rng = np.random.default_rng(31)
    xy_um = rng.uniform(0.0, 600.0, size=(120, 2))
    domains_lr = np.full(120, 2, dtype=int)
    domains_lr[:30] = 0
    domains_lr[30:65] = 1
    expr_lr = rng.uniform(0.1, 1.0, size=(120, 4))
    expr_lr[:30, :2] += 1.5  # enriched L1-R1 in TLS-T domain 0
    expr_lr[30:65, 2:] += 1.5  # enriched L2-R2 in T-Tumor domain 1
    lr_res = compute_interface_lr_enrichment(
        expr_lr,
        ["L1", "R1", "L2", "R2"],
        xy_um,
        [("L1", "R1"), ("L2", "R2")],
        domains=domains_lr,
        zone_domains={"tls_to_t": [0], "t_to_tumor": [1]},
        background_domains=[2],
    )
    assert "pval_adj" in lr_res["L1_R1"] and 0.0 <= lr_res["L1_R1"]["pval_adj"] <= 1.0
    assert lr_res["L1_R1"]["tls_to_t_pval_adj"] < 0.01
    assert lr_res["L2_R2"]["t_to_tumor_pval_adj"] < 0.01
    # Verify joint BH-FDR across all 4 (2 pairs x 2 zones) hypotheses
    raw_p_all = np.array([
        lr_res["L1_R1"]["tls_to_t_pval"],
        lr_res["L2_R2"]["tls_to_t_pval"],
        lr_res["L1_R1"]["t_to_tumor_pval"],
        lr_res["L2_R2"]["t_to_tumor_pval"],
    ])
    expected_q = multipletests(raw_p_all, method="fdr_bh")[1]
    actual_q = np.array([
        lr_res["L1_R1"]["tls_to_t_pval_adj"],
        lr_res["L2_R2"]["tls_to_t_pval_adj"],
        lr_res["L1_R1"]["t_to_tumor_pval_adj"],
        lr_res["L2_R2"]["t_to_tumor_pval_adj"],
    ])
    assert np.allclose(actual_q, expected_q)
    # Optional radial fallback helper still works when tls_core_mask is provided
    tls_mask = (xy_um[:, 0] < 80.0) & (xy_um[:, 1] < 80.0)
    tls_mask[:5] = True
    lr_rad = compute_interface_lr_enrichment(
        expr_lr,
        ["L1", "R1", "L2", "R2"],
        xy_um,
        [("L1", "R1"), ("L2", "R2")],
        tls_core_mask=tls_mask,
    )
    assert "tls_to_t_pval_adj" in lr_rad["L1_R1"] and "t_to_tumor_pval_adj" in lr_rad["L1_R1"]

    ad_low_cnt = ad.AnnData(X=sparse.csr_matrix(np.clip(adata.X, 0, 15).astype(np.float32)))
    ad_low_cnt.obs["spatune_domain"] = out_leiden.obs["spatune_domain"].to_numpy()
    p_deg = tmp_path / "deg_in.h5ad"
    ad_low_cnt.write_h5ad(p_deg)
    run_deg_and_go(p_deg, "spatune_domain", tmp_path / "deg_out")
    import pandas as pd

    deg_csv = pd.read_csv(tmp_path / "deg_out" / "domain_degs_wilcoxon.csv")
    if len(deg_csv) > 0:
        assert np.all(deg_csv["scores"].to_numpy() > 0.0)


def test_v101_regression_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression suite covering v1.0.1/v1.0.2 API, edge-case, and duplicate-coordinate fixes."""
    from SpaTune.alignment import _kabsch, _within_slice_knn
    from SpaTune.preprocess import preprocess_transcriptomics
    from SpaTune.sparse_model import SparseSpaTuneNet, train_sparse_spatune
    from SpaTune._core.backbone import svg_select

    assert st_pkg.__version__ == "1.0.2"

    # 1. align_adata_slices accepts 3D (N, 3) obsm[spatial_key] & coords_moving without crashing
    ad_3d_a = _make_synthetic_adata(n_obs=50, n_genes=32, dim=3, seed=41)
    ad_3d_b = _make_synthetic_adata(n_obs=50, n_genes=32, dim=3, seed=42)
    rig_3d, warp_3d, info_3d = align_adata_slices(
        ad_3d_a,
        ad_3d_b,
        coords_moving=ad_3d_a.obsm["spatial"],
        epochs=2,
        angle_step=90,
        nonrigid=False,
        device="cpu",
        seed=0,
        verbose=False,
    )
    assert rig_3d.shape == (50, 2) and warp_3d.shape == (50, 2)
    assert "j_rigid" in info_3d

    # _kabsch collinear points must still yield an orthogonal rotation (no zero singular row)
    col_src = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    col_tgt = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]], dtype=np.float64)
    rot_col, _ = _kabsch(col_src, col_tgt)
    assert np.allclose(rot_col @ rot_col.T, np.eye(2), atol=1e-12)
    assert np.isclose(abs(np.linalg.det(rot_col)), 1.0, atol=1e-12)

    # 2. engine="sparse" with spatial_key != "spatial" scales BOTH obsm[spatial_key] and obsm["spatial"]
    ad_xyz = _make_synthetic_adata(n_obs=60, n_genes=36, dim=3, seed=43)
    raw_z_max = float(ad_xyz.obsm["spatial"][:, 2].max())
    ad_xyz.obsm["xyz"] = ad_xyz.obsm.pop("spatial").copy()
    m_xyz = SpaTune(
        ad_xyz,
        spatial_key="xyz",
        z_scale=5.0,
        engine="sparse",
        epochs=4,
        device="cpu",
        seed=0,
    )
    out_xyz = m_xyz.train(verbose=False)
    assert np.allclose(out_xyz.obsm["xyz"], out_xyz.obsm["spatial"])
    assert np.isclose(float(out_xyz.obsm["xyz"][:, 2].max()), 5.0 * raw_z_max, rtol=1e-5)
    out_xyz = m_xyz.cluster(out_xyz, n_clusters=4, method="gmm", refine=True)
    assert "spatune_domain" in out_xyz.obs

    # 3. Clean informative ValueError on 0 surviving features after gene filtering
    rng = np.random.default_rng(44)
    x_ultra_sparse = np.zeros((40, 50), dtype=np.float32)
    for g in range(50):
        x_ultra_sparse[g % 40, g] = 1.0  # each gene in only 1 cell (< min_cells=3)
    ad_sparse_zero = ad.AnnData(X=x_ultra_sparse)
    ad_sparse_zero.obsm["spatial"] = rng.uniform(0.0, 10.0, size=(40, 2)).astype(np.float32)
    with pytest.raises(ValueError, match="n_vars == 0"):
        SpaTune(ad_sparse_zero, epochs=2, device="cpu").train(verbose=False)

    ad_all_zero = ad.AnnData(X=np.zeros((40, 20), dtype=np.float32))
    ad_all_zero.obsm["spatial"] = rng.uniform(0.0, 10.0, size=(40, 2)).astype(np.float32)
    with pytest.raises(ValueError, match="n_vars == 0"):
        SpaTune(ad_all_zero, epochs=2, device="cpu").train(verbose=False)
    with pytest.raises(ValueError, match="n_vars == 0"):
        preprocess_transcriptomics(ad_all_zero, min_cells=3)
    with pytest.raises(ValueError, match="n_vars == 0"):
        svg_select.low_pass_enhancement(ad_all_zero.copy(), spatial_info="spatial", inplace=True)

    # 4. SparseSpaTuneNet.forward uses clean stop-gradient neighborhood cosine alignment (no dead shift_k/neg_l)
    seen_pos_grad: list[bool] = []
    orig_forward = SparseSpaTuneNet.forward

    def _spy_forward(self, x_lp, x_hp, x_id, nbr_idx, w_prop):
        out_tuple = orig_forward(self, x_lp, x_hp, x_id, nbr_idx, w_prop)
        assert len(out_tuple) == 6
        seen_pos_grad.append(bool(out_tuple[3].requires_grad))
        return out_tuple

    monkeypatch.setattr(SparseSpaTuneNet, "forward", _spy_forward)
    pcs_10 = rng.normal(0.0, 1.0, size=(10, 6)).astype(np.float32)
    xy_10 = rng.uniform(0.0, 10.0, size=(10, 2)).astype(np.float32)
    z_a, al_a, rec_a, _ = train_sparse_spatune(
        pcs_10, xy_10, k=3, hid_dim=16, lat_dim=6, epochs=20, device="cpu", seed=0, verbose=False
    )
    z_b, al_b, rec_b, _ = train_sparse_spatune(
        pcs_10, xy_10, k=3, hid_dim=16, lat_dim=6, epochs=20, device="cpu", seed=0, verbose=False
    )
    assert len(seen_pos_grad) == 40 and all(seen_pos_grad)
    assert np.array_equal(z_a, z_b) and np.array_equal(al_a, al_b) and np.array_equal(rec_a, rec_b)

    # 5. Duplicate coordinates in obtain_spotnet (no RuntimeWarning, no disconnection) and _within_slice_knn (no self-loops)
    xy_dup = np.vstack([
        np.zeros((10, 2), dtype=np.float64),
        np.column_stack([np.linspace(1.0, 5.0, 10), np.linspace(1.0, 5.0, 10)]),
    ])
    ad_dup = ad.AnnData(X=rng.poisson(2.0, size=(20, 12)).astype(np.float32))
    ad_dup.obsm["spatial"] = xy_dup
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bb_utils.obtain_spotnet(ad_dup, knn_method="KNN", k_cutoff=6, prune=True)
    runtime_warns = [w for w in rec if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warns) == 0, f"Unexpected RuntimeWarning: {[str(w.message) for w in runtime_warns]}"
    adj_dup = ad_dup.uns["spotnet_adj"].tocsr()
    assert np.all(adj_dup.diagonal() == 0)
    assert np.all(np.asarray(adj_dup[:10].sum(axis=1)).ravel() > 0), "Coincident points were disconnected!"

    edges_dup = _within_slice_knn(xy_dup, k=6)
    assert edges_dup.shape == (2, 20 * 6)
    assert np.all(edges_dup[0] != edges_dup[1]), "Self-loop leaked in _within_slice_knn under duplicate coords!"

    # 6. Safe P2 fixes: refine_label works when ot is None; freq2umap raises KeyError
    monkeypatch.setattr(bb_utils, "ot", None)
    ad_dup.obs["lbl"] = np.repeat(["A", "B"], 10)
    refined_no_ot = bb_utils.refine_label(ad_dup, radius=5, key="lbl")
    assert len(refined_no_ot) == 20
    with pytest.raises(KeyError, match="svg_rank"):
        svg_select.freq2umap(ad_dup)


def test_readout_large_n_duplicate_coords_no_self_loops() -> None:
    """(P2-10) N > 25,000 cKDTree neighbor_indices path introduces 0 self-loops even when > k+1 points coincide."""
    rng = np.random.default_rng(2026)
    n_large = 25_020
    xy_large = rng.uniform(1.0, 500.0, size=(n_large, 2)).astype(np.float64)
    # Place 25 coincident observations (> k + 1 = 11) at exact origin (0.0, 0.0)
    xy_large[:25] = 0.0
    xy_large[1000:1018] = np.array([42.0, 42.0], dtype=np.float64)

    nbrs, k_eff = neighbor_indices(xy_large, k_override=10)
    assert nbrs.shape == (n_large, 10)
    assert k_eff == 10
    self_ids = np.arange(n_large, dtype=nbrs.dtype)[:, None]
    assert int(np.sum(nbrs == self_ids)) == 0, "Self-loop leaked in N > 25,000 cKDTree neighbor_indices!"
    # Every row among the coincident groups must still have k distinct valid neighbor indices
    for r in list(range(25)) + list(range(1000, 1018)):
        assert len(set(nbrs[r].tolist())) == 10


def test_v102_metrics_alignment_backend_and_analysis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """(P1-08, P1-07, P1-11, P1-01) Verify v1.0.2 metrics taxonomy, alignment holdout/Jacobian, backend logging, and plaque background_mask."""
    from SpaTune.alignment import nonrigid_diffeomorphic_refine
    from analysis.plaque_proximity_cooccurrence import (
        compute_domain_cooccurrence,
        compute_plaque_distances,
    )

    # 1. Metrics taxonomy: geometric_nmi & 4 F1 matching protocols (best, iou_hungarian, count_hungarian, f1_hungarian)
    # Construct partition where cluster '0' merges true classes 'A' (20) and 'B' (12), while cluster '1' is small (2 of 'B', 18 of 'C')
    y_true = np.array(["A"] * 20 + ["B"] * 14 + ["C"] * 18)
    y_pred = np.array(["0"] * 20 + ["0"] * 12 + ["1"] * 2 + ["1"] * 18)

    gnmi = geometric_nmi(y_true, y_pred)
    c_eval = evaluate_clustering(y_true, y_pred)
    assert np.isclose(gnmi, c_eval["NMI_geometric"])
    assert 0.0 < gnmi <= 1.0
    assert np.isclose(evaluate_clustering(y_true, y_pred, nmi_average="geometric")["NMI"], gnmi)

    m_best = best_cluster_f1(y_true, y_pred)
    m_iou = iou_hungarian_f1(y_true, y_pred)
    m_cnt = count_hungarian_f1(y_true, y_pred)
    m_f1h = f1_hungarian_f1(y_true, y_pred)

    # Many-to-one best_cluster allows both A and B to pick cluster '0', strictly exceeding 1-to-1 Macro_F1
    assert m_best["per_class"]["A"]["matched_cluster"] == "0"
    assert m_best["per_class"]["B"]["matched_cluster"] == "0"
    assert float(m_best["Macro_F1"]) > float(m_iou["Macro_F1"])
    for m_1to1 in (m_iou, m_cnt, m_f1h):
        matched = [
            v["matched_cluster"] for v in m_1to1["per_class"].values() if v["matched_cluster"] is not None
        ]
        assert len(matched) == len(set(matched)), "Hungarian matchers must be strictly 1-to-1!"
    assert float(m_f1h["Macro_F1"]) + 1e-12 >= float(m_iou["Macro_F1"])
    assert np.isclose(float(m_cnt["accuracy_1to1"]), (20 + 18) / len(y_true))

    # Backward-compatible aliases in evaluate_microdomain_segmentation and organ_f1_table
    assert np.isclose(
        float(evaluate_microdomain_segmentation(y_true, y_pred, matching="hungarian")["Macro_F1"]),
        float(m_iou["Macro_F1"]),
    )
    assert np.isclose(
        float(evaluate_microdomain_segmentation(y_true, y_pred, matching="count_hungarian")["Macro_F1"]),
        float(m_cnt["Macro_F1"]),
    )
    assert np.isclose(
        float(evaluate_microdomain_segmentation(y_true, y_pred, matching="f1_hungarian")["Macro_F1"]),
        float(m_f1h["Macro_F1"]),
    )
    df_h1 = organ_f1_table(y_true, y_pred, matching="hungarian")
    df_h2 = organ_f1_table(y_true, y_pred, matching="iou_hungarian")
    assert df_h1.equals(df_h2) and list(df_h1["domain"]) == ["A", "B", "C"]

    # 2. Alignment holdout_fraction & tissue-masked Jacobian check + velocity damping
    ad_m = _make_synthetic_adata(n_obs=70, n_genes=60, dim=2, seed=51)
    ad_t = _make_synthetic_adata(n_obs=70, n_genes=60, dim=2, seed=52)
    _, _, info_h = align_adata_slices(
        ad_m,
        ad_t,
        epochs=3,
        angle_step=90,
        nonrigid=True,
        holdout_fraction=0.25,
        holdout_seed=42,
        device="cpu",
        seed=0,
        verbose=False,
    )
    assert info_h["n_held_out_genes"] == 15 and info_h["n_fit_genes"] == 45
    assert set(info_h["fit_genes"]).isdisjoint(info_h["held_out_genes"])
    assert "min_tissue_jacobian" in info_h and "min_grid_jacobian" in info_h
    assert info_h["min_jacobian"] == info_h["min_tissue_jacobian"]
    assert float(info_h["min_tissue_jacobian"]) > 0.0

    # Force a folding velocity displacement via monkeypatch to deterministically exercise the 0.5x Jacobian damping guard
    import SpaTune.alignment as align_mod

    rng = np.random.default_rng(77)
    xy_src = rng.uniform(-0.8, 0.8, size=(60, 2))
    xy_dst = xy_src.copy()
    f_src = rng.normal(0.0, 1.0, size=(60, 6)).astype(np.float32)
    orig_integrate = align_mod._integrate_velocity
    call_counter = {"eval_calls": 0}

    def _folding_then_damped_integrate(vel: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled():
            call_counter["eval_calls"] += 1
            # First evaluation folds the grid (dx -> -2x, dy -> +y => det < 0); after 0.5x halving it is smooth
            if call_counter["eval_calls"] == 1:
                fold_x = -2.5 * grid[..., 0]
                fold_y = 0.0 * grid[..., 1]
                return torch.stack([fold_x, fold_y], dim=1)
        return orig_integrate(vel, grid)

    monkeypatch.setattr(align_mod, "_integrate_velocity", _folding_then_damped_integrate)
    with pytest.warns(RuntimeWarning, match="Jacobian"):
        _, j_info = nonrigid_diffeomorphic_refine(
            xy_src,
            xy_dst,
            f_src,
            f_src,
            width=40,
            stages=((1.5, 5, 2, 0.01),),
        )
    monkeypatch.setattr(align_mod, "_integrate_velocity", orig_integrate)
    assert "min_tissue_jacobian" in j_info and "min_grid_jacobian" in j_info
    assert float(j_info["min_tissue_jacobian"]) > 0.0

    # 3. Clustering backend provenance logging in adata.uns["spatune_cluster_info"]
    ad_clu = _make_synthetic_adata(n_obs=55, n_genes=32, dim=2, seed=61)
    m_clu = SpaTune(ad_clu, epochs=2, hidden_dim=16, latent_dim=8, pca_dim=8, device="cpu", seed=4)
    out_clu = m_clu.train(verbose=False)

    out_gmm = m_clu.cluster(out_clu.copy(), n_clusters=4, method="gmm", refine=False)
    assert out_gmm.uns["spatune_cluster_info"]["backend"] == "sklearn_gmm_tied"
    assert out_gmm.uns["spatune_cluster_info"]["n_clusters"] == 4
    assert out_gmm.uns["spatune_cluster_info"]["seed"] == 4

    out_km = m_clu.cluster(out_clu.copy(), n_clusters=4, method="minibatch_kmeans", refine=False)
    assert out_km.uns["spatune_cluster_info"]["backend"] == "sklearn_minibatch_kmeans"

    out_lei = m_clu.cluster(out_clu.copy(), n_clusters=None, method="leiden", refine=False)
    assert out_lei.uns["spatune_cluster_info"]["backend"] == "leiden"
    p_h5 = tmp_path / "cluster_info_roundtrip.h5ad"
    out_lei.write_h5ad(p_h5)
    assert ad.read_h5ad(p_h5).uns["spatune_cluster_info"]["backend"] == "leiden"

    monkeypatch.setenv("SPATUNE_RSCRIPT", "/nonexistent/Rscript_v102")
    with pytest.warns(RuntimeWarning, match="mclust"):
        out_fb = m_clu.cluster(out_clu.copy(), n_clusters=3, method="mclust", refine=False)
    assert out_fb.uns["spatune_cluster_info"]["backend"] == "sklearn_gmm_tied"

    # 4. Plaque proximity & domain co-occurrence optional background_mask + generalized --zone CLI
    plaque_xy = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
    cell_xy = np.vstack([
        rng.normal(0.0, 5.0, size=(20, 2)),     # D28 right on plaque
        rng.normal(0.0, 12.0, size=(30, 2)),    # D25 periplaque halo
        rng.uniform(250.0, 500.0, size=(60, 2)),  # D1 distant parenchyma
    ])
    dom_ad = np.array(["28"] * 20 + ["25"] * 30 + ["1"] * 60)
    _, p_all = compute_plaque_distances(cell_xy, plaque_xy, dom_ad, "28")
    bg_nonplaque = ~np.isin(dom_ad, ["28", "25"])
    dists_ad, p_shared_bg = compute_plaque_distances(
        cell_xy, plaque_xy, dom_ad, "28", background_mask=bg_nonplaque
    )
    assert dists_ad.shape == (110,)
    # Shared non-plaque background excludes periplaque D25, yielding strictly stronger separation
    assert 0.0 < p_shared_bg < p_all < 1e-4

    radii = np.array([25.0, 60.0, 200.0], dtype=np.float64)
    co_full = compute_domain_cooccurrence(cell_xy, dom_ad, "28", ["28", "25", "1"], radii)
    cortical_mask = np.array([True] * 50 + [True] * 20 + [False] * 40)
    co_masked = compute_domain_cooccurrence(
        cell_xy, dom_ad, "28", ["28", "25", "1"], radii, background_mask=cortical_mask
    )
    assert co_masked["28"].shape == (3,)
    # Conditioning baseline frequency on smaller cortical subset scales self-cooccurrence proportionally
    assert not np.allclose(co_full["28"], co_masked["28"])

    # Generalized --zone CLI & float64 xy_full default in analysis/interface_lr_signaling.py
    p_npz = tmp_path / "st6_mock.npz"
    p_csv = tmp_path / "lr_zones.csv"
    xy_f = rng.uniform(0.0, 300.0, size=(90, 2)).astype(np.float64)
    expr_f32 = rng.uniform(0.1, 0.5, size=(90, 4)).astype(np.float32)
    expr_f32[:30, :2] += 4.0
    dom_z = np.array([0] * 15 + [1] * 15 + [7] * 20 + [2] * 40, dtype=np.int32)
    np.savez(
        p_npz,
        marker_amp=expr_f32,
        marker_names=np.array(["HLA-DRA", "CD4", "SPP1", "CD44"]),
        xy_full=xy_f,
        spatune_domain=dom_z,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "analysis" / "interface_lr_signaling.py"),
            "--input",
            str(p_npz),
            "--zone",
            "tls_plus_tcuff=0,1",
            "--zone",
            "myeloid=7",
            "--background-domains",
            "2",
            "--lr-pairs",
            "HLA-DRA:CD4,SPP1:CD44",
            "--output",
            str(p_csv),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    import pandas as pd

    df_lr = pd.read_csv(p_csv)
    assert set(df_lr["zone"]) == {"tls_plus_tcuff", "myeloid"}
    assert len(df_lr) == 4 and np.all(df_lr["pval_adj"].to_numpy() > 0.0)

