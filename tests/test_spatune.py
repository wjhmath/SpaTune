"""End-to-end smoke tests covering SpaTune 2D, proteomics, refinement, alignment, 3D, and metrics."""

from __future__ import annotations

import anndata as ad
import numpy as np

from SpaTune import (
    SpaTune,
    align_slices,
    evaluate_alignment,
    evaluate_clustering,
    evaluate_microdomain_segmentation,
)


def _make_synthetic_adata(n_obs: int = 120, n_genes: int = 60, dim: int = 2, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 10.0, size=(n_obs, dim)).astype(np.float32)
    labels = (coords[:, 0] > 5.0).astype(int) + 2 * (coords[:, 1] > 5.0).astype(int)
    # Create a small localized rare microdomain in the center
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


def test_2d_train_cluster_and_metrics() -> None:
    adata = _make_synthetic_adata(n_obs=120, n_genes=60, dim=2, seed=0)
    model = SpaTune(adata, epochs=5, hidden_dim=32, latent_dim=12, pca_dim=12, device="cpu", seed=0)
    out = model.train(verbose=False)
    out = model.cluster(out, n_clusters=5, method="gmm", refine=True)

    assert out.obsm["X_spatune"].shape == (120, 12)
    assert out.obsm["spatune_freq_weights"].shape == (120, 3)
    assert out.layers["spatune_reconstructed"].shape == (120, 60)

    c_metrics = evaluate_clustering(out.obs["truth"].to_numpy(), out.obs["spatune_domain"].to_numpy(), out.obsm["X_spatune"])
    m_metrics = evaluate_microdomain_segmentation(out.obs["truth"].to_numpy(), out.obs["spatune_domain"].to_numpy())
    assert -1.0 <= c_metrics["ARI"] <= 1.0
    assert 0.0 <= c_metrics["NMI"] <= 1.0
    assert 0.0 <= m_metrics["Macro_F1"] <= 1.0


def test_proteomics_and_3d_mode() -> None:
    adata_p = _make_synthetic_adata(n_obs=80, n_genes=47, dim=2, seed=1)
    out_p = SpaTune(adata_p, modality="proteomics", epochs=3, hidden_dim=16, latent_dim=8, pca_dim=10, device="cpu").train(verbose=False)
    assert out_p.obsm["X_spatune"].shape == (80, 8)

    adata_3d = _make_synthetic_adata(n_obs=90, n_genes=50, dim=3, seed=2)
    out_3d = SpaTune(adata_3d, epochs=3, hidden_dim=16, latent_dim=8, pca_dim=10, z_scale=1.5, device="cpu").train(verbose=False)
    assert out_3d.obsm["X_spatune"].shape == (90, 8)


def test_cross_slice_alignment() -> None:
    adata = _make_synthetic_adata(n_obs=100, n_genes=50, dim=2, seed=3)
    s2 = adata.obsm["spatial"].copy()
    theta = np.deg2rad(90.0)
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    s1 = (s2 - s2.mean(0)) @ rot + np.array([3.0, -2.0])
    feat = np.asarray(adata.X, dtype=np.float32)

    aligned, info = align_slices(s1, s2, feat, feat, nonrigid=False, angle_step=30)
    metrics = evaluate_alignment(aligned, s2, adata.obs["truth"].to_numpy(), adata.obs["truth"].to_numpy(), feat, feat)
    assert metrics["CI"] > 0.85
    assert "j_rigid" in info


def test_sparse_large_scale_engine():
    adata = _make_synthetic_adata(n_obs=120, n_genes=60, dim=2, seed=7)
    model = SpaTune(adata, modality="transcriptomics", engine="sparse", epochs=25, seed=0)
    out = model.train(verbose=False)
    out = model.cluster(out, n_clusters=4, method="minibatch_kmeans", refine=False)
    assert out.obsm["X_spatune"].shape == (120, 36)
    assert out.obsm["spatune_freq_weights"].shape == (120, 3)
    assert len(set(out.obs["spatune_domain"])) == 4


def test_fast_dual_and_marker_amplification():
    from SpaTune import amplify_markers_spatune

    adata = _make_synthetic_adata(n_obs=120, n_genes=60, dim=2, seed=11)
    model = SpaTune(adata, modality="transcriptomics", engine="fast_dual", epochs=25, seed=0)
    out = model.train(verbose=False)
    out = model.cluster(out, n_clusters=4, method="gmm", refine=False)
    assert out.obsm["X_spatune"].shape[0] == 120
    assert out.obsm["spatune_freq_weights"].shape == (120, 3)

    nbr_idx, w_prun, w_full = model._fast_dual_graphs
    x_sub = out.X[:, :5].toarray() if hasattr(out.X, "toarray") else out.X[:, :5]
    amp = amplify_markers_spatune(x_sub, out.obsm["spatune_freq_weights"], nbr_idx, w_prun, w_full)
    assert amp.shape == (120, 5)
