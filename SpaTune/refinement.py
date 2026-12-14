"""Spatial domain clustering and two-stage statistical label refinement (Methods Section 4.7)."""

from __future__ import annotations

import numpy as np

from ._core.bridge import fuse_representation
from ._core.readout import (
    PERTURBATION_SEEDS,
    _fit_eee_once,
    apply_gate,
    run_exact_readout,
    vote_and_guard,
)


def combine_representations(
    z_emb: np.ndarray,
    u_pca: np.ndarray,
    latent_weight: float = 0.8,
    seed: int = 0,
) -> np.ndarray:
    """Combine learned spatial embedding Z and unpropagated PCs U into clustering matrix E."""
    _ = seed
    y, _ = fuse_representation(z_emb, u_pca, learned_weight=latent_weight)
    return y.astype(np.float32)


def cluster_domains(
    e_mat: np.ndarray,
    n_clusters: int | None = None,
    method: str = "auto",
    resolution: float = 0.8,
    seed: int = 0,
) -> np.ndarray:
    """Assign initial spatial domains c_i^(0) from joint clustering representation E."""
    coords_dummy = np.zeros((len(e_mat), 2), dtype=np.float64)
    heads = run_exact_readout(
        y=e_mat,
        coords=coords_dummy,
        obs_ids=None,
        n_clusters=n_clusters,
        method=method,
        refine=False,
        resolution=resolution,
        seed=seed,
    )
    return heads["raw"]


def refine_labels(
    e_mat: np.ndarray,
    coords: np.ndarray,
    initial_labels: np.ndarray,
    n_clusters: int,
    k_ref: int | None = None,
    n_replicates: int = 5,
    subsample_fraction: float = 0.8,
    method: str = "auto",
    seed: int = 0,
) -> np.ndarray:
    """Two-stage microdomain-preserving spatial label refinement (Methods Section 4.7).

    Stage 1: Exact upper-tail hypergeometric homotypic microcluster protection.
    Stage 2: Repeated subsampling co-clustering consensus verification.
    """
    y_arr = np.asarray(e_mat, dtype=np.float64)
    n_obs = len(y_arr)
    raw_lbl = np.asarray(initial_labels).astype(str)
    if method == "auto":
        method = "minibatch_kmeans" if n_obs > 100_000 else "mclust"

    _, guard_lbl, _ = vote_and_guard(raw_lbl, coords, ids=None, k_override=k_ref)
    if np.array_equal(raw_lbl, guard_lbl):
        return raw_lbl.copy()

    n_sub = max(n_clusters + 1, int(subsample_fraction * n_obs))
    seeds = PERTURBATION_SEEDS[:n_replicates] if n_replicates <= len(PERTURBATION_SEEDS) else tuple(100 + r for r in range(n_replicates))
    parts = []
    for p_seed in seeds:
        rng = np.random.default_rng(seed + p_seed)
        sub_idx = np.sort(rng.choice(n_obs, size=n_sub, replace=False))
        pi_r, _ = _fit_eee_once(y_arr[sub_idx], y_arr, n_clusters, method, seed=seed + p_seed)
        parts.append(pi_r)

    gate_lbl, _ = apply_gate(raw_lbl, guard_lbl, np.asarray(parts))
    return gate_lbl
