"""Spatial domain clustering and two-stage statistical label refinement (Methods Section 4.7)."""

from __future__ import annotations

import warnings

import numpy as np

from ._core.bridge import fuse_representation
from ._core.readout import (
    PERTURBATION_SEEDS,
    _community_subsample_partition,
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
    resolution: float = 0.8,
    sections: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Two-stage microdomain-preserving spatial label refinement (Methods Section 4.7).

    Stage 1: Exact upper-tail hypergeometric homotypic microcluster protection.
    Stage 2: Repeated subsampling co-clustering consensus verification.
    """
    y_arr = np.asarray(e_mat, dtype=np.float64)
    n_obs = len(y_arr)
    raw_lbl = np.asarray(initial_labels).astype(str)
    if n_obs <= 2:
        return raw_lbl.copy()

    c_eff = int(n_clusters)
    if c_eff <= 1 or c_eff >= n_obs or len(np.unique(raw_lbl)) >= n_obs:
        if c_eff >= n_obs or len(np.unique(raw_lbl)) >= n_obs:
            warnings.warn(
                f"Skipping spatial label refinement because n_clusters ({c_eff}) >= n_obs ({n_obs}) "
                "or all clusters are singletons; preserving initial labels.",
                RuntimeWarning,
                stacklevel=2,
            )
        return raw_lbl.copy()

    explicit_mclust = method == "mclust"
    fit_method = ("minibatch_kmeans" if n_obs > 100_000 else "mclust") if method == "auto" else method

    _, guard_lbl, _ = vote_and_guard(raw_lbl, coords, ids=None, k_override=k_ref, sections=sections)
    if np.array_equal(raw_lbl, guard_lbl):
        return guard_lbl.copy()

    n_sub = min(n_obs - 1, max(c_eff, int(subsample_fraction * n_obs)))
    if n_sub < 2:
        return guard_lbl.copy()

    seeds = (
        PERTURBATION_SEEDS[:n_replicates]
        if n_replicates <= len(PERTURBATION_SEEDS)
        else tuple(100 + r for r in range(n_replicates))
    )
    parts = []
    warned_fallback = False
    for p_seed in seeds:
        rng = np.random.default_rng(seed + p_seed)
        sub_idx = np.sort(rng.choice(n_obs, size=n_sub, replace=False))
        if fit_method in ("leiden", "louvain"):
            pi_r = _community_subsample_partition(
                y_arr[sub_idx],
                y_arr,
                resolution=resolution,
                method=fit_method,
                seed=seed + p_seed,
            )
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pi_r, _ = _fit_eee_once(
                    y_arr[sub_idx],
                    y_arr,
                    c_eff,
                    fit_method,
                    seed=seed + p_seed,
                    warn_on_fallback=(explicit_mclust and not warned_fallback),
                )
            for w in caught:
                warnings.warn(w.message, w.category, stacklevel=2)
                warned_fallback = True
        parts.append(pi_r)

    gate_lbl, _ = apply_gate(raw_lbl, guard_lbl, np.asarray(parts))
    return gate_lbl
