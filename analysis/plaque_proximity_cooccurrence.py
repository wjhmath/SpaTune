"""Amyloid-beta plaque proximity and multi-radius spatial domain co-occurrence (Methods Section 4.12)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu


def compute_plaque_distances(
    cell_xy_um: np.ndarray,
    plaque_xy_um: np.ndarray,
    domains: np.ndarray,
    target_domain: str,
) -> tuple[np.ndarray, float]:
    """Compute nearest A-beta plaque distance per cell and one-sided Mann-Whitney U P-value."""
    dists, _ = cKDTree(np.asarray(plaque_xy_um, dtype=np.float64)).query(
        np.asarray(cell_xy_um, dtype=np.float64), k=1
    )
    mask = np.asarray(domains).astype(str) == str(target_domain)
    _, p_val = mannwhitneyu(dists[mask], dists[~mask], alternative="less")
    return dists, float(p_val)


def compute_domain_cooccurrence(
    xy_um: np.ndarray,
    domains: np.ndarray,
    anchor_domain: str,
    target_domains: list[str],
    radii_um: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute conditional domain co-occurrence ratios across radial shells up to max(radii_um)."""
    xy = np.asarray(xy_um, dtype=np.float64)
    dom = np.asarray(domains).astype(str)
    anchor_idx = np.flatnonzero(dom == str(anchor_domain))
    tree = cKDTree(xy)
    nbrs = tree.query_ball_point(xy[anchor_idx], r=float(np.max(radii_um)))

    all_dists, all_lbls = [], []
    for ai, idx_list in zip(anchor_idx, nbrs):
        arr = np.asarray(idx_list, dtype=np.int64)
        arr = arr[arr != ai]
        if len(arr) > 0:
            all_dists.append(np.linalg.norm(xy[arr] - xy[ai], axis=1))
            all_lbls.append(dom[arr])
    if not all_dists:
        return {t: np.zeros(len(radii_um), dtype=np.float64) for t in target_domains}
    all_dists = np.concatenate(all_dists)
    all_lbls = np.concatenate(all_lbls)

    global_freq = {t: max(float(np.mean(dom == t)), 1e-12) for t in target_domains}
    ratios: dict[str, list[float]] = {t: [] for t in target_domains}
    for r in radii_um:
        m = all_dists <= r
        sub = all_lbls[m]
        denom = max(len(sub), 1)
        for t in target_domains:
            ratios[t].append(float(np.sum(sub == t)) / denom / global_freq[t])
    return {t: np.asarray(v, dtype=np.float64) for t, v in ratios.items()}
