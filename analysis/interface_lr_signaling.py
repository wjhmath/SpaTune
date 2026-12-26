"""Interface ligand-receptor signaling enrichment across TLS-to-tumor boundaries (Methods 4.12)."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


def compute_interface_lr_enrichment(
    expr_mat: np.ndarray,
    gene_names: list[str],
    coords_um: np.ndarray,
    tls_core_mask: np.ndarray,
    lr_pairs: list[tuple[str, str]],
    k: int = 6,
) -> dict[str, dict[str, float]]:
    """Compute local ligand-receptor activity and one-sided Mann-Whitney U enrichment across TLS interfaces."""
    x_dense = expr_mat.toarray() if sparse.issparse(expr_mat) else np.asarray(expr_mat, dtype=np.float64)
    xy = np.asarray(coords_um, dtype=np.float64)
    nbrs = cKDTree(xy).query(xy, k=k + 1)[1][:, 1:]
    dist_um = cKDTree(xy[tls_core_mask]).query(xy, k=1)[0]

    zone_tls_t = dist_um <= 160.0
    zone_t_tum = (dist_um > 160.0) & (dist_um <= 320.0)
    bg_mask = dist_um > 360.0

    g2i = {g: i for i, g in enumerate(gene_names)}
    results: dict[str, dict[str, float]] = {}
    keys: list[str] = []
    p1_list: list[float] = []
    p2_list: list[float] = []

    for lig, rec in lr_pairs:
        key = f"{lig}_{rec}"
        lv = x_dense[:, g2i[lig]]
        rv = x_dense[:, g2i[rec]]
        lr_val = np.sqrt(np.maximum(0.0, 0.5 * (lv * rv[nbrs].mean(axis=1) + rv * lv[nbrs].mean(axis=1))))
        _, p_z1 = mannwhitneyu(lr_val[zone_tls_t], lr_val[bg_mask], alternative="greater")
        _, p_z2 = mannwhitneyu(lr_val[zone_t_tum], lr_val[bg_mask], alternative="greater")
        p1 = float(p_z1) if np.isfinite(p_z1) else 1.0
        p2 = float(p_z2) if np.isfinite(p_z2) else 1.0
        keys.append(key)
        p1_list.append(p1)
        p2_list.append(p2)
        results[key] = {
            "tls_to_t_mean": float(np.log2(lr_val[zone_tls_t].mean() + 1.0)),
            "tls_to_t_pval": p1,
            "t_to_tumor_mean": float(np.log2(lr_val[zone_t_tum].mean() + 1.0)),
            "t_to_tumor_pval": p2,
        }

    if keys:
        q1_arr = multipletests(np.asarray(p1_list, dtype=np.float64), method="fdr_bh")[1]
        q2_arr = multipletests(np.asarray(p2_list, dtype=np.float64), method="fdr_bh")[1]
        for key, q1, q2 in zip(keys, q1_arr, q2_arr):
            results[key]["tls_to_t_pval_adj"] = float(q1)
            results[key]["t_to_tumor_pval_adj"] = float(q2)
            results[key]["pval_adj"] = float(min(q1, q2))

    return results
