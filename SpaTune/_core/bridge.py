"""Exact expression block construction and equal-energy representation fusion.

Line-by-line aligned with frozen expression_core.py, construction.py, and bridge/fusion.py.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA


def normalize_block(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Zero-center columns and scale rows to unit root-mean-square norm."""
    x = np.asarray(values, dtype=np.float64)
    centered = x - x.mean(axis=0, keepdims=True)
    scale = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return centered / scale, scale


def build_expression_block(
    x_mat,
    n_components: int = 30,
    is_counts: bool = True,
) -> tuple[np.ndarray, dict]:
    """Build centered, unit-RMS PCA expression block across all eligible features."""
    if is_counts:
        x_csr = sparse.csr_matrix(x_mat)
        total = np.asarray(x_csr.sum(axis=1)).ravel()
        total = np.where(total > 0, total, 1.0)
        x_norm = sparse.diags(10000.0 / total) @ x_csr.astype(np.float64)
        x_norm.data = np.log1p(x_norm.data)
        dense = x_norm.toarray()
    else:
        dense = x_mat.toarray() if sparse.issparse(x_mat) else np.asarray(x_mat, dtype=np.float64)
        dense = np.asarray(dense, dtype=np.float64)

    k_pca = min(n_components, dense.shape[0] - 1, dense.shape[1])
    pc = PCA(n_components=k_pca, svd_solver="full")
    raw = pc.fit_transform(dense)
    normed, scale = normalize_block(raw)
    return normed, {
        "components": pc.components_,
        "mean": pc.mean_,
        "block_scale": scale,
        "explained_variance_ratio": pc.explained_variance_ratio_,
    }


def fuse_representation(
    z_learned: np.ndarray,
    expr_block: np.ndarray,
    learned_weight: float = 0.8,
) -> tuple[np.ndarray, dict]:
    """Fuse learned bottleneck Z and unsmoothed expression block into clustering representation Y."""
    z_norm, z_scale = normalize_block(z_learned)
    expr_norm, _ = normalize_block(expr_block)
    combined = np.concatenate(
        [
            np.sqrt(learned_weight) * z_norm,
            np.sqrt(1.0 - learned_weight) * expr_norm,
        ],
        axis=1,
    )
    out_dim = min(z_norm.shape[1], combined.shape[0] - 1, combined.shape[1])
    pc = PCA(n_components=out_dim, svd_solver="full")
    y = pc.fit_transform(combined)
    return y, {
        "learned_scale": z_scale,
        "components": pc.components_,
        "mean": pc.mean_,
        "explained_variance_ratio": pc.explained_variance_ratio_,
    }
