"""Local low- and high-frequency spectral energy quantification (Methods Section 4.10)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from scipy import sparse

from SpaTune.graph import build_spatial_graph


def compute_local_spectral_energy(
    expr_mat: np.ndarray,
    coords: np.ndarray,
    k: int = 6,
    n_steps: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-unit low-frequency and high-frequency spectral energies (L2 norms)."""
    x_arr = expr_mat.toarray() if sparse.issparse(expr_mat) else np.asarray(expr_mat)
    x = np.asarray(x_arr, dtype=np.float64)
    x_z = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-8)

    adj = build_spatial_graph(coords, k=k, prune_outliers=False)
    n = adj.shape[0]
    a_hat = (adj + sparse.eye(n, format="csr")).tocsr()
    deg = np.asarray(a_hat.sum(axis=1)).ravel()
    s_low = sparse.diags(1.0 / np.maximum(deg, 1e-12)) @ a_hat

    x_low = x_z.copy()
    for _ in range(n_steps):
        x_low = s_low @ x_low
    x_high = x_z - x_low

    return np.linalg.norm(x_low, axis=1), np.linalg.norm(x_high, axis=1)
