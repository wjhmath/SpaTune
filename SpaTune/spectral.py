"""Graph Fourier transform and low-pass spectral filtering (Methods Section 4.3)."""

from __future__ import annotations

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh


def compute_graph_fourier_modes(
    adj: sparse.csr_matrix,
    max_modes: int = 1024,
    discard_lowest: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leading low-frequency Laplacian eigenvectors and eigenvalues."""
    n = adj.shape[0]
    n_req = min(max_modes + discard_lowest, n)
    lap = laplacian(adj.astype(np.float64), normed=False)

    if n <= 4500 or n_req >= n - 2:
        evals, evecs = linalg.eigh(lap.toarray())
    else:
        k_eig = min(n_req, n - 2)
        v0 = np.random.default_rng(0).standard_normal(n)
        evals, evecs = eigsh(lap.tocsc(), k=k_eig, sigma=-0.01, which="LM", v0=v0)
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]

    evals = np.maximum(evals, 0.0)
    start = min(discard_lowest, max(0, len(evals) - 1))
    end = min(start + max_modes, len(evals))
    return evecs[:, start:end].astype(np.float32), evals[start:end].astype(np.float32)


def apply_lowpass_gft(
    x_mat: np.ndarray,
    adj_gene: sparse.csr_matrix,
    adj_full: sparse.csr_matrix,
    max_modes: int = 1024,
    c_gene: float = 0.05,
    c_spot: float = 0.05,
    discard_gene_modes: int = 0,
) -> dict[str, np.ndarray]:
    """Compute module-level spot spectral features Y_spot and gene spectral features Y_gene."""
    x = np.asarray(x_mat, dtype=np.float32)
    discard = discard_gene_modes if x.shape[1] > 100 else 0

    v_gene, lam_gene = compute_graph_fourier_modes(
        adj_gene, max_modes=max_modes, discard_lowest=discard
    )
    h_gene = 1.0 / (1.0 + c_gene * lam_gene)
    y_spot = (x @ v_gene) * h_gene[None, :]

    v_spot, lam_spot = compute_graph_fourier_modes(
        adj_full, max_modes=max_modes, discard_lowest=0
    )
    h_spot = 1.0 / (1.0 + c_spot * lam_spot)
    y_gene = (x.T @ v_spot) * h_spot[None, :]

    return {
        "Y_spot": y_spot.astype(np.float32),
        "Y_gene": y_gene.astype(np.float32),
        "V_gene": v_gene.astype(np.float32),
        "V_spot": v_spot.astype(np.float32),
        "H_gene": h_gene.astype(np.float32),
        "H_spot": h_spot.astype(np.float32),
    }
