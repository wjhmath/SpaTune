"""Data preprocessing for spatial transcriptomics and multiplexed spatial proteomics (Methods 4.1 & 4.9)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA


def preprocess_transcriptomics(
    adata: ad.AnnData,
    min_cells: int = 3,
    target_sum: float = 1e4,
    n_top_genes: int = 3000,
    n_pcs: int = 30,
    seed: int = 0,
) -> tuple[ad.AnnData, np.ndarray]:
    """Preprocess spatial transcriptomics counts (Methods Section 4.1).

    Filters genes detected in fewer than ``min_cells`` spatial units, normalizes
    by library size (``target_sum``), applies ``log1p``, retains up to
    ``n_top_genes`` informative genes on whole-transcriptome datasets (or all
    genes on targeted panels with <= ``n_top_genes`` markers), and extracts
    centered, variance-standardized principal components ``U``.
    """
    work = adata.copy()
    work.var_names_make_unique()
    sc.pp.filter_genes(work, min_cells=min_cells)
    if work.n_vars == 0:
        raise ValueError(
            f"No genes remain after filter_genes(min_cells={min_cells}) (n_vars == 0)."
        )

    if work.n_vars > n_top_genes:
        sc.pp.highly_variable_genes(
            work,
            flavor="seurat_v3",
            n_top_genes=n_top_genes,
            subset=True,
        )

    sc.pp.normalize_total(work, target_sum=target_sum)
    sc.pp.log1p(work)

    x_mat = work.X.toarray() if sparse.issparse(work.X) else np.asarray(work.X)
    x_mat = np.asarray(x_mat, dtype=np.float32)

    d_u = min(n_pcs, work.n_obs - 1, work.n_vars - 1)
    pca = PCA(n_components=d_u, svd_solver="randomized", random_state=seed)
    u_mat = pca.fit_transform(x_mat).astype(np.float32)
    u_mat -= u_mat.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(u_mat ** 2))) + 1e-8
    u_mat /= rms

    work.obsm["X_spatune_pca"] = u_mat
    return work, u_mat


def preprocess_proteomics(
    adata: ad.AnnData,
    n_pcs: int = 20,
    seed: int = 0,
) -> tuple[ad.AnnData, np.ndarray]:
    """Preprocess multiplexed spatial proteomics intensities such as CODEX (Methods Section 4.9).

    Retains all protein markers without UMI library-size normalization or HVG
    filtering and extracts centered, variance-standardized principal components.
    """
    work = adata.copy()
    work.var_names_make_unique()

    x_mat = work.X.toarray() if sparse.issparse(work.X) else np.asarray(work.X)
    x_mat = np.asarray(x_mat, dtype=np.float32)

    d_u = min(n_pcs, work.n_obs - 1, work.n_vars - 1)
    pca = PCA(n_components=d_u, svd_solver="randomized", random_state=seed)
    u_mat = pca.fit_transform(x_mat).astype(np.float32)
    u_mat -= u_mat.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(u_mat ** 2))) + 1e-8
    u_mat /= rms

    work.obsm["X_spatune_pca"] = u_mat
    return work, u_mat
