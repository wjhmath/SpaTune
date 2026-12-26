"""Spatial neighborhood graphs and gene co-expression network construction (Methods 4.2 & 4.8)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree


def build_spatial_graph(
    coords: np.ndarray,
    k: int | None = None,
    prune_outliers: bool = True,
) -> sparse.csr_matrix:
    """Construct undirected binary spatial k-NN graph A_full with mu + sigma outlier pruning."""
    coords = np.asarray(coords, dtype=np.float64)
    n_obs = coords.shape[0]
    if k is None:
        k = 10 if n_obs > 100_000 else 6
    k = min(k, n_obs - 1)

    tree = cKDTree(coords)
    dists, indices = tree.query(coords, k=k + 1)
    dists = dists[:, 1:]
    indices = indices[:, 1:]

    if prune_outliers:
        mu = dists.mean(axis=1, keepdims=True)
        sigma = dists.std(axis=1, keepdims=True)
        mask = dists <= (mu + sigma)
    else:
        mask = np.ones_like(dists, dtype=bool)

    rows = np.repeat(np.arange(n_obs, dtype=np.int64), k)[mask.ravel()]
    cols = indices.ravel()[mask.ravel()]
    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_obs, n_obs),
    )
    adj = adj.maximum(adj.T).tocsr()
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    return adj


def build_boundary_pruned_graph(
    adata: ad.AnnData,
    adj_full: sparse.csr_matrix,
    resolution: float = 0.6,
    seed: int = 0,
) -> sparse.csr_matrix:
    """Construct boundary-pruned spatial graph A_prun by removing cross-precluster edges."""
    work = ad.AnnData(X=adata.X.copy())
    n_pcs = min(50, work.n_obs - 1, work.n_vars - 1)
    svd_solver = "arpack" if sparse.issparse(work.X) else "randomized"
    sc.pp.pca(work, n_comps=n_pcs, svd_solver=svd_solver, random_state=seed)
    sc.pp.neighbors(work, random_state=seed)
    try:
        sc.tl.louvain(work, resolution=resolution, random_state=seed, key_added="pre")
    except ImportError:
        try:
            sc.tl.leiden(work, resolution=resolution, random_state=seed, flavor="igraph", n_iterations=2, key_added="pre")
        except TypeError:
            sc.tl.leiden(work, resolution=resolution, random_state=seed, key_added="pre")
    groups = work.obs["pre"].to_numpy()

    coo = adj_full.tocoo()
    keep = groups[coo.row] == groups[coo.col]
    adj_prun = sparse.csr_matrix(
        (coo.data[keep], (coo.row[keep], coo.col[keep])),
        shape=adj_full.shape,
    )
    adj_prun.eliminate_zeros()
    return adj_prun


def build_gene_coexpression_network(
    x_mat: np.ndarray | sparse.spmatrix,
    threshold: float = 0.5,
    min_degree: int = 6,
) -> sparse.csr_matrix:
    """Construct symmetric positive Pearson gene co-expression network A_gene."""
    x = x_mat.toarray().astype(np.float64, copy=False) if sparse.issparse(x_mat) else np.asarray(x_mat, dtype=np.float64)
    x_c = x - x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x_c, axis=0, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    x_n = x_c / norms
    corr = x_n.T @ x_n
    np.nan_to_num(corr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)

    mask = corr > threshold
    # Ensure every gene remains connected on sparse targeted panels
    n_genes = corr.shape[0]
    if n_genes > 1:
        deg = mask.sum(axis=1)
        isolated = np.flatnonzero(deg == 0)
        if len(isolated) > 0:
            k_fill = min(min_degree, n_genes - 1)
            for g in isolated:
                top_idx = np.argpartition(corr[g], -k_fill)[-k_fill:]
                pos_idx = top_idx[corr[g, top_idx] > 0]
                if len(pos_idx) > 0:
                    mask[g, pos_idx] = True
                    mask[pos_idx, g] = True

    weights = np.where(mask, np.maximum(corr, 0.0), 0.0).astype(np.float32)
    adj_gene = sparse.csr_matrix(weights)
    adj_gene = adj_gene.maximum(adj_gene.T).tocsr()
    adj_gene.eliminate_zeros()
    return adj_gene


def build_3d_spatial_graphs(
    adata: ad.AnnData,
    coords_3d: np.ndarray,
    z_scale: float = 1.0,
    k: int = 6,
    resolution: float = 0.6,
    seed: int = 0,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Construct 3D multi-section full and boundary-pruned spatial graphs (Methods Section 4.8)."""
    scaled = np.asarray(coords_3d, dtype=np.float64).copy()
    if scaled.shape[1] != 3:
        raise ValueError(f"Expected 3D coordinates (N, 3), got {scaled.shape}")
    scaled[:, 2] *= float(z_scale)
    adj_full = build_spatial_graph(scaled, k=k, prune_outliers=True)
    adj_prun = build_boundary_pruned_graph(adata, adj_full, resolution=resolution, seed=seed)
    return adj_full, adj_prun
