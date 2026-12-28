import argparse
import pandas as pd
import numpy as np
import sklearn
import torch
import random
import os
import warnings
import torch_geometric
import scipy.sparse as sp
from torch_geometric.data import Data
from numpy.linalg import norm
from .svg_select import *
from scipy import linalg as sp_linalg
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
import scipy.sparse as ss
try:
    import ot
except ImportError:
    ot = None


def parameter_setting_spot():
    parser = argparse.ArgumentParser(description='Spatial transcriptomics analysis')
    parser.add_argument('--name', type=str, default='151673',
                        help='Name for the input of datasets')
    parser.add_argument('--n_svg', type=int, default=3000,
                        help='Number of spatially variable genes selected')
    parser.add_argument('--signal', '-s', type=int, default=1500,
                        help='Signal quantity of spots and genes')
    parser.add_argument('--csvg', type=float, default=1e-4,
                        help='Smoothing coefficient of GFT for noise reduction')
    parser.add_argument('--c', type=float, default=0.05,
                        help='Smoothing coefficient of GFT for training')
    parser.add_argument('--middle', type=int, default=3,
                        help='The number of filtered signal values based on the eigenvalues')
    parser.add_argument('--alpha', type=float, default=25,
                        help='Proportion of loss function in spatial domain and spectral domain')
    parser.add_argument('--epoch', type=int, default=600,
                        help='Maximum number of training sessions')

    return parser


def array2torch(x, device='cuda:0'):
    """Convert elements in x into tensors"""
    Tensor = []
    for i in x:
        Tensor.append(torch.Tensor(i).to(device))
    return Tensor


def torch2array(x):
    """Convert elements in x into arrays"""
    array = []
    for i in x:
        array.append(i.cpu().detach().numpy())
    return array


def csr(adata):
    """Convert the expression matrix to a CSR matrix"""
    if ss.issparse(adata.X):
        adata.X = adata.X.tocsr()
    else:
        adata.X = csr_matrix(np.asarray(adata.X))


def denoising(X, adj, att):
    r"""
    Using attention coefficient to reduce noise reconstructed matrix.

    .. math::
        \widetilde{X} = X+\frac{c}{\lambda_{max}}AX.

    Args:
        X: array
            Gene expression matrix with n spots and m genes.
        adj: array
            Adjacency matrix with n points.
        att: array
            Calculated attention coefficient.

    Returns:
        csr_X: csr_matrix
            Gene expression matrix after noise reduction.
        csr_adj: csr_matrix
            Attention matrix after noise reduction.
    """

    adj = adj + np.eye(adj.shape[0])
    row, col = np.nonzero(adj.values)
    csr_adj = csr_matrix((att, (row, col)), shape=(adj.shape[0], adj.shape[0]))

    lap_mtx = _get_lap_mtx(csr_adj)
    eigvals, _ = ss.linalg.eigsh(lap_mtx.astype('double'), k=1, which='LM')
    lambda_max = eigvals[0]
    Y = np.array(X + 0.2 / lambda_max * np.matmul(csr_adj.toarray(), X))

    row, col = np.nonzero(Y)
    values = Y[row, col]
    csr_X = csr_matrix((values, (row, col)), shape=(X.shape[0], X.shape[1]))
    return csr_X, csr_adj


def refine_label(adata, radius=50, key='label'):
    """Used for smoothing clustering results"""
    n_neigh = radius
    new_type = []
    old_type = adata.obs[key].values

    # calculate distance
    position = adata.obsm['spatial']
    if ot is not None:
        distance = ot.dist(position, position, metric='euclidean')
    else:
        from scipy.spatial.distance import cdist

        distance = cdist(position, position, metric='euclidean')

    n_cell = distance.shape[0]

    for i in range(n_cell):
        vec = distance[i, :]
        index = vec.argsort()
        neigh_type = []
        for j in range(1, n_neigh + 1):
            neigh_type.append(old_type[index[j]])
        max_type = max(neigh_type, key=neigh_type.count)
        new_type.append(max_type)

    new_type = [str(i) for i in list(new_type)]
    # adata.obs['label_refined'] = np.array(new_type)
    return new_type


def check_dense_eigh_memory(
    n_nodes: int,
    allow_large_dense: bool = False,
    context: str = "Dense spectral eigendecomposition",
) -> None:
    """Emit a memory warning above 25,000 nodes and block accidental >50,000-node dense eigh OOMs."""
    n = int(n_nodes)
    est_gb = (n * n * 8) / float(1024 ** 3)
    if n > 50_000 and not allow_large_dense:
        raise MemoryError(
            f"{context} on N={n:,} nodes requires ~{est_gb:.1f} GB for the dense float64 "
            f"Laplacian alone (~{2.5 * est_gb:.1f} GB peak in eigh), exceeding the 50,000-node "
            "safety guard. Use k-NN mode (rad_cutoff=None), engine='sparse', or pass "
            "allow_large_dense_eigh=True to override."
        )
    if n > 25_000:
        warnings.warn(
            f"{context} on N={n:,} nodes allocates ~{est_gb:.1f} GB for the dense float64 "
            f"Laplacian (~{2.5 * est_gb:.1f} GB peak in eigh). Consider k-NN mode "
            "(rad_cutoff=None) or engine='sparse' for large atlases.",
            RuntimeWarning,
            stacklevel=2,
        )


def f2s_gene(adata, gene_signal=1024, c1=0.05, fast_mode=True, v0_seed=None, allow_large_dense=False):
    """Using spot networks to obtain gene signals, eigenvectors, and eigenvalues through GFT"""
    spot_net = adata.uns['spotnet_adj']
    if v0_seed is not None and not fast_mode and int(gene_signal) < adata.n_obs - 1:
        op = _get_lap_mtx(spot_net).astype('double').tocsc()
        ev, eb = ss.linalg.eigsh(
            op,
            k=int(gene_signal),
            sigma=-0.01,
            which='LM',
            v0=np.random.default_rng(int(v0_seed)).standard_normal(adata.n_obs),
        )
        gf = ((adata.X.T @ eb) / (1.0 + c1 * ev)).astype(np.float32)
        ge = eb.T.astype(np.float32)
        adata.uns['gene_freq'] = gf.T
        return gf, ge, ev
    x_dense = adata.X.toarray() if ss.issparse(adata.X) else np.asarray(adata.X).copy()
    gene_freq_mtx, gene_eigvecs_T, gene_eigvals = GraphFourierTransform(
        spot_net,
        x_dense,
        n_GFT=gene_signal,
        fast_mode=fast_mode,
        allow_large_dense=allow_large_dense,
    )
    gene_freq_mtx = np.matmul(np.diag(1 / (1 + c1 * gene_eigvals)), gene_freq_mtx)
    adata.uns['gene_freq'] = gene_freq_mtx
    return gene_freq_mtx.T, gene_eigvecs_T, gene_eigvals


def within_section_laplacian_basis(lap_mtx, sections, n_modes=1024, allow_large_dense=False):
    """Compute exact block-diagonal per-section combinatorial Laplacian Fourier modes."""
    lap_csr = ss.csr_matrix(lap_mtx)
    sec_arr = np.asarray(sections).astype(str)
    blocks = []
    for key in np.unique(sec_arr):
        rows = np.flatnonzero(sec_arr == key)
        if len(rows) == 0:
            continue
        check_dense_eigh_memory(
            len(rows),
            allow_large_dense=allow_large_dense,
            context=f"Within-section dense eigendecomposition (section={key!r})",
        )
        block = lap_csr[rows][:, rows].astype(np.float64).toarray()
        n_local = min(len(rows), int(n_modes))
        vals, vecs = sp_linalg.eigh(block, subset_by_index=(0, n_local - 1))
        vals = np.maximum(vals, 0.0)
        blocks.append((rows, vals, vecs))
    if not blocks:
        return np.empty(0, dtype=np.float64), np.zeros((lap_csr.shape[0], 0), dtype=np.float64)
    merged = np.concatenate([vals for _, vals, _ in blocks])
    k_keep = min(int(n_modes), len(merged))
    retained = np.argsort(merged, kind='stable')[:k_keep]
    basis = np.zeros((lap_csr.shape[0], k_keep), dtype=np.float64)
    offset = 0
    for rows, vals, vecs in blocks:
        selected = (retained >= offset) & (retained < offset + len(vals))
        if np.any(selected):
            basis[np.ix_(rows, np.flatnonzero(selected))] = vecs[:, retained[selected] - offset]
        offset += len(vals)
    return merged[retained], basis


def f2s_gene_within_sections(adata, section_key, gene_signal=1024, c1=0.05, allow_large_dense=False):
    """Compute block-diagonal per-slice 2D spatial GFT without cross-slice spectral pooling."""
    spot_net = adata.uns['spotnet_adj']
    lap_mtx = _get_lap_mtx(spot_net)
    sections = adata.obs[section_key].astype(str).to_numpy()
    gene_eigvals, basis = within_section_laplacian_basis(
        lap_mtx,
        sections,
        n_modes=gene_signal,
        allow_large_dense=allow_large_dense,
    )
    gene_eigvecs_T = basis.T
    x_dense = adata.X.toarray() if ss.issparse(adata.X) else np.asarray(adata.X).copy()
    gene_freq_mtx = np.matmul(gene_eigvecs_T, x_dense)
    gene_freq_mtx = np.matmul(np.diag(1.0 / (1.0 + c1 * gene_eigvals)), gene_freq_mtx)
    adata.uns['gene_freq'] = gene_freq_mtx
    return gene_freq_mtx.T, gene_eigvecs_T, gene_eigvals


def f2s_spot(adata, spot_signal=1024, c2=0.05, middle=10, fast_mode=True, raw_eigh=False):
    """Using gene networks to obtain spot signals, eigenvectors, and eigenvalues through GFT"""
    gene_net = adata.uns['genenet']
    if raw_eigh:
        gene_lap = _get_lap_mtx(gene_net).astype('double').toarray()
        k_eigh = min(int(spot_signal), gene_lap.shape[0])
        g_evals, g_basis = sp_linalg.eigh(gene_lap, subset_by_index=(0, k_eigh - 1))
        g_evals, g_basis = g_evals[middle:], g_basis[:, middle:]
        sf = ((adata.X @ g_basis) / (1.0 + c2 * g_evals)).astype(np.float32)
        se = g_basis.T.astype(np.float32)
        adata.uns['signal'] = pd.DataFrame(sf, index=adata.obs.index)
        return sf, se, g_evals
    x_dense = adata.X.toarray() if ss.issparse(adata.X) else np.asarray(adata.X)
    spot_freq_mtx, spot_eigvecs_T, spot_eigvals = GraphFourierTransform(gene_net, x_dense.T,
                                                                        n_GFT=spot_signal, middle_pass=True,
                                                                        middle=middle, fast_mode=fast_mode)
    spot_freq_mtx = np.matmul(np.diag(1 / (1 + c2 * spot_eigvals)), spot_freq_mtx)
    adata.uns['signal'] = pd.DataFrame(spot_freq_mtx.T, index=adata.obs.index)
    return spot_freq_mtx.T, spot_eigvecs_T, spot_eigvals


def GraphFourierTransform(net, X, n_GFT=256, middle_pass=False, middle=5, fast_mode=True, allow_large_dense=False):
    """Using networks to obtain signals, eigenvectors, and eigenvalues through GFT"""
    # remove useless genes
    lap_mtx = _get_lap_mtx(net)
    # Obtain Fourier modes and corresponding eigenvalues
    n_nodes = lap_mtx.shape[0]
    if fast_mode or n_GFT >= n_nodes - 1:
        check_dense_eigh_memory(
            n_nodes,
            allow_large_dense=allow_large_dense,
            context="GraphFourierTransform dense eigendecomposition",
        )
        eigvals_all, eigvecs_all = sp_linalg.eigh(lap_mtx.astype('double').toarray())
        eigvals_all = np.maximum(eigvals_all, 0.0)
        if middle_pass:
            net_sp = ss.csr_matrix(net)
            n_comp, comp_lbl = connected_components(net_sp, directed=False)
            if 0 < n_comp <= n_nodes and eigvals_all[n_comp - 1] < 1e-8:
                zero_basis = np.zeros((n_nodes, n_comp), dtype=np.float64)
                seen: list[int] = []
                for c in comp_lbl:
                    c_int = int(c)
                    if c_int not in seen:
                        seen.append(c_int)
                for col_i, c_int in enumerate(seen):
                    mask = comp_lbl == c_int
                    zero_basis[mask, col_i] = 1.0 / np.sqrt(np.sum(mask))
                eigvals_all[:n_comp] = 0.0
                eigvecs_all[:, :n_comp] = zero_basis
            for j in range(n_comp, n_nodes):
                piv = int(np.argmax(np.abs(eigvecs_all[:, j])))
                if eigvecs_all[piv, j] < 0:
                    eigvecs_all[:, j] = -eigvecs_all[:, j]
        eigvals = eigvals_all[:n_GFT]
        eigvecs = eigvecs_all[:, :n_GFT]
    else:
        rng_v0 = np.random.default_rng(np.random.SeedSequence([0, 37, 2]))
        eigvals, eigvecs = ss.linalg.eigsh(lap_mtx.astype('double').tocsc(),
                                           k=n_GFT,
                                           sigma=-0.01,
                                           which='LM',
                                           v0=rng_v0.standard_normal(net.shape[0]))
        ord_g = np.argsort(eigvals)
        eigvals = np.maximum(eigvals[ord_g], 0.0)
        eigvecs = eigvecs[:, ord_g]
    if middle_pass:
        eigvals = eigvals[middle:]
        eigvecs = eigvecs[:, middle:]
    eigvecs_T = eigvecs.transpose()

    if ss.issparse(X):
        exp_mtx = X.toarray()
    else:
        exp_mtx = np.asarray(X)
    if middle_pass:
        # exp_mtx = sklearn.preprocessing.scale(np.array(exp_mtx), axis=1)
        freq_mtx = np.matmul(eigvecs_T, exp_mtx)
        # freq_mtx = sklearn.preprocessing.normalize(np.array(freq_mtx), norm='l2', axis=0)
    else:
        freq_mtx = np.matmul(eigvecs_T, exp_mtx)

    return freq_mtx, eigvecs_T, eigvals


def _create_degree_mtx(diag):
    diag = np.array(diag)
    diag = diag.flatten()
    row_index = list(range(diag.size))
    col_index = row_index
    sparse_mtx = ss.coo_matrix((diag, (row_index, col_index)), shape=(diag.size, diag.size))
    return sparse_mtx


def _get_lap_mtx(gene_net):
    diag = gene_net.sum(axis=1)
    deg_mtx = _create_degree_mtx(diag)
    adj_mtx = ss.coo_matrix(gene_net)
    lap_mtx = deg_mtx - adj_mtx
    return lap_mtx


def Batch_Data(adata, num_batch_x, num_batch_y, spatial_key=['X', 'Y']):
    """
    Subgraph training by partitioning points.

    Args:
        adata: anndata
            AnnData object of scanpy package.
        num_batch_x: int, optional
            Number of divisions along the horizontal axis. The default is 2.
        num_batch_y: int, optional
            Number of divisions along the vertical axis. The default is 2.
        spatial_key: list, optional
            Column names for spatial locations. The default is ['X', 'Y'].

    Returns:
        Batch_list:
            List of divided annData object of scanpy package.
    """
    Sp_df = adata.obs.loc[:, spatial_key].copy()
    Sp_df = np.array(Sp_df)
    batch_x_coor = [np.percentile(Sp_df[:, 0], (1 / num_batch_x) * x * 100) for x in range(num_batch_x + 1)]
    batch_y_coor = [np.percentile(Sp_df[:, 1], (1 / num_batch_y) * x * 100) for x in range(num_batch_y + 1)]

    Batch_list = []
    for it_x in range(num_batch_x):
        for it_y in range(num_batch_y):
            min_x = batch_x_coor[it_x]
            max_x = batch_x_coor[it_x + 1]
            min_y = batch_y_coor[it_y]
            max_y = batch_y_coor[it_y + 1]
            temp_adata = adata.copy()
            temp_adata = temp_adata[temp_adata.obs[spatial_key[0]].map(lambda x: min_x <= x <= max_x)]
            temp_adata = temp_adata[temp_adata.obs[spatial_key[1]].map(lambda y: min_y <= y <= max_y)]
            Batch_list.append(temp_adata)
    return Batch_list


def obtain_spotnet(adata, rad_cutoff=150, k_cutoff=6, knn_method='KNN', prune=True):
    """
    Constructing a graph of spots using KNN or Radius methods.

    Args:
        adata: anndata
            AnnData object of scanpy package.
        rad_cutoff: int, optional
            Truncation radius of spots. The default is 150.
        k_cutoff: int, optional
            Number of adjacent spots of a spot. The default is 6.
        knn_method: str, optional
            The method of constructing a graph of points, including 'KNN' and 'Radius'. The default is 'KNN'.
        prune: bool, optional
            Determine whether to prune or not. The default is True.

    Returns:
        None
    """
    coor = pd.DataFrame(adata.obsm['spatial'])
    coor.index = adata.obs.index
    coor.columns = ['imagerow', 'imagecol', 'imagez'][:coor.shape[1]]

    if len(coor) <= 1 and knn_method != 'Radius':
        spot_net = csr_matrix((adata.n_obs, adata.n_obs), dtype=np.float64).tocoo()
        adata.uns['spotnet_adj'] = spot_net
        adata.uns['spotnet'] = graph_table(spot_net, adata.obs_names)
        return

    k_eff = min(int(k_cutoff), max(1, len(coor) - 1))
    nbrs = sklearn.neighbors.NearestNeighbors(radius=rad_cutoff, n_jobs=-1) if knn_method == 'Radius' else sklearn.neighbors.NearestNeighbors(
        n_neighbors=k_eff + 1, n_jobs=-1)
    nbrs.fit(coor)
    if knn_method == 'Radius':
        distances, indices = nbrs.radius_neighbors(coor, return_distance=True)
        cell_indices = np.repeat(np.arange(len(coor)), np.fromiter((len(idx) for idx in indices), dtype=int))
        neighbor_indices = np.concatenate(indices)
        neighbor_distances = np.concatenate(distances)
        KNN_df = pd.DataFrame({'Cell1': cell_indices, 'Cell2': neighbor_indices, 'Distance': neighbor_distances})
        Spatial_Net = KNN_df[KNN_df['Cell1'] != KNN_df['Cell2']].copy()
    elif knn_method == 'KNN':
        distances, indices = nbrs.kneighbors(coor)
        self_mask = indices == np.arange(len(coor))[:, None]
        if prune:
            non_zero_mask = distances > 0
            has_pos = np.any(non_zero_mask, axis=1, keepdims=True)
            safe_distances = np.where(non_zero_mask, distances, np.nan)
            safe_distances = np.where(has_pos, safe_distances, 0.0)
            means = np.nanmean(safe_distances, axis=1, keepdims=True)
            stds = np.nanstd(safe_distances, axis=1, keepdims=True)
            boundaries = means + stds
            keep_mask = (~self_mask) & (distances <= boundaries)
        else:
            keep_mask = ~self_mask
        cell_indices = np.repeat(np.arange(len(coor)), k_eff + 1)[keep_mask.ravel()]
        neighbor_indices = indices.ravel()[keep_mask.ravel()]
        neighbor_distances = distances.ravel()[keep_mask.ravel()]
        Spatial_Net = pd.DataFrame({'Cell1': cell_indices, 'Cell2': neighbor_indices, 'Distance': neighbor_distances})
    else:
        raise ValueError(f"Unsupported knn_method {knn_method!r}. Choose 'KNN' or 'Radius'.")

    spot_net = csr_matrix(
        (np.ones(len(Spatial_Net), dtype=np.float64), Spatial_Net[['Cell1', 'Cell2']].values.T),
        shape=(adata.n_obs, adata.n_obs),
    )
    spot_net.setdiag(0)
    spot_net.eliminate_zeros()
    spot_net = spot_net.maximum(spot_net.T).tocoo()
    adata.uns['spotnet_adj'] = spot_net
    adata.uns['spotnet'] = graph_table(spot_net, adata.obs_names)


def sparse_spatial_graph(coordinates, k=6, prune=True):
    """Binary symmetric union of mu+sigma outlier-pruned directed spatial kNN without dense N-by-N allocation."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    n_obs = coordinates.shape[0]
    if n_obs <= 1:
        return csr_matrix((n_obs, n_obs), dtype=np.float64)
    k_eff = min(int(k), max(1, n_obs - 1))
    nbrs = sklearn.neighbors.NearestNeighbors(n_neighbors=k_eff + 1, metric='euclidean', n_jobs=-1).fit(coordinates)
    distances, indices = nbrs.kneighbors(coordinates)
    self_mask = indices == np.arange(n_obs)[:, None]
    if prune:
        non_zero_mask = distances > 0
        has_pos = np.any(non_zero_mask, axis=1, keepdims=True)
        safe_distances = np.where(non_zero_mask, distances, np.nan)
        safe_distances = np.where(has_pos, safe_distances, 0.0)
        means = np.nanmean(safe_distances, axis=1, keepdims=True)
        stds = np.nanstd(safe_distances, axis=1, keepdims=True)
        keep = (~self_mask) & (distances <= (means + stds))
    else:
        keep = ~self_mask

    rows = np.repeat(np.arange(n_obs, dtype=np.int64), k_eff + 1)[keep.ravel()]
    cols = indices.ravel()[keep.ravel()]
    directed = csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_obs, n_obs),
    )
    graph = directed.maximum(directed.T).astype(np.float64).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def graph_table(graph, ids):
    coo = ss.coo_matrix(graph)
    ids = np.asarray(ids)
    return pd.DataFrame({'Cell1': ids[coo.row], 'Cell2': ids[coo.col], 'Distance': np.ones(len(coo.row))})


def obtain_spotnet_sparse(adata, k_cutoff=6, prune=True):
    """Memory-safe sparse symmetric spatial kNN graph with mu+sigma outlier pruning for large slices (N > 5,000)."""
    graph = sparse_spatial_graph(adata.obsm['spatial'], k=k_cutoff, prune=prune)
    adata.uns['spotnet_adj'] = graph
    adata.uns['spotnet'] = graph_table(graph, adata.obs_names)


def exact_id_tiebroken_knn_edges(coordinates, obs_names, k=6, sections=None):
    """Deterministic equal-degree directed spatial k-NN edges with observation-ID tie-breaking."""
    coords_arr = np.asarray(coordinates, dtype=np.float64)
    ids = np.asarray(obs_names).astype(str)
    n_obs = len(coords_arr)
    if n_obs <= 1:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    if sections is not None:
        sec_arr = np.asarray(sections).astype(str)
        groups = [np.flatnonzero(sec_arr == s) for s in np.unique(sec_arr)]
        use_coords = coords_arr[:, : min(2, coords_arr.shape[1])]
    else:
        groups = [np.arange(n_obs, dtype=np.int64)]
        use_coords = coords_arr

    src_list = []
    dst_list = []
    for rows in groups:
        if len(rows) <= 1:
            continue
        rows_sorted = rows[np.argsort(ids[rows], kind='stable')]
        d_eff = min(int(k), len(rows_sorted) - 1)
        sub_xy = use_coords[rows_sorted]
        tree = KDTree(sub_xy)
        distances, _ = tree.query(sub_xy, k=d_eff + 1)
        radii = distances[:, -1] * (1.0 + 1e-12) + 1e-12
        local_dst = np.empty((len(rows_sorted), d_eff), dtype=np.int64)
        for i, candidates in enumerate(tree.query_ball_point(sub_xy, radii, return_sorted=True)):
            cand = np.asarray(candidates, dtype=np.int64)
            cand = cand[cand != i]
            dist2 = ((sub_xy[cand] - sub_xy[i]) ** 2).sum(axis=1)
            order = np.lexsort((cand, dist2))
            local_dst[i] = rows_sorted[cand[order[:d_eff]]]
        src_list.append(np.repeat(rows_sorted, d_eff))
        dst_list.append(local_dst.ravel())

    if not src_list:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(src_list), np.concatenate(dst_list)


def obtain_spotnet_exact_knn(adata, k_cutoff=6, section_key=None, prune=False):
    """Construct spatial k-NN graph globally or strictly within sections (2D in-plane when section_key is set)."""
    n_obs = adata.n_obs
    ids = np.asarray(adata.obs_names).astype(str)
    coords = np.asarray(adata.obsm['spatial'], dtype=np.float64)
    sections = adata.obs[section_key].astype(str).to_numpy() if section_key is not None else None

    if prune:
        if sections is None:
            if n_obs > 5000:
                obtain_spotnet_sparse(adata, k_cutoff=k_cutoff, prune=True)
            else:
                obtain_spotnet(adata, knn_method='KNN', k_cutoff=k_cutoff, prune=True)
            return
        xy_2d = coords[:, : min(2, coords.shape[1])]
        rows_all = []
        cols_all = []
        for s in np.unique(sections):
            idx_s = np.flatnonzero(sections == s)
            if len(idx_s) <= 1:
                continue
            g_s = sparse_spatial_graph(xy_2d[idx_s], k=k_cutoff, prune=True).tocoo()
            rows_all.append(idx_s[g_s.row])
            cols_all.append(idx_s[g_s.col])
        if rows_all:
            r_cat = np.concatenate(rows_all)
            c_cat = np.concatenate(cols_all)
            graph = csr_matrix((np.ones(len(r_cat), dtype=np.float64), (r_cat, c_cat)), shape=(n_obs, n_obs))
            graph = graph.maximum(graph.T).tocsr()
            graph.setdiag(0)
            graph.eliminate_zeros()
            graph.sort_indices()
        else:
            graph = csr_matrix((n_obs, n_obs), dtype=np.float64)
        adata.uns['spotnet_adj'] = graph
        adata.uns['spotnet'] = graph_table(graph, ids)
        return

    src, dst = exact_id_tiebroken_knn_edges(coords, ids, k=k_cutoff, sections=sections)
    directed = csr_matrix(
        (np.ones(len(src), dtype=np.float64), (src, dst)),
        shape=(n_obs, n_obs),
    )
    spot_net = directed.maximum(directed.T).astype(np.float64).tocsr()
    spot_net.setdiag(0)
    spot_net.eliminate_zeros()
    spot_net.sort_indices()
    adata.uns['spotnet_adj'] = spot_net
    adata.uns['spotnet'] = pd.DataFrame(
        {'Cell1': ids[src], 'Cell2': ids[dst], 'Distance': np.ones(len(src), dtype=np.float64)}
    )


def obtain_spotnet_within_sections_radius(adata, rad_cutoff=150, section_key='slice_ID'):
    """Construct strictly within-section 2D Euclidean radius spatial graphs (zero cross-slice edges)."""
    n_obs = adata.n_obs
    ids = np.asarray(adata.obs_names).astype(str)
    coords = np.asarray(adata.obsm['spatial'], dtype=np.float64)
    xy_2d = coords[:, : min(2, coords.shape[1])]
    sections = adata.obs[section_key].astype(str).to_numpy()

    rows_all = []
    cols_all = []
    for sec in np.unique(sections):
        idx_s = np.flatnonzero(sections == sec)
        if len(idx_s) <= 1:
            continue
        nbrs = sklearn.neighbors.NearestNeighbors(radius=rad_cutoff, n_jobs=-1).fit(xy_2d[idx_s])
        distances, indices = nbrs.radius_neighbors(xy_2d[idx_s], return_distance=True)
        for local_i, (d_row, n_row) in enumerate(zip(distances, indices)):
            keep = d_row > 0
            if np.any(keep):
                rows_all.append(np.full(int(keep.sum()), idx_s[local_i], dtype=np.int64))
                cols_all.append(idx_s[n_row[keep]])

    if rows_all:
        r_cat = np.concatenate(rows_all)
        c_cat = np.concatenate(cols_all)
        graph = csr_matrix((np.ones(len(r_cat), dtype=np.float64), (r_cat, c_cat)), shape=(n_obs, n_obs))
        graph = graph.maximum(graph.T).tocsr()
        graph.setdiag(0)
        graph.eliminate_zeros()
        graph.sort_indices()
    else:
        graph = csr_matrix((n_obs, n_obs), dtype=np.float64)

    adata.uns['spotnet_adj'] = graph
    adata.uns['spotnet'] = graph_table(graph, ids)


def obtain_pre_spotnet(
    adata,
    adata_raw,
    pre_feature=False,
    k_cutoff=6,
    res_pre=0.6,
    section_key=None,
    canonical_order=True,
):
    """
    Obtain a graph of spots through pre-clustering.

    Args:
        adata: anndata
            AnnData object of scanpy package.
        adata_raw: anndata.
            Raw annData object of scanpy package.
        pre_feature: bool, optional
            Determine whether to use features to obtain a graph of spots. The default is False.
        k_cutoff: int, optional
            Number of adjacent points in constructing a graph using features. The default is 6.
        res_pre: float, optional
            Resolution value for clustering. The default is 1.0.
        section_key: str, optional
            When provided, run expression pre-clustering independently within each section.
        canonical_order: bool, optional
            Whether to sort observations by spatial coordinates before PCA/neighbors.

    Returns:
        None
    """
    raw = adata_raw.copy()
    pre_cluster = 'expression_louvain_label'

    def _cluster_one_block(block_adata):
        if block_adata.n_obs <= 2 or block_adata.n_vars <= 1:
            return np.zeros(block_adata.n_obs, dtype=int).astype(str)
        n_pcs_b = min(50, max(1, block_adata.n_obs - 1), max(1, block_adata.n_vars - 1))
        if min(block_adata.shape) <= 2500 and not ss.issparse(block_adata.X):
            svd_b = 'full'
        elif min(block_adata.shape) <= 3:
            if ss.issparse(block_adata.X):
                block_adata.X = block_adata.X.toarray()
            svd_b = 'full'
        else:
            svd_b = 'arpack'
        sc.pp.pca(block_adata, n_comps=n_pcs_b, svd_solver=svd_b, random_state=0)
        sc.pp.neighbors(block_adata, n_neighbors=min(15, max(2, block_adata.n_obs - 1)), random_state=0)
        try:
            sc.tl.louvain(block_adata, resolution=res_pre, random_state=0, key_added=pre_cluster)
        except ImportError:
            try:
                sc.tl.leiden(block_adata, resolution=res_pre, random_state=0, flavor='igraph', n_iterations=2, key_added=pre_cluster)
            except TypeError:
                sc.tl.leiden(block_adata, resolution=res_pre, random_state=0, key_added=pre_cluster)
        return block_adata.obs[pre_cluster].astype(str).to_numpy()

    if section_key is not None and section_key in adata.obs:
        sec_vals = adata.obs[section_key].astype(str).to_numpy()
        grp_arr = np.empty(raw.n_obs, dtype=object)
        for s_val in np.unique(sec_vals):
            rows = np.flatnonzero(sec_vals == s_val)
            ad_s = sc.AnnData(X=raw.X[rows].copy())
            lbl_s = _cluster_one_block(ad_s)
            grp_arr[rows] = [f"{s_val}_{g}" for g in lbl_s]
        raw.obs[pre_cluster] = pd.Series(grp_arr, index=raw.obs_names, dtype=str)
    else:
        if canonical_order and 'spatial' in adata.obsm and adata.n_obs == raw.n_obs:
            coords_ord = np.asarray(adata.obsm['spatial'], dtype=np.float64)
            lex_keys = tuple(coords_ord[:, j] for j in range(coords_ord.shape[1] - 1, -1, -1))
            canon_order = np.lexsort(lex_keys)
            raw_ord = raw[canon_order].copy()
        else:
            raw_ord = raw

        n_pcs = min(50, max(1, raw_ord.n_obs - 1), max(1, raw_ord.n_vars - 1))
        svd_mode = 'full' if (not ss.issparse(raw_ord.X) and min(raw_ord.shape) <= 2500) else 'arpack'
        if canonical_order and min(raw_ord.shape) <= 2500:
            if ss.issparse(raw_ord.X):
                raw_ord.X = raw_ord.X.toarray()
            svd_mode = 'full'
        sc.pp.pca(raw_ord, n_comps=n_pcs, svd_solver=svd_mode, random_state=0)
        sc.pp.neighbors(raw_ord, random_state=0)
        try:
            sc.tl.louvain(raw_ord, resolution=res_pre, random_state=0, key_added=pre_cluster)
        except ImportError:
            try:
                sc.tl.leiden(raw_ord, resolution=res_pre, random_state=0, flavor='igraph', n_iterations=2, key_added=pre_cluster)
            except TypeError:
                sc.tl.leiden(raw_ord, resolution=res_pre, random_state=0, key_added=pre_cluster)
        raw.obs[pre_cluster] = raw_ord.obs[pre_cluster].reindex(raw.obs_names)

    prune_G_df = prune_spatial_Net(adata.uns['spotnet'].copy(), raw.obs[pre_cluster])
    adata.uns['spotnet_cluster'] = prune_G_df
    del adata.uns['spotnet_cluster']['Cell1_label']
    del adata.uns['spotnet_cluster']['Cell2_label']

    if pre_feature:
        feature = adata.uns['signal'].copy()
        coor = pd.DataFrame(adata.obsm['spatial'])
        coor.index = adata.obs.index
        coor.columns = ['imagerow', 'imagecol', 'imagez'][:coor.shape[1]]
        nbrs = sklearn.neighbors.NearestNeighbors(n_neighbors=k_cutoff + 1).fit(coor)
        distances, indices = nbrs.kneighbors(coor)
        KNN_list = []
        for it in range(indices.shape[0]):
            cos_sim = cosine(feature.iloc[indices[it, 1:]].values, feature.iloc[it].values)
            cos_sim = cos_sim * (cos_sim >= np.mean(cos_sim[1:]))
            KNN_list.append(pd.DataFrame(zip([it] * indices.shape[1], indices[it, :], cos_sim)))
        KNN_df = pd.concat(KNN_list)
        KNN_df.columns = ['Cell1', 'Cell2', 'Cosine_similarity']
        Spatial_Net = KNN_df.copy()
        Spatial_Net = Spatial_Net.loc[Spatial_Net['Cosine_similarity'] > 0,]
        id_cell_trans = dict(zip(range(coor.shape[0]), np.array(coor.index), ))
        Spatial_Net['Cell1'] = Spatial_Net['Cell1'].map(id_cell_trans)
        Spatial_Net['Cell2'] = Spatial_Net['Cell2'].map(id_cell_trans)
        adata.uns['spotnet_feature'] = Spatial_Net


def cosine(A, B):
    return np.dot(A, B) / (norm(A, axis=1) * norm(B))


def Transfer_pytorch_Data(adata, device, graph=None):
    if graph is None:
        graph = ['none', 'cluster']
    data = []
    for i in graph:
        G_df = adata.uns[i].copy()
        cells = np.array(adata.obs_names)
        cells_id_tran = dict(zip(cells, range(cells.shape[0])))
        G_df['Cell1'] = G_df['Cell1'].map(cells_id_tran)
        G_df['Cell2'] = G_df['Cell2'].map(cells_id_tran)

        G = sp.coo_matrix((np.ones(G_df.shape[0]), (G_df['Cell1'], G_df['Cell2'])), shape=(adata.n_obs, adata.n_obs))
        G = G + sp.eye(G.shape[0])

        edgeList = np.nonzero(G)
        data.append(Data(edge_index=torch.LongTensor(np.array([edgeList[0], edgeList[1]]))).to(device))
    if len(data) == 1:
        data.append(Data(edge_index=torch.LongTensor(np.array([edgeList[0], edgeList[1]]))).to(device))
    return data


def prune_spatial_Net(Graph_df, label):
    pro_labels_dict = dict(zip(label.index, label))
    Graph_df['Cell1_label'] = Graph_df['Cell1'].map(pro_labels_dict)
    Graph_df['Cell2_label'] = Graph_df['Cell2'].map(pro_labels_dict)
    Graph_df = Graph_df.loc[Graph_df['Cell1_label'] == Graph_df['Cell2_label'],]
    return Graph_df


def Cal_Spatial_Net_3D(adata, rad_cutoff_2D, rad_cutoff_Zaxis,
                       key_section='Section_id', section_order=None):
    """
    Constructing KNN Graph by Combining 2D and 3D graph.

    Args:
        adata: anndata
            AnnData object of scanpy package.
        rad_cutoff_2D: int, optional
            The radius used for constructing KNN graphs in 2D graph. The default is 50.
        rad_cutoff_Zaxis: int, optional
            The radius used for constructing KNN graphs in 3D graph. The default is 50.
        key_section: str, optional
            Column names for slices. The default is 'Section_id'.
        section_order: str, default
            The name of the slice. The default is None.

    Returns:
        None
    """
    adata.uns['Spatial_Net_2D'] = pd.DataFrame()
    adata.uns['Spatial_Net_Zaxis'] = pd.DataFrame()
    num_section = np.unique(adata.obs[key_section]).shape[0]
    for temp_section in np.unique(adata.obs[key_section]):
        temp_adata = adata[adata.obs[key_section] == temp_section,]
        obtain_spotnet(temp_adata, knn_method='Radius', rad_cutoff=rad_cutoff_2D)
        temp_adata.uns['spotnet']['SNN'] = temp_section
        adata.uns['Spatial_Net_2D'] = pd.concat([adata.uns['Spatial_Net_2D'], temp_adata.uns['spotnet']])
    for it in range(num_section - 1):
        section_1 = section_order[it]
        section_2 = section_order[it + 1]
        Z_Net_ID = section_1 + '-' + section_2
        temp_adata = adata[adata.obs[key_section].isin([section_1, section_2]),]
        obtain_spotnet(temp_adata, knn_method='Radius', rad_cutoff=rad_cutoff_Zaxis)
        spot_section_trans = dict(zip(temp_adata.obs.index, temp_adata.obs[key_section]))
        temp_adata.uns['spotnet']['Section_id_1'] = temp_adata.uns['spotnet']['Cell1'].map(
            spot_section_trans)
        temp_adata.uns['spotnet']['Section_id_2'] = temp_adata.uns['spotnet']['Cell2'].map(
            spot_section_trans)
        used_edge = temp_adata.uns['spotnet'].apply(
            lambda x: x['Section_id_1'] != x['Section_id_2'], axis=1)
        temp_adata.uns['spotnet'] = temp_adata.uns['spotnet'].loc[used_edge,]
        temp_adata.uns['spotnet'] = temp_adata.uns['spotnet'].loc[:, ['Cell1', 'Cell2', 'Distance']]
        temp_adata.uns['spotnet']['SNN'] = Z_Net_ID
        adata.uns['Spatial_Net_Zaxis'] = pd.concat(
            [adata.uns['Spatial_Net_Zaxis'], temp_adata.uns['spotnet']])
    adata.uns['spotnet'] = pd.concat([adata.uns['Spatial_Net_2D'], adata.uns['Spatial_Net_Zaxis']])

    spotnet = adata.uns['spotnet'].copy()
    cells = np.array(adata.obs_names)
    cells_id_tran = dict(zip(cells, range(cells.shape[0])))
    spotnet['Cell1'] = spotnet['Cell1'].map(cells_id_tran)
    spotnet['Cell2'] = spotnet['Cell2'].map(cells_id_tran)
    spot_net = csr_matrix(
        (spotnet['Distance'].values > 0, spotnet[['Cell1', 'Cell2']].values.T),
        shape=(adata.n_obs, adata.n_obs),
    )
    spot_net.setdiag(0)
    spot_net.eliminate_zeros()
    spot_net = spot_net.maximum(spot_net.T).tocoo()
    adata.uns['spotnet_adj'] = spot_net
    adata.uns['spotnet'] = graph_table(spot_net, adata.obs_names)


def svg(adata, svg_method='gft_top', n_top=3000, csvg=0.0001, smoothing=True):
    """
    Select spatially variable genes using six methods, including 'gft', 'gft_top',
    'seurat', 'seurat_v3', 'cell_ranger' and 'mix'.

    Args:
        adata: anndata
            AnnData object of scanpy package.
        svg_method: str, optional
            Methods for selecting spatially variable genes. Teh default is 'gft_top'.
        n_top: int, optional
            Number of spatially variable genes selected. The default is 3000.
        csvg: float, optional
            Smoothing coefficient of GFT for noise reduction. The default is 0.0001.
        smoothing: bool, optional
            Determine whether it is smooth for noise reduction. The default is True.

    Returns:
        adata: anndata
            AnnData object of scanpy package after choosing svgs and smoothing.
        adata_raw: anndata
            AnnData object of scanpy package before choosing svgs and smoothing.
    """
    assert svg_method in ['gft', 'gft_top', 'seurat', 'seurat_v3', 'cell_ranger', 'mix']
    adata_raw = adata.copy()
    if svg_method == 'seurat_v3':
        sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=n_top)
        adata = adata[:, adata.var['highly_variable']].copy()
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        adata_raw = adata.copy()
    elif svg_method == 'mix':
        sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=int(n_top / 2))
        seuv3_list = adata.var_names[adata.var['highly_variable']]
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        sp_info = 'spatial' if 'spatial' in adata.obsm else ['array_row', 'array_col']
        gene_df = rank_gene_smooth(adata,
                                   spatial_info=sp_info,
                                   ratio_low_freq=1,
                                   ratio_high_freq=1,
                                   ratio_neighbors=1,
                                   filter_peaks=True,
                                   S=6,
                                   cal_pval=False,
                                   _allow_unused_knee_none=True)
        svg_list = gene_df.index[:(n_top - len(seuv3_list))]
        merged_gene_list = np.union1d(seuv3_list, svg_list)
        adata = adata[:, merged_gene_list].copy()
        adata_raw = adata.copy()
        if smoothing:
            low_pass_enhancement(adata,
                                 ratio_low_freq=15,
                                 c=csvg,
                                 spatial_info=sp_info,
                                 ratio_neighbors=0.3,
                                 inplace=True)
    else:
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        if svg_method == 'seurat':
            sc.pp.highly_variable_genes(adata, flavor='seurat', n_top_genes=n_top)
            adata = adata[:, adata.var['highly_variable']].copy()
            adata_raw = adata.copy()
        elif svg_method == 'cell_ranger':
            sc.pp.highly_variable_genes(adata, flavor='cell_ranger', n_top_genes=n_top)
            adata = adata[:, adata.var['highly_variable']].copy()
            adata_raw = adata.copy()
        elif svg_method == 'gft' or svg_method == 'gft_top':
            gene_df = rank_gene_smooth(adata,
                                       spatial_info='spatial',
                                       ratio_low_freq=1,
                                       ratio_high_freq=1,
                                       ratio_neighbors=1,
                                       filter_peaks=True,
                                       S=6,
                                       cal_pval=(svg_method == 'gft'),
                                       _allow_unused_knee_none=(svg_method == 'gft_top'))
            if svg_method == 'gft':
                svg_list = gene_df[gene_df.cutoff_gft_score][gene_df.qvalue < 0.05].index.tolist()
            elif svg_method == 'gft_top':
                svg_list = gene_df.index[:n_top].tolist()
            adata = adata[:, svg_list].copy()
            adata_raw = adata.copy()
            if smoothing:
                low_pass_enhancement(adata,
                                     ratio_low_freq=15,
                                     c=csvg,
                                     spatial_info='spatial',
                                     ratio_neighbors=0.3,
                                     inplace=True)
    return adata, adata_raw


def prefilter_genes(adata, min_counts=None, max_counts=None, min_cells=3, max_cells=None):
    if min_cells is None and min_counts is None and max_cells is None and max_counts is None:
        raise ValueError('Provide one of min_counts, min_genes, max_counts or max_genes.')
    id_tmp = np.asarray([True] * adata.shape[1], dtype=bool)
    id_tmp = np.logical_and(id_tmp,
                            sc.pp.filter_genes(adata.X, min_cells=min_cells)[0]) if min_cells is not None else id_tmp
    id_tmp = np.logical_and(id_tmp,
                            sc.pp.filter_genes(adata.X, max_cells=max_cells)[0]) if max_cells is not None else id_tmp
    id_tmp = np.logical_and(id_tmp,
                            sc.pp.filter_genes(adata.X, min_counts=min_counts)[0]) if min_counts is not None else id_tmp
    id_tmp = np.logical_and(id_tmp,
                            sc.pp.filter_genes(adata.X, max_counts=max_counts)[0]) if max_counts is not None else id_tmp
    adata._inplace_subset_var(id_tmp)


def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='emb', random_seed=2023):
    """
    Clustering using the mclust algorithm.
    The parameters are the same as those in the R package mclust.
    """

    np.random.seed(random_seed)
    import rpy2.robjects as robjects
    robjects.r.library('mclust')

    import rpy2.robjects.numpy2ri
    rpy2.robjects.numpy2ri.activate()
    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    rmclust = robjects.r['Mclust']

    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
    mclust_res = np.array(res[-2])

    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')
    return adata


def seed_all(seed=2023):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ':4096:8'
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    torch_geometric.seed.seed_everything(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = False
        torch.use_deterministic_algorithms(True)
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
