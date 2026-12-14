"""Spatial domain clustering and two-stage statistical label refinement (Methods Section 4.7)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import hypergeom
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


def _rms_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64).copy()
    arr -= arr.mean(axis=0, keepdims=True)
    scale = float(np.sqrt(np.mean(np.sum(arr ** 2, axis=1)))) + 1e-12
    return arr / scale


def combine_representations(
    z_emb: np.ndarray,
    u_pca: np.ndarray,
    latent_weight: float = 0.92,
    seed: int = 0,
) -> np.ndarray:
    """Combine learned spatial embedding Z and unpropagated PCs U into clustering matrix E."""
    z_norm = _rms_normalize(z_emb)
    u_norm = _rms_normalize(u_pca)
    joint = np.concatenate(
        [np.sqrt(latent_weight) * z_norm, np.sqrt(1.0 - latent_weight) * u_norm],
        axis=1,
    )
    out_dim = min(z_emb.shape[1], joint.shape[0] - 1, joint.shape[1])
    pca = PCA(n_components=out_dim, svd_solver="randomized", random_state=seed)
    return pca.fit_transform(joint).astype(np.float32)


def _fit_predict_clusterer(
    e_mat: np.ndarray,
    n_clusters: int,
    method: str = "auto",
    seed: int = 0,
    fit_indices: np.ndarray | None = None,
) -> np.ndarray:
    n_obs = e_mat.shape[0]
    if method == "auto":
        method = "minibatch_kmeans" if n_obs > 100_000 else "gmm"

    x_fit = e_mat[fit_indices] if fit_indices is not None else e_mat
    if method == "minibatch_kmeans":
        z = e_mat / (np.linalg.norm(e_mat, axis=1, keepdims=True) + 1e-8)
        z_fit = z[fit_indices] if fit_indices is not None else z
        km = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=seed,
            batch_size=min(16384, len(z_fit)),
            n_init=12,
            max_iter=300,
        )
        km.fit(z_fit)
        return km.predict(z).astype(np.int32)

    if method == "mclust":
        try:
            import rpy2.robjects as ro
            import rpy2.robjects.numpy2ri as numpy2ri

            numpy2ri.activate()
            ro.r("library(mclust)")
            ro.r(f"set.seed({int(seed)})")
            r_fit = ro.r.matrix(x_fit, nrow=x_fit.shape[0], ncol=x_fit.shape[1])
            model = ro.r["Mclust"](r_fit, G=n_clusters, verbose=False)
            if fit_indices is None:
                labels = np.asarray(model.rx2("classification"), dtype=np.int32) - 1
            else:
                r_all = ro.r.matrix(e_mat, nrow=e_mat.shape[0], ncol=e_mat.shape[1])
                pred = ro.r["predict"](model, newdata=r_all)
                labels = np.asarray(pred.rx2("classification"), dtype=np.int32) - 1
            return labels
        except Exception:
            pass

    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type="tied",
        random_state=seed,
        n_init=5,
        reg_covar=1e-5,
    )
    gmm.fit(x_fit)
    return gmm.predict(e_mat).astype(np.int32)


def cluster_domains(
    e_mat: np.ndarray,
    n_clusters: int,
    method: str = "auto",
    seed: int = 0,
) -> np.ndarray:
    """Assign initial spatial domains c_i^(0) from joint clustering representation E."""
    return _fit_predict_clusterer(e_mat, n_clusters=n_clusters, method=method, seed=seed)


def refine_labels(
    e_mat: np.ndarray,
    coords: np.ndarray,
    initial_labels: np.ndarray,
    n_clusters: int,
    k_ref: int | None = None,
    m_min: int = 3,
    p_guard: float = 0.01,
    n_replicates: int = 5,
    subsample_fraction: float = 0.8,
    method: str = "auto",
    seed: int = 0,
) -> np.ndarray:
    """Two-stage microdomain-preserving spatial label refinement (Methods Section 4.7).

    Stage 1: Exact upper-tail hypergeometric homotypic microcluster protection.
    Stage 2: Repeated subsampling co-clustering consensus verification.
    """
    n_obs = len(initial_labels)
    labels0 = np.asarray(initial_labels, dtype=np.int32).copy()
    if k_ref is None:
        k_ref = min(42, n_obs - 1, int(np.ceil(np.sqrt(n_obs))))
    k_ref = max(1, min(k_ref, n_obs - 1))

    tree = cKDTree(np.asarray(coords, dtype=np.float64))
    nbr_idx = tree.query(coords, k=k_ref + 1)[1][:, 1:]

    # Step 0: Candidate neighbor proposals (>= 50% majority)
    unique_cls, counts_cls = np.unique(labels0, return_counts=True)
    cluster_sizes = dict(zip(unique_cls.tolist(), counts_cls.tolist()))

    proposals = np.full(n_obs, -1, dtype=np.int32)
    homotypic_counts = np.zeros(n_obs, dtype=np.int32)
    for i in range(n_obs):
        a = int(labels0[i])
        nbr_lbls = labels0[nbr_idx[i]]
        homotypic_counts[i] = int(np.sum(nbr_lbls == a))
        vals, cnts = np.unique(nbr_lbls, return_counts=True)
        top_pos = int(np.argmax(cnts))
        b = int(vals[top_pos])
        if b != a and cnts[top_pos] * 2 >= k_ref:
            proposals[i] = b

    # Stage 1: Exact hypergeometric homotypic microcluster guard
    locked = np.zeros(n_obs, dtype=bool)
    for i in np.flatnonzero(proposals >= 0):
        a = int(labels0[i])
        b = int(proposals[i])
        n_a = cluster_sizes[a]
        n_b = cluster_sizes[b]
        m_i = int(homotypic_counts[i])
        if n_a < n_b and m_i >= m_min:
            p_val = float(hypergeom.sf(m_i - 1, n_obs - 1, n_a - 1, k_ref))
            if p_val <= p_guard:
                locked[i] = True

    candidates = np.flatnonzero((proposals >= 0) & (~locked))
    refined = labels0.copy()
    if len(candidates) == 0:
        return refined

    # Stage 2: Repeated subsampling consensus verification
    rng = np.random.default_rng(seed)
    n_sub = max(n_clusters + 1, int(round(subsample_fraction * n_obs)))
    replicate_partitions = []
    for r in range(n_replicates):
        sub_idx = rng.choice(n_obs, size=n_sub, replace=False)
        pi_r = _fit_predict_clusterer(
            e_mat,
            n_clusters=n_clusters,
            method=method,
            seed=seed + 100 + r,
            fit_indices=sub_idx,
        )
        replicate_partitions.append(pi_r)

    class_members = {int(c): np.flatnonzero(labels0 == c) for c in unique_cls}
    for i in candidates:
        a = int(labels0[i])
        b = int(proposals[i])
        n_a = cluster_sizes[a]
        if n_a <= 1:
            continue
        members_a = class_members[a]
        members_b = class_members[b]
        votes = 0
        for pi_r in replicate_partitions:
            lbl_i = pi_r[i]
            phi_b = float(np.mean(pi_r[members_b] == lbl_i))
            same_a = int(np.sum(pi_r[members_a] == lbl_i)) - 1
            phi_a = float(same_a) / float(n_a - 1)
            if phi_b > phi_a:
                votes += 1
        if votes * 2 > n_replicates:
            refined[i] = b

    return refined
