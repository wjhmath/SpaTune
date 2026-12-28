"""Cross-slice rotation-invariant rigid alignment and diffeomorphic non-rigid refinement (Methods 4.8)."""

from __future__ import annotations

import hashlib
import random
import warnings
from collections.abc import Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg, sparse
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from torch_geometric.utils import coalesce

from ._core.adapter import ACMInputGAT, spatial_channels
from ._core.backbone.spot_model import SPOT, SignedProteinSPOT
from .metrics import DEFAULT_EXCLUDED_LABELS, build_eval_mask, evaluate_alignment


def _sha256_str_list(items: Sequence[str]) -> str:
    payload = "\n".join(str(x) for x in items).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _prepare_cp1k_log1p(x_mat, is_counts: bool) -> np.ndarray:
    arr = x_mat.toarray().astype(np.float64) if sparse.issparse(x_mat) else np.asarray(x_mat, dtype=np.float64)
    if not is_counts:
        return arr
    sums = arr.sum(axis=1, keepdims=True)
    return np.log1p(arr * 1000.0 / np.maximum(sums, 1.0))


def _is_count_like(x_mat) -> bool:
    arr = x_mat.data if sparse.issparse(x_mat) else np.asarray(x_mat).ravel()
    if arr.size == 0:
        return True
    sample = arr[: min(len(arr), 50_000)]
    if np.any(sample < 0):
        return False
    return bool(np.nanmax(sample) > 25.0 or np.allclose(sample, np.round(sample), atol=1e-4))


def _rotation_matrix(degrees: float) -> np.ndarray:
    rad = np.deg2rad(degrees)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, s], [-s, c]], dtype=np.float64)


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = source.mean(axis=0)
    q = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - p).T @ (target - q))
    det = float(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0 if det >= 0.0 else -1.0]) @ vt
    return rot, q - p @ rot


def _trimmed_inliers(distances: np.ndarray, fraction: float = 0.85) -> np.ndarray:
    stop = max(1, int(fraction * len(distances)))
    return np.argpartition(distances, stop - 1)[:stop]


def _to_dense(mat, dtype=np.float64) -> np.ndarray:
    return mat.toarray().astype(dtype, copy=False) if sparse.issparse(mat) else np.asarray(mat, dtype=dtype)


def _trimmed_icp(
    moving: np.ndarray,
    fixed: np.ndarray,
    fixed_tree: cKDTree,
    init_angle: float,
    max_iter: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    state = moving @ _rotation_matrix(init_angle)
    for _ in range(max_iter):
        dist, nn = fixed_tree.query(state)
        keep = _trimmed_inliers(dist)
        rot, shift = _kabsch(state[keep], fixed[nn[keep]])
        state = state @ rot + shift
        if rot[0, 0] > 0.9999 and abs(rot[0, 1]) < 1e-5 and np.linalg.norm(shift) < 1e-5:
            break
    return _kabsch(moving, state)


def rigid_align(
    coords_moving: np.ndarray,
    coords_target: np.ndarray,
    feat_moving: np.ndarray,
    feat_target: np.ndarray,
    angle_step: int = 15,
    allow_reflection: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Rotation-invariant global rigid registration maximizing bidirectional concordance J_rigid."""
    s1 = _to_dense(coords_moving, dtype=np.float64)[:, :2]
    s2 = _to_dense(coords_target, dtype=np.float64)[:, :2]
    c1, c2 = s1.mean(axis=0), s2.mean(axis=0)
    s1_c, s2_c = s1 - c1, s2 - c2

    e1 = _to_dense(feat_moving, dtype=np.float64)
    e2 = _to_dense(feat_target, dtype=np.float64)
    e1 = e1 / (np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12)
    e2 = e2 / (np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12)

    tree2 = cKDTree(s2_c)
    sigma_s = float(np.sqrt(np.mean(np.sum(s2_c ** 2, axis=1)))) + 1e-12

    reflections = [np.eye(2), np.diag([-1.0, 1.0])] if allow_reflection else [np.eye(2)]
    best_score = -np.inf
    best_coords = s1_c.copy()
    best_info: dict[str, float] = {}

    for refl in reflections:
        src = s1_c @ refl
        for angle in range(0, 360, angle_step):
            rot, shift = _trimmed_icp(src, s2_c, tree2, float(angle))
            cand = src @ rot + shift
            d12, j12 = tree2.query(cand)
            d21, i21 = cKDTree(cand).query(s2_c)
            in1, in2 = _trimmed_inliers(d12), _trimmed_inliers(d21)
            sim = 0.5 * (
                float(np.einsum("ij,ij->i", e1[in1], e2[j12[in1]]).mean())
                + float(np.einsum("ij,ij->i", e2[in2], e1[i21[in2]]).mean())
            )
            geom = (float(d12.mean()) + float(d21.mean())) / sigma_s
            score = sim - geom
            if score > best_score:
                best_score = score
                best_coords = cand + c2
                best_info = {"j_rigid": score, "feature_sim": sim, "geom_penalty": geom}

    return best_coords, best_info


def _rasterize(xy: np.ndarray, features: np.ndarray, width: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    xy_pix = np.clip((xy + 1.0) * ((width - 1) / 2.0), 0.0, width - 1.001)
    col, row = xy_pix.T
    c, r = np.floor(col).astype(int), np.floor(row).astype(int)
    dc, dr = col - c, row - r
    channels = np.column_stack([np.ones(len(features), dtype=np.float32), features.astype(np.float32)])
    grid = np.zeros((width * width, channels.shape[1]), dtype=np.float32)
    for u, v, w in [
        (0, 0, (1 - dr) * (1 - dc)),
        (0, 1, (1 - dr) * dc),
        (1, 0, dr * (1 - dc)),
        (1, 1, dr * dc),
    ]:
        np.add.at(grid, (r + u) * width + (c + v), channels * w[:, None])
    grid = grid.reshape(width, width, -1)
    smooth = gaussian_filter(grid, sigma=(sigma, sigma, 0.0))
    density = smooth[:, :, 0]
    mask = np.clip(density / 0.45, 0.0, 1.0)
    signal = smooth[:, :, 1:] / np.maximum(density[:, :, None], 0.10)
    return signal, mask


def _sample(field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(field, coords, mode="bilinear", padding_mode="border", align_corners=True)


def _integrate_velocity(vel: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    delta = vel / 64.0
    for _ in range(6):
        delta = delta + _sample(delta, grid + delta.permute(0, 2, 3, 1))
    return delta


def nonrigid_diffeomorphic_refine(
    coords_moving: np.ndarray,
    coords_target: np.ndarray,
    feat_moving: np.ndarray,
    feat_target: np.ndarray,
    width: int = 100,
    stages: tuple[tuple[float, int, int, float], ...] = (
        (3.5, 5, 65, 0.023),
        (1.8, 9, 65, 0.012),
        (0.95, 15, 60, 0.006),
    ),
    allow_nonpositive_jacobian: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Coarse-to-fine symmetric diffeomorphic non-rigid refinement (Methods Section 4.8)."""
    moving = _to_dense(coords_moving, dtype=np.float64)[:, :2]
    fixed = _to_dense(coords_target, dtype=np.float64)[:, :2]
    feat_moving = _to_dense(feat_moving, dtype=np.float32)
    feat_target = _to_dense(feat_target, dtype=np.float32)
    center = np.vstack([moving, fixed]).mean(axis=0)
    scale = 1.20 * float(np.max(np.abs(np.vstack([moving, fixed]) - center))) + 1e-8
    mxy = (moving - center) / scale
    fxy = (fixed - center) / scale

    ticks = torch.linspace(-1.0, 1.0, width)
    gy, gx = torch.meshgrid(ticks, ticks, indexing="ij")
    grid = torch.stack((gx, gy), dim=-1)[None]
    taper = torch.clamp((1.0 - torch.maximum(gx.abs(), gy.abs())) / 0.13, 0.0, 1.0)[None, None]
    prev_vel = torch.zeros(1, 2, width, width)

    for sigma, knots, steps, lr in stages:
        a_np, am_np = _rasterize(mxy, feat_moving, width, sigma)
        b_np, bm_np = _rasterize(fxy, feat_target, width, sigma)
        active = np.concatenate([a_np[am_np > 0.7], b_np[bm_np > 0.7]], axis=0)
        if len(active) == 0:
            active = np.concatenate([a_np.reshape(-1, a_np.shape[-1]), b_np.reshape(-1, b_np.shape[-1])], axis=0)
        mu, std = active.mean(axis=0), active.std(axis=0)
        a_t = torch.from_numpy(np.clip((a_np - mu) / np.maximum(std, 0.04), -4.0, 4.0) * am_np[:, :, None]).permute(2, 0, 1)[None].float()
        b_t = torch.from_numpy(np.clip((b_np - mu) / np.maximum(std, 0.04), -4.0, 4.0) * bm_np[:, :, None]).permute(2, 0, 1)[None].float()
        am_t = torch.from_numpy(am_np)[None, None].float()
        bm_t = torch.from_numpy(bm_np)[None, None].float()

        ctrl = nn.Parameter(torch.zeros(1, 2, knots, knots))
        optim = torch.optim.Adam([ctrl], lr=lr)

        def get_vel() -> torch.Tensor:
            inc = F.interpolate(ctrl, size=(width, width), mode="bicubic", align_corners=True)
            return prev_vel + inc * taper

        for _ in range(steps):
            optim.zero_grad()
            vel = get_vel()
            plus = grid + _integrate_velocity(vel, grid).permute(0, 2, 3, 1)
            minus = grid + _integrate_velocity(-vel, grid).permute(0, 2, 3, 1)
            bw, aw = _sample(b_t, plus), _sample(a_t, minus)
            bmw, amw = _sample(bm_t, plus), _sample(am_t, minus)
            la = (am_t * (a_t - bw).square().mean(dim=1, keepdim=True)).sum() / (am_t.sum() + 1e-8)
            lb = (bm_t * (b_t - aw).square().mean(dim=1, keepdim=True)).sum() / (bm_t.sum() + 1e-8)
            overlap = (am_t - bmw).square().mean() + (bm_t - amw).square().mean()
            dyd = torch.diff(vel, dim=2) * ((width - 1) / 2.0)
            dxd = torch.diff(vel, dim=3) * ((width - 1) / 2.0)
            rough = dyd.square().sum(dim=1).mean() + dxd.square().sum(dim=1).mean()
            loss = 0.5 * (la + lb) + overlap + 0.20 * rough + 0.35 * vel.square().sum(dim=1).mean()
            loss.backward()
            optim.step()
        prev_vel = get_vel().detach()

    with torch.no_grad():
        tissue_mask = _rasterize(mxy, feat_moving, width, 0.95)[1] > 0.5
        pts = torch.as_tensor(mxy, dtype=torch.float32)[None, None]
        vel_eval = prev_vel
        damping_steps = 0
        while True:
            delta = _integrate_velocity(vel_eval, grid)
            shift = _sample(delta, pts)[0, :, 0].T.numpy()
            forward = (grid + delta.permute(0, 2, 3, 1))[0].numpy()
            gy_f, gx_f = np.gradient(forward, 2.0 / (width - 1), axis=(0, 1))
            jac = gx_f[:, :, 0] * gy_f[:, :, 1] - gx_f[:, :, 1] * gy_f[:, :, 0]
            det_tissue = jac[tissue_mask] if np.any(tissue_mask) else jac.ravel()
            if float(det_tissue.min()) > 0.0 or damping_steps >= 6:
                break
            vel_eval = vel_eval * 0.5
            damping_steps += 1
        min_tissue_jac = float(det_tissue.min())
        min_grid_jac = float(jac.min())
        if min_tissue_jac <= 0.0 and not allow_nonpositive_jacobian:
            raise RuntimeError(
                "Nonpositive tissue Jacobian persists after maximum velocity damping "
                f"(damping_steps={damping_steps}, min_tissue_jacobian={min_tissue_jac:.6f}, "
                f"min_grid_jacobian={min_grid_jac:.6f})."
            )
        if damping_steps > 0:
            warnings.warn(
                f"Non-positive tissue Jacobian detected during diffeomorphic warp; "
                f"applied {damping_steps}x 0.5 velocity damping (min_tissue_jacobian={min_tissue_jac:.4f}).",
                RuntimeWarning,
                stacklevel=2,
            )

    return moving + shift * scale, {
        "min_jacobian": min_tissue_jac,
        "min_tissue_jacobian": min_tissue_jac,
        "min_grid_jacobian": min_grid_jac,
        "damping_steps": int(damping_steps),
    }


def align_slices(
    coords_moving: np.ndarray,
    coords_target: np.ndarray,
    feat_moving: np.ndarray,
    feat_target: np.ndarray,
    nonrigid: bool = True,
    angle_step: int = 15,
    allow_reflection: bool = False,
    allow_nonpositive_jacobian: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Align a moving spatial section onto a reference section (Methods Section 4.8)."""
    feat_m_dense = _to_dense(feat_moving, dtype=np.float64)
    feat_t_dense = _to_dense(feat_target, dtype=np.float64)
    rigid_coords, info = rigid_align(
        coords_moving,
        coords_target,
        feat_m_dense,
        feat_t_dense,
        angle_step=angle_step,
        allow_reflection=allow_reflection,
    )
    if not nonrigid:
        info["min_jacobian"] = 1.0
        info["min_tissue_jacobian"] = 1.0
        info["min_grid_jacobian"] = 1.0
        return rigid_coords, info
    warped, warp_info = nonrigid_diffeomorphic_refine(
        rigid_coords,
        coords_target,
        feat_m_dense,
        feat_t_dense,
        allow_nonpositive_jacobian=allow_nonpositive_jacobian,
    )
    info.update(warp_info)
    return warped, info


def _within_slice_knn(xy: np.ndarray, k: int = 6) -> np.ndarray:
    n = len(xy)
    k_eff = min(max(int(k), 0), max(0, n - 1))
    if k_eff == 0:
        return np.empty((2, 0), dtype=np.int64)
    idx = np.asarray(cKDTree(xy).query(xy, k=k_eff + 1)[1], dtype=np.int64).reshape(n, k_eff + 1)
    self_ids = np.arange(n, dtype=np.int64)
    bad = np.flatnonzero(idx[:, 0] != self_ids)
    for row in bad:
        pos = np.flatnonzero(idx[row] == row)
        if pos.size > 0:
            p = int(pos[0])
            idx[row, 0], idx[row, p] = idx[row, p], idx[row, 0]
        else:
            idx[row, 1:] = idx[row, :-1].copy()
            idx[row, 0] = row
    nbrs = idx[:, 1:]
    src = np.repeat(self_ids, k_eff)
    dst = nbrs.ravel()
    return np.stack([src, dst], axis=0)


def _slice_spatial_lowpass(
    x_slice: np.ndarray,
    directed_edges: np.ndarray,
    max_modes: int = 1024,
    clip_nonneg: bool = True,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    n = len(x_slice)
    g = csr_matrix((np.ones(directed_edges.shape[1]), directed_edges), shape=(n, n))
    op = laplacian(g.maximum(g.T))
    n_modes = min(max_modes, max(2, n - 2))
    if n <= 4500:
        vals, vec = linalg.eigh(op.toarray(), subset_by_index=(0, n_modes - 1))
    else:
        vals, vec = eigsh(
            op.tocsc(),
            k=n_modes,
            sigma=-0.01,
            which="LM",
            v0=np.random.default_rng(seed).standard_normal(n),
        )
        order = np.argsort(vals)
        vals, vec = vals[order], vec[:, order]
    vals = np.maximum(vals, 0.0)
    fixed = vec @ ((vec.T @ x_slice) / (1.0 + 0.05 * vals[:, None]))
    if clip_nonneg:
        fixed = fixed.clip(min=0.0)
    return fixed.astype(np.float32), int(n_modes)


def _shared_gene_spectrum(x: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    n = min(5000, len(x))
    rows = np.random.RandomState(seed).choice(len(x), n, replace=False)
    corr = np.nan_to_num(np.corrcoef(x[rows].T), nan=0.0)
    np.fill_diagonal(corr, 0.0)
    k_g = min(6, max(1, len(corr) - 1))
    neighbors = np.argsort(-corr, axis=1, kind="stable")[:, :k_g]
    src = np.repeat(np.arange(len(corr)), neighbors.shape[1])
    dst = neighbors.ravel()
    graph = csr_matrix((np.maximum(corr[src, dst], 0.0), (src, dst)), shape=corr.shape)
    graph = graph.maximum(graph.T)
    max_mode = min(1023, max(2, x.shape[1] - 2))
    vals, vec = linalg.eigh(laplacian(graph).toarray(), subset_by_index=(0, max_mode))
    skip = min(10, max(0, vec.shape[1] - 4))
    spec = ((x @ vec[:, skip:]) / (1.0 + 0.05 * vals[skip:])).astype(np.float32)
    basis = vec[:, skip:].T.astype(np.float32)
    return spec, basis


def align_adata_slices(
    adata_moving: ad.AnnData,
    adata_target: ad.AnnData,
    coords_moving: np.ndarray | None = None,
    spatial_key: str = "spatial",
    epochs: int = 600,
    max_spatial_modes: int = 1024,
    angle_step: int = 15,
    allow_reflection: bool = True,
    nonrigid: bool = True,
    holdout_fraction: float = 0.0,
    holdout_seed: int = 42,
    device: str = "auto",
    seed: int = 0,
    verbose: bool = True,
    return_model: bool = False,
    allow_nonpositive_jacobian: bool = False,
    label_key: str | None = None,
    exclude_labels: Sequence[str] | None = DEFAULT_EXCLUDED_LABELS,
) -> tuple[np.ndarray, np.ndarray, dict] | tuple[np.ndarray, np.ndarray, dict, nn.Module]:
    """Jointly embed two spatial slices with unified 600-epoch SpaTune and align via rigid + diffeomorphic warp.

    Training always uses all spots in both slices with zero annotation-based filtering; optional
    ``label_key`` / ``exclude_labels`` are evaluated strictly post-alignment.
    """
    if not (0.0 <= float(holdout_fraction) < 1.0):
        raise ValueError(f"holdout_fraction must lie in [0.0, 1.0), got {holdout_fraction!r}.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    if dev.type == "mps":
        dev = torch.device("cpu")

    xy_m = np.asarray(
        coords_moving if coords_moving is not None else adata_moving.obsm[spatial_key],
        dtype=np.float64,
    )[:, :2]
    xy_t = np.asarray(adata_target.obsm[spatial_key], dtype=np.float64)[:, :2]
    n_a, n_b = len(xy_m), len(xy_t)
    n_total = n_a + n_b
    if n_a < 4 or n_b < 4:
        raise ValueError(
            f"align_adata_slices requires at least 4 observations per slice, got n_moving={n_a}, n_target={n_b}."
        )

    common = adata_moving.var_names.intersection(adata_target.var_names, sort=False)
    ix_a = adata_moving.var_names.get_indexer(common)
    ix_b = adata_target.var_names.get_indexer(common)
    ca = csr_matrix(adata_moving.X)[:, ix_a].tocsc()
    cb = csr_matrix(adata_target.X)[:, ix_b].tocsc()
    fa = np.diff(ca.indptr) / max(1, ca.shape[0])
    fb = np.diff(cb.indptr) / max(1, cb.shape[0])
    eligible = np.flatnonzero((np.minimum(fa, fb) >= 0.04) & (np.maximum(fa, fb) <= 0.97))
    if len(eligible) < min(160, len(common)):
        eligible = np.flatnonzero((np.minimum(fa, fb) >= 0.01) & (np.maximum(fa, fb) <= 0.995))
    if len(eligible) < 20:
        eligible = np.arange(len(common))
    order = np.argsort(np.minimum(fa, fb)[eligible], kind="stable")
    keep = eligible[order[-min(640, len(eligible)) :]]
    if float(holdout_fraction) > 0.0 and len(keep) > 2:
        shuffled = np.random.default_rng(int(holdout_seed)).permutation(keep)
        n_held = min(max(0, int(np.floor(float(holdout_fraction) * len(keep)))), len(keep) - 2)
        held_idx = shuffled[:n_held]
        fit_idx = shuffled[n_held:]
    else:
        held_idx = np.empty(0, dtype=keep.dtype)
        fit_idx = keep

    if len(fit_idx) < 6:
        raise ValueError(
            f"align_adata_slices requires at least 6 fitting genes after holdout split, "
            f"got {len(fit_idx)} (common_genes={len(common)}, holdout_fraction={holdout_fraction})."
        )

    # Strictly inspect ONLY fit_idx columns so held-out gene perturbations cannot leak into scaling/normalization
    ca_fit = ca[:, fit_idx]
    cb_fit = cb[:, fit_idx]
    is_counts = _is_count_like(ca_fit) and _is_count_like(cb_fit)

    # 24-NN spatially smoothed 12-PC initial orientation features
    smoothed_init = []
    for c_mat, xy_i in ((ca_fit, xy_m), (cb_fit, xy_t)):
        x_i = c_mat.toarray().astype(np.float64)
        if is_counts:
            x_i = np.log1p(x_i * 1000.0 / np.maximum(x_i.sum(axis=1, keepdims=True), 1.0))
        k_nn = min(24, max(1, len(xy_i) - 1))
        nbrs = cKDTree(xy_i).query(xy_i, k=k_nn)[1]
        if nbrs.ndim == 1:
            nbrs = nbrs[:, None]
        rows = np.array_split(nbrs, min(40, len(xy_i)))
        smoothed_init.append(np.concatenate([x_i[batch].mean(axis=1) for batch in rows]))
    comb = np.vstack(smoothed_init)
    comb -= comb.mean(axis=0)
    comb /= np.maximum(comb.std(axis=0), 0.10)
    n_init_pc = min(12, comb.shape[0] - 1, comb.shape[1] - 1)
    pca_emb = PCA(n_components=n_init_pc, random_state=seed, svd_solver="randomized").fit_transform(comb)
    pca_emb /= np.maximum(pca_emb.std(axis=0), 1e-10)
    pca_emb /= np.maximum(np.linalg.norm(pca_emb, axis=1, keepdims=True), 1e-10)
    pca_a, pca_b = pca_emb[:n_a], pca_emb[n_a:]

    # Shared normalization for unified 600-epoch SpaTune
    fit_counts = sparse.vstack([ca_fit, cb_fit], format="csr").astype(np.float32)
    has_neg = bool(fit_counts.nnz > 0 and np.any(fit_counts.data < -1e-6))
    if is_counts:
        totals = np.asarray(fit_counts.sum(axis=1))[:, 0]
        pos_totals = totals[totals > 0]
        density = float(np.median(pos_totals)) if len(pos_totals) else 1000.0
        fit_counts = (sparse.diags(density / np.maximum(totals, 1.0)) @ fit_counts).tocsr()
        fit_counts.data = np.log1p(fit_counts.data)
    x_fit = fit_counts.toarray()

    k_pc = min(30, x_fit.shape[0] - 1, x_fit.shape[1] - 1)
    pcs = PCA(n_components=k_pc, svd_solver="arpack", random_state=seed).fit_transform(x_fit)
    pcs = (pcs / (np.sqrt(np.mean(pcs ** 2)) + 1e-12)).astype(np.float32)

    ad_pre = ad.AnnData(X=x_fit)
    sc.pp.pca(ad_pre, n_comps=min(50, x_fit.shape[0] - 1, x_fit.shape[1] - 1), svd_solver="arpack", random_state=seed)
    sc.pp.neighbors(ad_pre, random_state=seed)
    try:
        sc.tl.louvain(ad_pre, resolution=0.6, random_state=seed, key_added="pre")
    except ImportError:
        try:
            sc.tl.leiden(ad_pre, resolution=0.6, random_state=seed, flavor="igraph", n_iterations=2, key_added="pre")
        except TypeError:
            sc.tl.leiden(ad_pre, resolution=0.6, random_state=seed, key_added="pre")
    groups = ad_pre.obs["pre"].to_numpy()
    del ad_pre

    edges_a = _within_slice_knn(xy_m, k=min(6, n_a - 1))
    edges_b = _within_slice_knn(xy_t, k=min(6, n_b - 1))
    fixed_a, modes_a = _slice_spatial_lowpass(
        x_fit[:n_a], edges_a, max_modes=max_spatial_modes, clip_nonneg=(not has_neg), seed=seed
    )
    fixed_b, modes_b = _slice_spatial_lowpass(
        x_fit[n_a:], edges_b, max_modes=max_spatial_modes, clip_nonneg=(not has_neg), seed=seed
    )
    fixed_np = np.vstack([fixed_a, fixed_b])
    directed = np.concatenate([edges_a, edges_b + n_a], axis=1)

    def _edge_tensor(ed: np.ndarray) -> torch.Tensor:
        nodes = np.arange(n_total)
        with_self = np.concatenate([ed, np.stack([nodes, nodes])], axis=1)
        return coalesce(torch.from_numpy(with_self.astype(np.int64)), num_nodes=n_total).flip(0)

    unpruned_cpu = _edge_tensor(directed)
    pruned_cpu = _edge_tensor(directed[:, groups[directed[0]] == groups[directed[1]]])
    spec_np, basis_np = _shared_gene_spectrum(x_fit, seed=seed)

    torch.manual_seed(seed)
    spot_cls = SignedProteinSPOT if has_neg else SPOT
    model = spot_cls(dim=x_fit.shape[1], dims_spot=[spec_np.shape[1], 256, k_pc], device="cpu", cluster=True)
    low, high = spatial_channels(unpruned_cpu, n_total)
    torch.manual_seed(seed)
    model.GATE_spot = ACMInputGAT(
        model.GATE_spot,
        torch.from_numpy(pcs),
        low,
        high,
        latent_dim=k_pc,
        high_scale=0.5,
    )
    model = model.to(dev)
    spectrum = torch.from_numpy(spec_np).to(dev)
    gene_basis = torch.from_numpy(basis_np).to(dev)
    fixed = torch.from_numpy(fixed_np).to(dev)
    expression = torch.from_numpy(np.ascontiguousarray(x_fit, dtype=np.float32)).to(dev)
    unpruned = unpruned_cpu.to(dev)
    pruned = pruned_cpu.to(dev)

    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    dim = expression.shape[1]
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        z, sig = model.GATE_spot(spectrum, unpruned, pruned)
        learned = model.iGFT_spot(sig, gene_basis)
        leaky = model.CrossAtt.leakyrelu
        att1 = leaky(fixed @ model.CrossAtt.a1[:dim] + learned @ model.CrossAtt.a1[dim:])
        att2 = leaky(fixed @ model.CrossAtt.a2[:dim] + learned @ model.CrossAtt.a2[dim:])
        weights = torch.softmax(torch.cat([att1, att2], dim=1), dim=1)
        rec = weights[:, :1] * fixed + weights[:, 1:] * learned
        loss = (rec - expression).square().mean() + 20.0 * (sig - spectrum).square().mean()
        loss.backward()
        optimizer.step()
        if verbose and (epoch == 1 or epoch % 150 == 0 or epoch == epochs):
            print(f"[SpaTune Align] Epoch {epoch:4d}/{epochs} | loss={float(loss.detach().cpu()):.5f}")

    model.eval()
    with torch.no_grad():
        z_out, _ = model.GATE_spot(spectrum, unpruned, pruned)
    latent = z_out.detach().cpu().numpy().astype(np.float64)
    latent -= latent.mean(axis=0)
    latent /= np.sqrt(np.mean(np.sum(latent ** 2, axis=1))) + 1e-12
    direct = pcs.astype(np.float64) / np.sqrt(pcs.shape[1])
    feat = PCA(n_components=k_pc, svd_solver="full").fit_transform(
        np.column_stack((np.sqrt(0.8) * latent, np.sqrt(0.2) * direct))
    ).astype(np.float32)
    feat_a, feat_b = feat[:n_a], feat[n_a:]

    rigid_xy, info = rigid_align(
        xy_m,
        xy_t,
        pca_a,
        pca_b,
        angle_step=angle_step,
        allow_reflection=allow_reflection,
    )
    fit_genes = [str(g) for g in common[fit_idx]]
    held_out_genes = [str(g) for g in common[held_idx]]
    info["holdout_fraction"] = float(holdout_fraction)
    info["holdout_seed"] = int(holdout_seed)
    info["holdout_rule"] = "random_permutation_seed"
    info["n_moving"] = int(n_a)
    info["n_target"] = int(n_b)
    info["n_fit_genes"] = int(len(fit_idx))
    info["n_held_out_genes"] = int(len(held_idx))
    info["fit_genes"] = fit_genes
    info["held_out_genes"] = held_out_genes
    info["fit_genes_sha256"] = _sha256_str_list(fit_genes)
    info["held_out_genes_sha256"] = _sha256_str_list(held_out_genes)
    info["spatial_modes"] = (modes_a, modes_b)
    info["gene_modes"] = int(spec_np.shape[1])

    if nonrigid:
        warped_xy, warp_info = nonrigid_diffeomorphic_refine(
            rigid_xy,
            xy_t,
            feat_a,
            feat_b,
            allow_nonpositive_jacobian=allow_nonpositive_jacobian,
        )
        info.update(warp_info)
    else:
        warped_xy = rigid_xy.copy()
        info["min_jacobian"] = 1.0
        info["min_tissue_jacobian"] = 1.0
        info["min_grid_jacobian"] = 1.0
        info["damping_steps"] = 0

    # Strictly post-alignment evaluation metrics (never used during model or warp fitting)
    dummy_m = np.zeros(n_a, dtype=int)
    dummy_t = np.zeros(n_b, dtype=int)
    info["all_gene_pcc"] = float(
        evaluate_alignment(
            warped_xy,
            xy_t,
            dummy_m,
            dummy_t,
            expr_moving=ca.tocsr(),
            expr_target=cb.tocsr(),
        )["PCC"]
    )
    if len(held_idx) > 0:
        xh_a = _prepare_cp1k_log1p(ca[:, held_idx], is_counts=is_counts)
        xh_b = _prepare_cp1k_log1p(cb[:, held_idx], is_counts=is_counts)
        info["held_out_pcc"] = float(
            evaluate_alignment(
                warped_xy,
                xy_t,
                dummy_m,
                dummy_t,
                expr_moving=xh_a,
                expr_target=xh_b,
            )["PCC"]
        )
    else:
        info["held_out_pcc"] = None

    if label_key is not None and label_key in adata_moving.obs and label_key in adata_target.obs:
        vm = build_eval_mask(adata_moving.obs[label_key], exclude_labels=exclude_labels)
        vt = build_eval_mask(adata_target.obs[label_key], exclude_labels=exclude_labels)
        ym = pd.Series(adata_moving.obs[label_key]).astype(str).to_numpy()
        yt = pd.Series(adata_target.obs[label_key]).astype(str).to_numpy()
        info["ci"] = (
            float(
                evaluate_alignment(
                    warped_xy[vm],
                    xy_t[vt],
                    ym[vm],
                    yt[vt],
                    exclude_labels=exclude_labels,
                )["CI"]
            )
            if (np.any(vm) and np.any(vt))
            else 0.0
        )
    else:
        info["ci"] = None

    if return_model:
        return rigid_xy, warped_xy, info, model
    return rigid_xy, warped_xy, info
