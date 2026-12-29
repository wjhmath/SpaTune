"""Memory-efficient sparse k-NN dual-graph SpaTune engine for large-scale (>10^5) spatial atlases.

Provides the scalable sparse k-NN dual-graph 3-channel frequency-adaptive autoencoder
for 100k+ spatial atlases on CUDA, Apple Silicon MPS, and CPU without N x N eigendecomposition.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree


def _canonical_tie_order(
    xy: np.ndarray,
    observation_ids: np.ndarray | None = None,
    tie_features: np.ndarray | None = None,
) -> np.ndarray:
    """Return canonical permutation breaking Euclidean distance ties deterministically."""
    n = len(xy)
    coord_keys = [np.round(xy[:, d], 12) for d in range(xy.shape[1] - 1, -1, -1)]
    if observation_ids is not None:
        ids = np.asarray(observation_ids).astype(str)
        return np.lexsort((np.arange(n, dtype=np.intp), *coord_keys, ids)).astype(np.intp, copy=False)
    if tie_features is not None:
        feat = np.asarray(tie_features, dtype=np.float64)
        if feat.ndim == 1:
            feat = feat[:, None]
        n_cols = min(feat.shape[1], 12)
        feat_keys = [np.round(feat[:, d], 6) for d in range(n_cols - 1, -1, -1)]
        return np.lexsort((np.arange(n, dtype=np.intp), *feat_keys, *coord_keys)).astype(np.intp, copy=False)
    return np.lexsort((np.arange(n, dtype=np.intp), *coord_keys)).astype(np.intp, copy=False)


def _query_knn(
    xy: np.ndarray,
    k: int,
    observation_ids: np.ndarray | None = None,
    tie_features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Query k nearest spatial neighbors via bounded-thread cKDTree with deterministic tie-breaking.

    Guarantees self at column 0, zero self-loops in columns ``1..k``, zero duplicate neighbors,
    and canonical tie-breaking on equidistant lattice neighbors while keeping non-tied
    large-scale (10^5+) queries fast.

    Notes
    -----
    - **Duplicate-coordinate row-permutation invariance**: Strict invariance to input row
      permutations when two or more observations share identical coordinates requires passing
      unique ``observation_ids`` or distinguishing ``tie_features`` (as ``build_dual_spatial_graphs``
      does automatically). Calling ``_query_knn(xy, k)`` directly with both ``observation_ids=None``
      and ``tie_features=None`` falls back to input row order to break exact coordinate duplicates.
    - **Cross-version tie-order note (``v1.0.4`` vs. ``v1.0.3``)**: Deterministic canonical
      tie-breaking on equidistant lattice neighbors introduced in ``v1.0.4`` can alter boundary
      neighbor selection relative to ``v1.0.3``'s raw ``cKDTree`` tie order, whereas the sparse
      roughness operator itself is identical across versions given a fixed neighbor graph and
      identical edge weights.
    """
    xy_64 = np.asarray(xy, dtype=np.float64)
    n_obs = xy_64.shape[0]
    k_eff = min(max(int(k), 0), max(0, n_obs - 1))
    if n_obs == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.int64)
    if k_eff == 0:
        return np.zeros((n_obs, 1), dtype=np.float32), np.arange(n_obs, dtype=np.int64)[:, None]

    workers = min(8, os.cpu_count() or 1)
    tree = cKDTree(xy_64)
    k_probe = min(n_obs, k_eff + 2)
    dists, idx = tree.query(xy_64, k=k_probe, workers=workers)
    dists = np.asarray(dists, dtype=np.float64).reshape(n_obs, k_probe)
    idx = np.asarray(idx, dtype=np.int64).reshape(n_obs, k_probe)

    self_ids = np.arange(n_obs, dtype=np.int64)
    if k_probe > k_eff + 1:
        d_k_arr = dists[:, k_eff]
        tol_b = np.maximum(d_k_arr, 1.0) * 1e-6
        boundary_tie = dists[:, k_eff + 1] <= d_k_arr + tol_b
    else:
        boundary_tie = np.zeros(n_obs, dtype=bool)
    need_ball = (idx[:, 0] != self_ids) | boundary_tie

    out_idx = np.empty((n_obs, k_eff + 1), dtype=np.int64)
    out_dists = np.empty((n_obs, k_eff + 1), dtype=np.float64)
    out_idx[:, 0] = self_ids
    out_dists[:, 0] = 0.0

    clean_rows = np.flatnonzero(~need_ball)
    ball_rows = np.flatnonzero(need_ball)

    has_int_tie = np.zeros(clean_rows.size, dtype=bool)
    if clean_rows.size > 0:
        c_idx = idx[clean_rows, 1 : k_eff + 1]
        c_dist = dists[clean_rows, 1 : k_eff + 1]
        if k_eff > 1:
            c_scale = np.maximum(c_dist[:, -1:], 1.0)
            has_int_tie = np.any(np.diff(c_dist, axis=1) <= c_scale * 1e-6, axis=1)
        no_tie_pos = np.flatnonzero(~has_int_tie)
        if no_tie_pos.size > 0:
            rows_nt = clean_rows[no_tie_pos]
            out_idx[rows_nt, 1:] = c_idx[no_tie_pos]
            out_dists[rows_nt, 1:] = c_dist[no_tie_pos]

    need_tie_rank = (ball_rows.size > 0) or bool(np.any(has_int_tie))
    if need_tie_rank:
        order = _canonical_tie_order(
            xy_64,
            observation_ids=observation_ids,
            tie_features=tie_features,
        )
        tie_rank = np.empty(n_obs, dtype=np.intp)
        tie_rank[order] = np.arange(n_obs, dtype=np.intp)

        if clean_rows.size > 0 and np.any(has_int_tie):
            for p in np.flatnonzero(has_int_tie):
                row_cands = c_idx[p]
                row_d = c_dist[p]
                sc_r = float(row_d[-1]) if float(row_d[-1]) > 0.0 else 1.0
                ord_r = np.lexsort((tie_rank[row_cands], np.round(row_d / sc_r, 12)))
                row_id = clean_rows[p]
                out_idx[row_id, 1:] = row_cands[ord_r]
                out_dists[row_id, 1:] = row_d[ord_r]

        if ball_rows.size > 0:
            r_k = dists[ball_rows, k_eff]
            radii = r_k + np.maximum(r_k, 1.0) * 1e-6
            cand_lists = tree.query_ball_point(xy_64[ball_rows], radii, workers=workers)
            for pos_i, row in enumerate(ball_rows):
                cands = np.asarray(cand_lists[pos_i], dtype=np.int64)
                cands = cands[cands != row]
                if cands.size < k_eff:
                    d_all = np.linalg.norm(xy_64 - xy_64[row], axis=1)
                    d_all[row] = np.inf
                    dk_val = float(np.partition(d_all, k_eff - 1)[k_eff - 1])
                    sc_r = dk_val if (np.isfinite(dk_val) and dk_val > 0.0) else 1.0
                    cands = np.flatnonzero(d_all <= dk_val + sc_r * 1e-6).astype(np.int64, copy=False)
                    d_c = d_all[cands]
                else:
                    diff = xy_64[cands] - xy_64[row]
                    d_c = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                    dk_val = float(np.partition(d_c, k_eff - 1)[k_eff - 1])
                    sc_r = dk_val if (np.isfinite(dk_val) and dk_val > 0.0) else 1.0
                ord_c = np.lexsort((tie_rank[cands], np.round(d_c / sc_r, 12)))[:k_eff]
                out_idx[row, 1:] = cands[ord_c]
                out_dists[row, 1:] = d_c[ord_c]

    return out_dists.astype(np.float32, copy=False), out_idx


def build_dual_spatial_graphs(
    xy: np.ndarray,
    pcs: np.ndarray,
    k: int = 10,
    sections: np.ndarray | None = None,
    observation_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct full Gaussian k-NN graph W_full and cosine-pruned boundary graph W_prun.

    When ``sections`` is provided, neighbor search is restricted strictly within each 2D
    section (``xy[:, :2]``) so zero cross-slice edges are introduced.
    """
    xy = np.asarray(xy, dtype=np.float32)
    pcs = np.asarray(pcs, dtype=np.float32)
    n_obs = xy.shape[0]
    p_norm = pcs / (np.linalg.norm(pcs, axis=1, keepdims=True) + 1e-8)
    ids_arr = None if observation_ids is None else np.asarray(observation_ids).astype(str)

    if sections is None:
        dists, idx = _query_knn(
            xy,
            k,
            observation_ids=ids_arr,
            tie_features=None if ids_arr is not None else p_norm,
        )
        if idx.shape[1] <= 1:
            ones = np.ones((n_obs, idx.shape[1]), dtype=np.float32)
            return idx, ones, ones.copy()
        sig = float(np.median(dists[:, 1:]) + 1e-8)
        w_full = np.exp(-0.5 * (dists / sig) ** 2).astype(np.float32)
        w_full /= w_full.sum(axis=1, keepdims=True) + 1e-8

        cos = np.einsum("ij,ikj->ik", p_norm, p_norm[idx]).astype(np.float32)
        gate = np.clip((cos - 0.10) / 0.90, 0.0, 1.0) ** 1.5
        gate[:, 0] = 1.0
        w_prun = w_full * gate
        w_prun /= w_prun.sum(axis=1, keepdims=True) + 1e-8
        return idx.astype(np.int64), w_full, w_prun

    sec_arr = np.asarray(sections).astype(str)
    xy_2d = xy[:, : min(2, xy.shape[1])]
    max_local_k = max((min(k, max(0, int((sec_arr == s).sum()) - 1)) for s in np.unique(sec_arr)), default=0)
    width = max_local_k + 1
    idx = np.repeat(np.arange(n_obs, dtype=np.int64)[:, None], width, axis=1)
    w_full = np.zeros((n_obs, width), dtype=np.float32)
    w_prun = np.zeros((n_obs, width), dtype=np.float32)
    w_full[:, 0] = 1.0
    w_prun[:, 0] = 1.0

    for sec in np.unique(sec_arr):
        rows = np.flatnonzero(sec_arr == sec)
        if len(rows) <= 1:
            continue
        k_s = min(k, len(rows) - 1)
        d_s, loc_idx = _query_knn(
            xy_2d[rows],
            k_s,
            observation_ids=None if ids_arr is None else ids_arr[rows],
            tie_features=None if ids_arr is not None else p_norm[rows],
        )
        glob_idx = rows[loc_idx]
        sig_s = float(np.median(d_s[:, 1:]) + 1e-8)
        wf_s = np.exp(-0.5 * (d_s / sig_s) ** 2).astype(np.float32)
        wf_s /= wf_s.sum(axis=1, keepdims=True) + 1e-8

        cos_s = np.einsum("ij,ikj->ik", p_norm[rows], p_norm[glob_idx]).astype(np.float32)
        gate_s = np.clip((cos_s - 0.10) / 0.90, 0.0, 1.0) ** 1.5
        gate_s[:, 0] = 1.0
        wp_s = wf_s * gate_s
        wp_s /= wp_s.sum(axis=1, keepdims=True) + 1e-8

        idx[rows, : k_s + 1] = glob_idx
        w_full[rows, :] = 0.0
        w_prun[rows, :] = 0.0
        w_full[rows, : k_s + 1] = wf_s
        w_prun[rows, : k_s + 1] = wp_s
    return idx, w_full, w_prun


def knn_prop(x: torch.Tensor, nbr_idx: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Collision-free k-NN gather-reduce propagation: (N, k+1, D) * (N, k+1, 1) -> (N, D)."""
    return (x[nbr_idx] * weights.unsqueeze(-1)).sum(dim=1)


def _local_weighted_roughness(
    z: torch.Tensor,
    nbr_idx_off: torch.Tensor,
    w_off: torch.Tensor,
    w_off_sum: torch.Tensor,
) -> torch.Tensor:
    """Memory-efficient exact sum_m w_{i,m} * mean_d((z_i - z_{j_m}.detach())^2) without keeping (N, k, D) in autograd."""
    z_det = z.detach()
    z_sq = z.pow(2).mean(dim=-1)
    nbr_sq = (z_det.pow(2).mean(dim=-1)[nbr_idx_off] * w_off).sum(dim=1)
    nbr_weighted = knn_prop(z_det, nbr_idx_off, w_off)
    cross = (z * nbr_weighted).mean(dim=-1)
    return torch.clamp(w_off_sum * z_sq + nbr_sq - 2.0 * cross, min=0.0)


VALID_SPARSE_ABLATIONS: tuple[str, ...] = (
    "full",
    "fixed_gate",
    "no_high",
    "no_pruned_graph",
    "no_align_loss",
    "low_only",
    "high_only",
)


def _normalize_sparse_ablation(
    ablation: str | None = None,
    ablation_mode: str | None = None,
) -> str | None:
    if ablation is not None and ablation_mode is not None:
        a1 = None if ablation == "full" else ablation
        a2 = None if ablation_mode == "full" else ablation_mode
        if a1 != a2:
            raise ValueError(
                f"Conflicting ablation ({ablation!r}) and ablation_mode ({ablation_mode!r}) arguments."
            )
    raw = ablation_mode if ablation_mode is not None else ablation
    if raw is None or raw == "full":
        return None
    if raw not in VALID_SPARSE_ABLATIONS:
        raise ValueError(
            f"Unsupported ablation mode: {raw!r}. Choose from {VALID_SPARSE_ABLATIONS}."
        )
    return raw


class SparseSpaTuneNet(nn.Module):
    """Unified sparse k-NN dual-graph 3-channel frequency-adaptive autoencoder.

    Supports both standalone single-frequency ablations (``"low_only"``, ``"high_only"``) and
    strictly controlled single-factor ablations isolating one architectural or loss component
    at a time relative to ``"full"`` (or ``None``):

    - ``"fixed_gate"``: identical 3 channels, boundary-pruned propagation, and
      ``10*L_rec + 0.5*L_rough + 0.30*L_align`` loss (omitting only ``L_moe``), with fixed
      uniform channel gates ``(1/3, 1/3, 1/3)`` and fixed readout ``beta_sp = 0.5``.
    - ``"no_high"``: identical architecture, boundary-pruned propagation, dynamic gating, and
      all 4 losses, removing only the high-pass channel (2-channel dynamic gate over
      ``[low, id]`` with ``alpha_high = 0`` and readout ``beta_sp = sigmoid(8*(alpha_low - alpha_id))``).
    - ``"no_pruned_graph"``: identical 3-channel dynamic gating and all 4 losses, replacing
      only ``W_prun`` with the unpruned spatial graph ``W_full`` in propagation, roughness,
      and alignment.
    - ``"no_align_loss"``: identical 3-channel dynamic gating, boundary-pruned propagation,
      and readout, setting only the weight of ``L_align`` to ``0.0``.
    """

    def __init__(
        self,
        in_dim: int = 50,
        hid_dim: int = 128,
        lat_dim: int = 36,
        ablation: str | None = None,
        ablation_mode: str | None = None,
    ):
        super().__init__()
        self.ablation = _normalize_sparse_ablation(ablation=ablation, ablation_mode=ablation_mode)
        self.enc_low = nn.Linear(in_dim, hid_dim)
        self.enc_high = nn.Linear(in_dim, hid_dim)
        self.enc_id = nn.Linear(in_dim, hid_dim)
        self.att_gate = nn.Sequential(
            nn.Linear(hid_dim * 3, 48),
            nn.ELU(),
            nn.Linear(48, 3),
        )
        self.proj_z = nn.Linear(hid_dim, lat_dim)
        self.dec = nn.Sequential(
            nn.Linear(lat_dim, hid_dim),
            nn.ELU(),
            nn.Linear(hid_dim, in_dim),
        )

    def encode_channels(
        self,
        x_lp: torch.Tensor,
        x_hp: torch.Tensor,
        x_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project equal-RMS spectral channels without pre-damping the high-pass channel."""
        hl = F.elu(self.enc_low(x_lp))
        hh = F.elu(self.enc_high(x_hp))
        hi = F.elu(self.enc_id(x_id))
        return hl, hh, hi

    def _gate_and_mix(
        self,
        hl: torch.Tensor,
        hh: torch.Tensor,
        hi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ablation == "fixed_gate":
            al = torch.full(
                (hl.size(0), 3),
                1.0 / 3.0,
                device=hl.device,
                dtype=hl.dtype,
            )
            h = al[:, 0:1] * hl + al[:, 1:2] * hh + al[:, 2:3] * hi
            return h, al
        if self.ablation == "no_high":
            hh_zero = torch.zeros_like(hl)
            logits = self.att_gate(torch.cat([hl, hh_zero, hi], dim=-1))
            al_2 = torch.softmax(logits[:, [0, 2]], dim=-1)
            zeros = torch.zeros_like(al_2[:, 0])
            al = torch.stack([al_2[:, 0], zeros, al_2[:, 1]], dim=-1)
            h = al[:, 0:1] * hl + al[:, 2:3] * hi
            return h, al
        al = torch.softmax(self.att_gate(torch.cat([hl, hh, hi], dim=-1)), dim=-1)
        h = al[:, 0:1] * hl + al[:, 1:2] * hh + al[:, 2:3] * hi
        return h, al

    def encode(
        self,
        x_lp: torch.Tensor,
        x_hp: torch.Tensor,
        x_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ablation == "low_only":
            hl = F.elu(self.enc_low(x_lp))
            al = torch.zeros((x_lp.size(0), 3), device=x_lp.device, dtype=x_lp.dtype)
            al[:, 0] = 1.0
            return self.proj_z(hl), al
        if self.ablation == "high_only":
            hh = F.elu(self.enc_high(x_hp))
            al = torch.zeros((x_hp.size(0), 3), device=x_hp.device, dtype=x_hp.dtype)
            al[:, 1] = 1.0
            return self.proj_z(hh), al
        if self.ablation == "no_high":
            hl = F.elu(self.enc_low(x_lp))
            hi = F.elu(self.enc_id(x_id))
            hh = torch.zeros_like(hl)
            h, al = self._gate_and_mix(hl, hh, hi)
            return self.proj_z(h), al

        hl, hh, hi = self.encode_channels(x_lp, x_hp, x_id)
        h, al = self._gate_and_mix(hl, hh, hi)
        return self.proj_z(h), al

    def forward(
        self,
        x_lp: torch.Tensor,
        x_hp: torch.Tensor,
        x_id: torch.Tensor,
        nbr_idx: torch.Tensor,
        w_prop: torch.Tensor,
    ):
        if self.ablation == "low_only":
            z0, al = self.encode(x_lp, x_hp, x_id)
            z_nbr = knn_prop(z0, nbr_idx, w_prop)
            z = 0.55 * z0 + 0.45 * z_nbr
            channels = None
        elif self.ablation == "high_only":
            z0, al = self.encode(x_lp, x_hp, x_id)
            z = z0
            z_nbr = z0.detach()
            channels = None
        elif self.ablation == "no_high":
            hl = F.elu(self.enc_low(x_lp))
            hi = F.elu(self.enc_id(F.dropout(x_id, p=0.35, training=self.training)))
            hh = torch.zeros_like(hl)
            h, al = self._gate_and_mix(hl, hh, hi)
            z0 = self.proj_z(h)
            z_nbr = knn_prop(z0, nbr_idx, w_prop)
            z = 0.55 * z0 + 0.45 * z_nbr
            channels = (hl, hh, hi)
        else:
            hl, hh, hi = self.encode_channels(
                x_lp,
                x_hp,
                F.dropout(x_id, p=0.35, training=self.training),
            )
            h, al = self._gate_and_mix(hl, hh, hi)
            z0 = self.proj_z(h)
            z_nbr = knn_prop(z0, nbr_idx, w_prop)
            z = 0.55 * z0 + 0.45 * z_nbr
            channels = (hl, hh, hi)

        z_n = F.normalize(z, p=2, dim=-1)
        ctx_n = F.normalize(z_nbr.detach(), p=2, dim=-1)
        pos_l = (ctx_n * z_n).sum(dim=-1) * 4.0
        rec = self.dec(z)
        return z, z_nbr, rec, pos_l, al, channels


def _compute_pair_roughness_weights(
    w_pair: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize off-diagonal roughness weights with proportional row-sum capping.

    Preserves the exact identity ``w_pair_sum == w_pair_norm.sum(dim=1)`` so
    ``_local_weighted_roughness`` matches the pairwise quadratic form to floating-point
    precision even when degenerate/clustered rows would otherwise exceed the row-sum cap.
    """
    aff_sum = w_pair.sum(dim=1)
    raw_med = aff_sum.median()
    if float(raw_med.item()) >= 0.01:
        # Strict no-op on standard k=8/k=10 datasets where raw_med ~ 0.3-0.8
        med_aff = raw_med + 1e-6
    else:
        # Guard degenerate sparse/k=1 regimes where median affinity collapses near 0
        pos_aff = aff_sum[aff_sum > 0]
        if pos_aff.numel() > 0:
            med_aff = torch.clamp(pos_aff.median(), min=0.05) + 1e-6
        else:
            med_aff = torch.tensor(1.0, device=w_pair.device, dtype=w_pair.dtype)
    w_pair_norm = torch.clamp(w_pair / med_aff, max=20.0)
    raw_row_sum = w_pair_norm.sum(dim=1)
    row_scale = torch.clamp(20.0 / (raw_row_sum + 1e-8), max=1.0)
    w_pair_norm = w_pair_norm * row_scale.unsqueeze(1)
    w_pair_sum = w_pair_norm.sum(dim=1)
    aff_norm = torch.clamp(w_pair_sum, max=1.5)
    return w_pair_norm, w_pair_sum, aff_norm


def train_sparse_spatune(
    pcs: np.ndarray,
    xy: np.ndarray,
    k: int = 10,
    hid_dim: int = 128,
    lat_dim: int = 36,
    epochs: int = 200,
    lr: float = 2.0e-3,
    ablation: str | None = None,
    ablation_mode: str | None = None,
    sections: np.ndarray | None = None,
    observation_ids: np.ndarray | None = None,
    device: torch.device | str = "auto",
    seed: int = 0,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Train the sparse dual-graph SpaTune model on CUDA, MPS, or CPU.

    Supports ``"full"`` (or ``None``), strictly controlled single-factor ablations
    (``"fixed_gate"``, ``"no_high"``, ``"no_pruned_graph"``, ``"no_align_loss"``), and
    standalone single-frequency ablations (``"low_only"``, ``"high_only"``).
    """
    mode = _normalize_sparse_ablation(ablation=ablation, ablation_mode=ablation_mode)

    t0 = time.monotonic()
    if isinstance(device, str):
        if device == "auto":
            if torch.cuda.is_available():
                dev = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                dev = torch.device("mps")
            else:
                dev = torch.device("cpu")
        else:
            dev = torch.device(device)
    else:
        dev = device

    pcs_arr = np.asarray(pcs, dtype=np.float32)
    if pcs_arr.size == 0 or float(np.max(np.abs(pcs_arr))) == 0.0:
        raise ValueError("Input expression matrix contains all zeros")
    scale = float(np.std(pcs_arr[:, 0]) + 1e-8)
    pcs_scale = (pcs_arr / scale).astype(np.float32)

    nbr_idx, w_full, w_prun = build_dual_spatial_graphs(
        xy, pcs_scale, k=k, sections=sections, observation_ids=observation_ids
    )
    n_obs = pcs_scale.shape[0]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    xt = torch.from_numpy(pcs_scale).to(dev)
    ni = torch.from_numpy(nbr_idx).to(dev)
    wf = torch.from_numpy(w_full).to(dev)
    wp = torch.from_numpy(w_prun).to(dev)

    with torch.no_grad():
        # Unpruned low-pass and complementary high-pass channels on full spatial neighborhood wf
        x_lp1_f = knn_prop(xt, ni, wf)
        x_lp2_f = knn_prop(x_lp1_f, ni, wf)
        x_lp_raw = 0.50 * x_lp2_f + 0.50 * x_lp1_f
        x_hp_raw = xt - x_lp1_f

        # Normalize input channels to equal global RMS so all three channels compete on equal scale
        rms_xt = xt.pow(2).mean().sqrt() + 1e-6
        x_lp = x_lp_raw * (rms_xt / (x_lp_raw.pow(2).mean().sqrt() + 1e-6))
        x_hp = x_hp_raw * (rms_xt / (x_hp_raw.pow(2).mean().sqrt() + 1e-6))

        # Local off-diagonal neighbor affinity (boundary-pruned wp unless mode == "no_pruned_graph")
        ni_off = ni[:, 1:]
        if mode == "no_pruned_graph":
            w_pair = wf[:, 1:]
        else:
            w_ratio = (wp[:, 1:] / (wp[:, 0:1] + 1e-8)) * (wf[:, 0:1] / (wf[:, 1:] + 1e-8))
            w_pair = wf[:, 1:] * torch.clamp(w_ratio, 0.0, 1.0)

        w_pair_norm, w_pair_sum, aff_norm = _compute_pair_roughness_weights(w_pair)

    w_prop = wf if mode in ("low_only", "no_pruned_graph") else wp
    net = SparseSpaTuneNet(pcs_scale.shape[1], hid_dim, lat_dim, ablation=mode).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    ones = torch.ones(n_obs, device=dev)
    losses: list[float] = []

    net.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        z, z_nbr, rec, pos_l, al, channels = net(x_lp, x_hp, xt, ni, w_prop)
        loss_rec = F.mse_loss(rec, xt)

        if mode in (None, "no_pruned_graph", "no_align_loss") and channels is not None:
            hl, hh, hi = channels
            zl = net.proj_z(hl)
            zh = net.proj_z(hh)
            zi = net.proj_z(hi)

            err_l = (net.dec(zl) - xt).pow(2).mean(dim=-1)
            err_h = (net.dec(zh) - xt).pow(2).mean(dim=-1)
            err_i = (net.dec(zi) - xt).pow(2).mean(dim=-1)

            rough_l = _local_weighted_roughness(zl, ni_off, w_pair_norm, w_pair_sum)
            rough_h = _local_weighted_roughness(zh, ni_off, w_pair_norm, w_pair_sum)
            rough_i = _local_weighted_roughness(zi, ni_off, w_pair_norm, w_pair_sum)

            cost_channels = torch.stack(
                [
                    err_l + 1.5 * rough_l,
                    err_h + 1.5 * rough_h,
                    err_i + 1.5 * rough_i,
                ],
                dim=-1,
            )
            ent = (al * torch.log(torch.clamp(al, min=1e-6))).sum(dim=-1).mean()
            loss_moe = (al * cost_channels).sum(dim=-1).mean() + 0.15 * ent
            rough_z = _local_weighted_roughness(z, ni_off, w_pair_norm, w_pair_sum).mean()
            if mode == "no_align_loss":
                loss = 10.0 * loss_rec + 3.0 * loss_moe + 0.5 * rough_z
            else:
                # Stop-gradient boundary-gated neighborhood cosine alignment (stabilized by 10*loss_rec + 3*loss_moe)
                loss_align = (
                    aff_norm * F.binary_cross_entropy_with_logits(pos_l, ones, reduction="none")
                ).mean()
                loss = 10.0 * loss_rec + 3.0 * loss_moe + 0.5 * rough_z + 0.30 * loss_align
        elif mode == "fixed_gate":
            rough_z = _local_weighted_roughness(z, ni_off, w_pair_norm, w_pair_sum).mean()
            loss_align = (
                aff_norm * F.binary_cross_entropy_with_logits(pos_l, ones, reduction="none")
            ).mean()
            loss = 10.0 * loss_rec + 0.5 * rough_z + 0.30 * loss_align
        elif mode == "no_high" and channels is not None:
            hl, _, hi = channels
            zl = net.proj_z(hl)
            zi = net.proj_z(hi)

            err_l = (net.dec(zl) - xt).pow(2).mean(dim=-1)
            err_i = (net.dec(zi) - xt).pow(2).mean(dim=-1)
            rough_l = _local_weighted_roughness(zl, ni_off, w_pair_norm, w_pair_sum)
            rough_i = _local_weighted_roughness(zi, ni_off, w_pair_norm, w_pair_sum)

            al_2 = torch.stack([al[:, 0], al[:, 2]], dim=-1)
            cost_2 = torch.stack([err_l + 1.5 * rough_l, err_i + 1.5 * rough_i], dim=-1)
            ent = (al_2 * torch.log(torch.clamp(al_2, min=1e-6))).sum(dim=-1).mean()
            loss_moe = (al_2 * cost_2).sum(dim=-1).mean() + 0.15 * ent
            rough_z = _local_weighted_roughness(z, ni_off, w_pair_norm, w_pair_sum).mean()
            loss_align = (
                aff_norm * F.binary_cross_entropy_with_logits(pos_l, ones, reduction="none")
            ).mean()
            loss = 10.0 * loss_rec + 3.0 * loss_moe + 0.5 * rough_z + 0.30 * loss_align
        elif mode == "low_only":
            loss = 10.0 * loss_rec + 0.35 * F.mse_loss(z, z_nbr.detach())
        else:
            # high_only: pure high-pass channel reconstruction without low-pass smoothing
            loss = 10.0 * loss_rec

        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if verbose and (ep == 1 or ep % 50 == 0 or ep == epochs):
            print(f"[SpaTune-Sparse] Epoch {ep:4d}/{epochs} | loss={losses[-1]:.5f}")

    net.eval()
    with torch.no_grad():
        z0, al_out = net.encode(x_lp, x_hp, xt)
        if mode == "high_only":
            z_emb_t = z0
            rec_in = z0
        elif mode == "low_only":
            z_g = knn_prop(z0, ni, wf)
            z_emb_t = 0.65 * knn_prop(z_g, ni, wf) + 0.35 * z_g
            rec_in = 0.55 * z0 + 0.45 * z_g
        elif mode == "fixed_gate":
            z1 = knn_prop(z0, ni, wp)
            z2 = knn_prop(z1, ni, wp)
            z_emb_t = 0.5 * z2 + 0.5 * z0
            rec_in = 0.55 * z0 + 0.45 * z1
        elif mode == "no_high":
            z1 = knn_prop(z0, ni, wp)
            z2 = knn_prop(z1, ni, wp)
            # Symmetric 2-channel dynamic readout gate between low-pass and identity channels
            beta = torch.sigmoid(8.0 * (al_out[:, 0:1] - al_out[:, 2:3]))
            z_emb_t = beta * z2 + (1.0 - beta) * z0
            rec_in = 0.55 * z0 + 0.45 * z1
        else:
            # "full" (None), "no_pruned_graph" (w_prop == wf), and "no_align_loss" (w_prop == wp)
            z1 = knn_prop(z0, ni, w_prop)
            z2 = knn_prop(z1, ni, w_prop)
            beta = torch.sigmoid(8.0 * (al_out[:, 0:1] - al_out[:, 1:2]))
            z_emb_t = beta * z2 + (1.0 - beta) * z0
            rec_in = 0.55 * z0 + 0.45 * z1

        z_emb = z_emb_t.detach().cpu().numpy().astype(np.float32)
        rec_pcs = (net.dec(rec_in).detach().cpu().numpy() * scale).astype(np.float32)
        al_np = al_out.detach().cpu().numpy().astype(np.float32)

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if verbose:
        print(f"[SpaTune-Sparse] Finished in {time.monotonic() - t0:.1f}s ({dev})")
    return z_emb, al_np, rec_pcs, losses
