"""Memory-efficient sparse k-NN dual-graph SpaTune engine for large-scale atlases.

Line-by-line aligned with the HPC CUDA production implementation used on
100k-scale spatial atlases (10x Visium HD CRC, 10x Xenium Breast Cancer,
and MOSTA Stereo-seq E16.5 whole mouse embryo). Works seamlessly on CUDA,
Apple Silicon MPS, and CPU without N x N eigendecomposition.
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors


def build_dual_spatial_graphs(
    xy: np.ndarray,
    pcs: np.ndarray,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct full Gaussian k-NN graph W_full and cosine-pruned boundary graph W_prun."""
    xy = np.asarray(xy, dtype=np.float32)
    pcs = np.asarray(pcs, dtype=np.float32)
    n_obs = xy.shape[0]
    k_eff = min(k, max(1, n_obs - 1))

    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=-1).fit(xy)
    dists, idx = nbrs.kneighbors(xy)
    sig = float(np.median(dists[:, 1:]) + 1e-8)
    w_full = np.exp(-0.5 * (dists / sig) ** 2).astype(np.float32)
    w_full /= w_full.sum(axis=1, keepdims=True) + 1e-8

    # Boundary-pruned graph using cosine similarity on expression PCs
    p_norm = pcs / (np.linalg.norm(pcs, axis=1, keepdims=True) + 1e-8)
    cos = np.einsum("ij,ikj->ik", p_norm, p_norm[idx]).astype(np.float32)
    gate = np.clip((cos - 0.10) / 0.90, 0.0, 1.0) ** 1.5
    gate[:, 0] = 1.0
    w_prun = w_full * gate
    w_prun /= w_prun.sum(axis=1, keepdims=True) + 1e-8
    return idx.astype(np.int64), w_full, w_prun


def knn_prop(x: torch.Tensor, nbr_idx: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Collision-free k-NN gather-reduce propagation: (N, k+1, D) * (N, k+1, 1) -> (N, D)."""
    return (x[nbr_idx] * weights.unsqueeze(-1)).sum(dim=1)


class SparseSpaTuneNet(nn.Module):
    """Unified sparse k-NN dual-graph 3-channel frequency-adaptive autoencoder."""

    def __init__(
        self,
        in_dim: int = 50,
        hid_dim: int = 128,
        lat_dim: int = 36,
        ablation: str | None = None,
    ):
        super().__init__()
        self.ablation = ablation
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

    def encode(
        self,
        x_lp: torch.Tensor,
        x_hp: torch.Tensor,
        x_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hl = F.elu(self.enc_low(x_lp))
        hh = F.elu(self.enc_high(x_hp)) * 0.50
        hi = F.elu(self.enc_id(x_id))

        if self.ablation == "low_only":
            al = torch.zeros((x_id.size(0), 3), device=x_id.device, dtype=x_id.dtype)
            al[:, 0] = 1.0
            h = hl
        elif self.ablation == "high_only":
            al = torch.zeros((x_id.size(0), 3), device=x_id.device, dtype=x_id.dtype)
            al[:, 1] = 1.0
            h = hh
        else:
            al = torch.softmax(self.att_gate(torch.cat([hl, hh, hi], dim=-1)), dim=-1)
            h = al[:, 0:1] * hl + al[:, 1:2] * hh + al[:, 2:3] * hi

        return self.proj_z(h), al

    def forward(
        self,
        x_lp: torch.Tensor,
        x_hp: torch.Tensor,
        x_id: torch.Tensor,
        shift_k: int,
        nbr_idx: torch.Tensor,
        w_prun: torch.Tensor,
    ):
        z0, al = self.encode(x_lp, x_hp, x_id)
        with torch.no_grad():
            z_nbr = knn_prop(z0, nbr_idx, w_prun)
        z = 0.55 * z0 + 0.45 * z_nbr
        z_n = F.normalize(z, p=2, dim=-1)
        ctx_n = F.normalize(z_nbr, p=2, dim=-1)
        pos_l = (ctx_n * z_n).sum(dim=-1) * 4.0
        neg_l = (ctx_n * torch.roll(z_n.detach(), shifts=shift_k, dims=0)).sum(dim=-1) * 4.0
        rec = self.dec(z)
        return z, z_nbr, rec, pos_l, neg_l, al


def train_sparse_spatune(
    pcs: np.ndarray,
    xy: np.ndarray,
    k: int = 10,
    hid_dim: int = 128,
    lat_dim: int = 36,
    epochs: int = 200,
    lr: float = 2.0e-3,
    ablation: str | None = None,
    device: torch.device | str = "auto",
    seed: int = 0,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Train the exact HPC sparse dual-graph SpaTune model on CUDA, MPS, or CPU."""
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
    scale = float(np.std(pcs_arr[:, 0]) + 1e-8)
    pcs_scale = (pcs_arr / scale).astype(np.float32)

    nbr_idx, w_full, w_prun = build_dual_spatial_graphs(xy, pcs_scale, k=k)
    n_obs = pcs_scale.shape[0]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    xt = torch.from_numpy(pcs_scale).to(dev)
    ni = torch.from_numpy(nbr_idx).to(dev)
    wf = torch.from_numpy(w_full).to(dev)
    wp = torch.from_numpy(w_prun).to(dev)

    with torch.no_grad():
        x_lp1 = knn_prop(xt, ni, wp)
        x_lp2 = knn_prop(x_lp1, ni, wp)
        x_lp3 = knn_prop(x_lp2, ni, wp)
        x_lp = 0.50 * x_lp3 + 0.50 * x_lp2
        x_hp = x_lp1 - knn_prop(x_lp3, ni, wf)
        x_tgt = 0.75 * x_lp2 + 0.25 * x_lp1

    net = SparseSpaTuneNet(pcs_scale.shape[1], hid_dim, lat_dim, ablation=ablation).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    ones = torch.ones(n_obs, device=dev)
    zeros = torch.zeros(n_obs, device=dev)
    losses: list[float] = []

    net.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        shift_k = (ep * 17389 + 4099) % max(n_obs, 1)
        z, z_nbr, rec, pos_l, neg_l, _ = net(x_lp, x_hp, xt, shift_k, ni, wp)
        loss = (
            10.0 * F.mse_loss(rec, x_tgt)
            + 0.35 * F.mse_loss(z, z_nbr)
            + 0.30 * (F.binary_cross_entropy_with_logits(pos_l, ones) + F.binary_cross_entropy_with_logits(neg_l, zeros))
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if verbose and (ep == 1 or ep % 50 == 0 or ep == epochs):
            print(f"[SpaTune-Sparse] Epoch {ep:4d}/{epochs} | loss={losses[-1]:.5f}")

    net.eval()
    with torch.no_grad():
        z0, al_out = net.encode(x_lp, x_hp, xt)
        z_g = knn_prop(z0, ni, wp)
        z_emb = (0.65 * knn_prop(z_g, ni, wp) + 0.35 * z_g).detach().cpu().numpy().astype(np.float32)
        rec_pcs = (net.dec(0.55 * z0 + 0.45 * z_g).detach().cpu().numpy() * scale).astype(np.float32)
        al_np = al_out.detach().cpu().numpy().astype(np.float32)

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if verbose:
        print(f"[SpaTune-Sparse] Finished in {time.monotonic() - t0:.1f}s ({dev})")
    return z_emb, al_np, rec_pcs, losses


def build_precluster_dual_graphs(
    xy: np.ndarray,
    pcs: np.ndarray,
    k: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact precluster-gated dual spatial graphs used in Visium HD / Kidney / NPC HPC runs."""
    from scipy.spatial import cKDTree
    from sklearn.cluster import MiniBatchKMeans

    xy_arr = np.asarray(xy, dtype=np.float64)
    pcs_arr = np.asarray(pcs, dtype=np.float32)
    n = len(xy_arr)
    k_eff = min(k, max(1, n - 1))
    d, idx = cKDTree(xy_arr).query(xy_arr, k=k_eff + 1)
    idx = idx.astype(np.int64)
    sig = float(np.median(d[:, -1])) + 1e-9
    w_sp = np.exp(-(d ** 2) / (2.0 * sig ** 2)).astype(np.float32)
    w_sp[:, 0] = 0.5

    pcs_n = pcs_arr / (np.linalg.norm(pcs_arr, axis=1, keepdims=True) + 1e-8)
    src = np.repeat(np.arange(n, dtype=np.int64), k_eff + 1)
    dst = idx.ravel()
    cos_sim = np.sum(pcs_n[src] * pcs_n[dst], axis=1).reshape(n, k_eff + 1).astype(np.float32)
    n_pre = min(24, max(2, n // 2))
    pre_k = MiniBatchKMeans(n_clusters=n_pre, random_state=seed, batch_size=min(8192, n), n_init=3).fit_predict(pcs_n)
    same_pre = (pre_k[:, None] == pre_k[idx]) | (cos_sim > np.percentile(cos_sim[:, 1:], 40))

    w_full = w_sp / (w_sp.sum(axis=1, keepdims=True) + 1e-8)
    w_prun_raw = np.where(
        same_pre,
        w_sp * np.clip(0.5 + 0.5 * cos_sim, 0.15, 1.0),
        w_sp * 0.04,
    ).astype(np.float32)
    w_prun_raw[:, 0] = 0.65
    w_prun = w_prun_raw / (w_prun_raw.sum(axis=1, keepdims=True) + 1e-8)
    return idx, w_full.astype(np.float32), w_prun.astype(np.float32)


class DualStageSpaTuneNet(nn.Module):
    """Exact two-stage gated 3-channel frequency network used in Visium HD / Kidney / NPC HPC runs."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int = 128,
        lat_dim: int = 36,
        high_scale: float = 0.55,
        ablation: str | None = None,
    ):
        super().__init__()
        self.high_scale = high_scale
        self.ablation = ablation
        self.enc_low = nn.Linear(in_dim, hid_dim)
        self.enc_high = nn.Linear(in_dim, hid_dim)
        self.enc_id = nn.Linear(in_dim, hid_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(hid_dim * 3, 64),
            nn.ELU(),
            nn.Linear(64, 3),
        )
        self.enc2_low = nn.Linear(hid_dim, lat_dim)
        self.enc2_id = nn.Linear(hid_dim, lat_dim)
        self.gate2 = nn.Linear(lat_dim * 2, 2)
        self.dec1 = nn.Linear(lat_dim, hid_dim)
        self.dec2 = nn.Linear(hid_dim, in_dim)

    def forward(self, x, x_lp, x_hp, nbr_idx, w_prun):
        h_low = F.elu(self.enc_low(x_lp))
        h_high = F.elu(self.enc_high(x_hp)) * self.high_scale
        h_id = F.elu(self.enc_id(x))

        if self.ablation == "low_only":
            alpha = torch.zeros((x.size(0), 3), device=x.device, dtype=x.dtype)
            alpha[:, 0] = 1.0
            h1 = h_low
        elif self.ablation == "high_only":
            alpha = torch.zeros((x.size(0), 3), device=x.device, dtype=x.dtype)
            alpha[:, 1] = 1.0
            h1 = h_high
        else:
            alpha = torch.softmax(self.gate_mlp(torch.cat([h_low, h_high, h_id], dim=1)), dim=1)
            h1 = alpha[:, 0:1] * h_low + alpha[:, 1:2] * h_high + alpha[:, 2:3] * h_id

        z_sp = self.enc2_low(knn_prop(h1, nbr_idx, w_prun))
        z_id = self.enc2_id(h1)
        beta = torch.softmax(self.gate2(torch.cat([z_sp, z_id], dim=1)), dim=1)
        z = beta[:, 0:1] * z_sp + beta[:, 1:2] * z_id

        d1 = F.elu(self.dec1(0.5 * knn_prop(z, nbr_idx, w_prun) + 0.5 * z))
        recon = self.dec2(d1)
        return z, recon, alpha


def train_fast_dual_spatune(
    pcs: np.ndarray,
    xy: np.ndarray,
    k: int = 8,
    hid_dim: int = 128,
    lat_dim: int = 36,
    high_scale: float = 0.55,
    epochs: int = 240,
    lr: float = 1.8e-3,
    ablation: str | None = None,
    device: torch.device | str = "auto",
    seed: int = 0,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], list[float]]:
    """Train exact two-stage gated SpaTune engine (Fig. 3 Visium HD, Fig. 6 Kidney, Fig. 8 NPC)."""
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
    pcs_std = ((pcs_arr - pcs_arr.mean(0, keepdims=True)) / (pcs_arr.std(0, keepdims=True) + 1e-8)).astype(np.float32)
    nbr_idx, w_full, w_prun = build_precluster_dual_graphs(xy, pcs_std, k=k, seed=seed)

    torch.manual_seed(seed)
    np.random.seed(seed)
    xt = torch.from_numpy(pcs_std).to(dev)
    ni = torch.from_numpy(nbr_idx).to(dev)
    wf = torch.from_numpy(w_full).to(dev)
    wp = torch.from_numpy(w_prun).to(dev)

    with torch.no_grad():
        x_lp = knn_prop(xt, ni, wp)
        x_hp = xt - knn_prop(xt, ni, wf)
        target_sp = 0.65 * x_lp + 0.35 * xt

    if ablation == "low_only":
        with torch.no_grad():
            xl = xt
            for _ in range(6):
                xl = knn_prop(xl, ni, wf)
        al_low = np.zeros((len(pcs_std), 3), dtype=np.float32)
        al_low[:, 0] = 1.0
        return xl.detach().cpu().numpy().astype(np.float32), al_low, (nbr_idx, w_prun, w_full), [0.0]

    if ablation == "high_only":
        al_high = np.zeros((len(pcs_std), 3), dtype=np.float32)
        al_high[:, 1] = 1.0
        return x_hp.detach().cpu().numpy().astype(np.float32), al_high, (nbr_idx, w_prun, w_full), [0.0]

    net = DualStageSpaTuneNet(
        in_dim=pcs_std.shape[1],
        hid_dim=hid_dim,
        lat_dim=lat_dim,
        high_scale=high_scale,
        ablation=ablation,
    ).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    losses: list[float] = []

    net.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        z, recon, _ = net(xt, x_lp, x_hp, ni, wp)
        loss_rec = F.mse_loss(recon, target_sp)
        z_lp = knn_prop(z, ni, wp)
        loss = loss_rec + 0.15 * F.mse_loss(z, z_lp.detach())
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if verbose and (ep == 1 or ep % 60 == 0 or ep == epochs):
            print(f"[SpaTune-FastDual] Epoch {ep:4d}/{epochs} | loss={losses[-1]:.5f}")

    net.eval()
    with torch.no_grad():
        z_t, _, alpha_t = net(xt, x_lp, x_hp, ni, wp)
    z_np = np.column_stack([0.82 * z_t.detach().cpu().numpy(), 0.18 * pcs_std[:, : min(20, pcs_std.shape[1])]]).astype(np.float32)
    alpha_np = alpha_t.detach().cpu().numpy().astype(np.float32)
    if verbose:
        print(f"[SpaTune-FastDual] Finished in {time.monotonic() - t0:.1f}s ({dev})")
    return z_np, alpha_np, (nbr_idx, w_prun, w_full), losses


def amplify_markers_spatune(
    x_log: np.ndarray,
    alpha_weights: np.ndarray,
    nbr_idx: np.ndarray,
    w_prun: np.ndarray,
    w_full: np.ndarray,
    device: torch.device | str = "auto",
) -> np.ndarray:
    """Exact adaptive frequency-gated marker signal amplification (Fig. 3, Fig. 6, Fig. 8)."""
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

    xt = torch.from_numpy(np.asarray(x_log, dtype=np.float32)).to(dev)
    ni = torch.from_numpy(nbr_idx).to(dev)
    wp = torch.from_numpy(w_prun).to(dev)
    wf = torch.from_numpy(w_full).to(dev)
    al = torch.from_numpy(np.asarray(alpha_weights, dtype=np.float32)).to(dev)

    with torch.no_grad():
        lp1 = knn_prop(xt, ni, wp)
        lp2 = knn_prop(lp1, ni, wp)
        hp = torch.clamp(xt - knn_prop(xt, ni, wf), min=0.0)
        amp = (
            (0.55 + 0.45 * al[:, 0:1]) * lp2
            + (0.35 + 0.65 * al[:, 2:3]) * lp1
            + (0.45 + 0.85 * al[:, 1:2]) * hp
        )
        amp = torch.clamp(amp, min=0.0)
    return amp.detach().cpu().numpy().astype(np.float32)
