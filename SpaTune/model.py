"""Dual-graph GATv2 autoencoder with multi-frequency channel attention (Methods 4.4–4.6)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

try:
    from torch_geometric.nn import GATv2Conv as _PyGGATv2Conv
except ImportError:
    _PyGGATv2Conv = None


def build_low_high_operators(adj_full: sparse.csr_matrix, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build row-normalized low-pass A_low = D_hat^{-1} A_hat and high-pass A_high = I - A_low."""
    n = adj_full.shape[0]
    a_hat = (adj_full + sparse.eye(n, format="csr", dtype=np.float32)).tocsr()
    deg = np.asarray(a_hat.sum(axis=1)).ravel()
    deg_inv = np.where(deg > 0, 1.0 / deg, 0.0).astype(np.float32)
    a_low = (sparse.diags(deg_inv) @ a_hat).tocoo()
    a_high = (sparse.eye(n, format="csr", dtype=np.float32) - a_low).tocoo()

    def to_sparse_tensor(mat: sparse.coo_matrix) -> torch.Tensor:
        idx = torch.tensor(np.vstack([mat.row, mat.col]), dtype=torch.long, device=device)
        val = torch.tensor(mat.data, dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(idx, val, size=mat.shape, device=device).coalesce()

    return to_sparse_tensor(a_low), to_sparse_tensor(a_high)


def csr_to_edge_index(adj: sparse.csr_matrix, device: torch.device) -> torch.Tensor:
    """Convert CSR adjacency matrix with self-loops to PyG edge_index [2, E]."""
    n = adj.shape[0]
    a_self = (adj + sparse.eye(n, format="csr", dtype=np.float32)).tocoo()
    edge_index = np.vstack([a_self.row, a_self.col]).astype(np.int64)
    return torch.from_numpy(edge_index).to(device)


class _PureTorchGATv2(nn.Module):
    """Pure-PyTorch multi-head GATv2 fallback when torch_geometric is unavailable."""

    def __init__(self, in_channels: int, out_channels: int, heads: int = 3, dropout: float = 0.2):
        super().__init__()
        self.heads = heads
        self.out_channels = out_channels
        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_r = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.dropout = dropout
        nn.init.xavier_uniform_(self.att)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        h_l = self.lin_l(x).view(n, self.heads, self.out_channels)
        h_r = self.lin_r(x).view(n, self.heads, self.out_channels)

        e = F.leaky_relu(h_l[dst] + h_r[src], negative_slope=0.2)
        logits = (e * self.att).sum(dim=-1)  # [E, Q]

        # Numerically stable segment softmax over dst
        max_per_dst = torch.full((n, self.heads), -1e9, device=x.device, dtype=x.dtype)
        max_per_dst.scatter_reduce_(0, dst.unsqueeze(-1).expand_as(logits), logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(logits - max_per_dst[dst])
        denom = torch.zeros((n, self.heads), device=x.device, dtype=x.dtype)
        denom.index_add_(0, dst, exp_logits)
        alpha = exp_logits / (denom[dst] + 1e-12)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        msg = h_r[src] * alpha.unsqueeze(-1)
        out = torch.zeros((n, self.heads, self.out_channels), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, msg)
        return out.mean(dim=1) + self.bias


def make_gatv2(in_dim: int, out_dim: int, heads: int = 3, dropout: float = 0.2) -> nn.Module:
    if _PyGGATv2Conv is not None:
        return _PyGGATv2Conv(
            in_dim,
            out_dim,
            heads=heads,
            concat=False,
            dropout=dropout,
            add_self_loops=False,
            bias=True,
        )
    return _PureTorchGATv2(in_dim, out_dim, heads=heads, dropout=dropout)


class MultiFrequencyChannelAttention(nn.Module):
    """Three-channel spatial frequency filtering and channel attention (Methods Section 4.5)."""

    def __init__(self, in_dim: int, latent_dim: int = 30, temperature: float = 3.0, ablation: str | None = None):
        super().__init__()
        self.temperature = temperature
        self.ablation = ablation  # None, "low_only", or "high_only"
        self.w_low = nn.Linear(in_dim, latent_dim, bias=False)
        self.w_high = nn.Linear(in_dim, latent_dim, bias=False)
        self.w_id = nn.Linear(in_dim, latent_dim, bias=False)

        self.score_low = nn.Linear(latent_dim, 1, bias=False)
        self.score_high = nn.Linear(latent_dim, 1, bias=False)
        self.score_id = nn.Linear(latent_dim, 1, bias=False)
        self.w_att = nn.Linear(3, 3, bias=False)
        self.w_res = nn.Linear(latent_dim, latent_dim, bias=False)
        nn.init.eye_(self.w_res.weight)
        with torch.no_grad():
            self.w_res.weight.mul_(0.5)

    def forward(
        self,
        u_mat: torch.Tensor,
        a_low: torch.Tensor,
        a_high: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_lp = torch.sparse.mm(a_low, torch.sparse.mm(a_low, u_mat))
        f_low = self.w_low(u_lp)
        f_high = self.w_high(torch.sparse.mm(a_high, u_mat))
        f_id = self.w_id(u_mat)

        if self.ablation == "low_only":
            alpha = torch.zeros((u_mat.size(0), 3), device=u_mat.device, dtype=u_mat.dtype)
            alpha[:, 0] = 1.0
            f_freq = f_low
        elif self.ablation == "high_only":
            alpha = torch.zeros((u_mat.size(0), 3), device=u_mat.device, dtype=u_mat.dtype)
            alpha[:, 1] = 1.0
            f_freq = f_high
        else:
            s = torch.sigmoid(
                torch.cat([self.score_low(f_low), self.score_high(f_high), self.score_id(f_id)], dim=1)
            )
            alpha = F.softmax(self.w_att(s) / self.temperature, dim=1)
            f_freq = alpha[:, 0:1] * f_low + alpha[:, 1:2] * f_high + alpha[:, 2:3] * f_id

        return self.w_res(f_freq), alpha


class SpaTuneNet(nn.Module):
    """Symmetric dual-graph GATv2 autoencoder with multi-frequency channel attention (Methods 4.4–4.6)."""

    def __init__(
        self,
        n_genes: int,
        spectral_dim: int,
        pca_dim: int = 30,
        hidden_dim: int = 256,
        latent_dim: int = 30,
        heads: int = 3,
        dropout: float = 0.2,
        temperature: float = 3.0,
        ablation: str | None = None,
    ):
        super().__init__()
        self.enc_full = make_gatv2(spectral_dim, hidden_dim, heads=heads, dropout=dropout)
        self.enc_prun = make_gatv2(spectral_dim, hidden_dim, heads=heads, dropout=dropout)
        self.enc_proj = nn.Linear(hidden_dim * 2, latent_dim)

        self.freq_att = MultiFrequencyChannelAttention(
            in_dim=pca_dim,
            latent_dim=latent_dim,
            temperature=temperature,
            ablation=ablation,
        )

        self.dec_full = make_gatv2(latent_dim, hidden_dim, heads=heads, dropout=dropout)
        self.dec_prun = make_gatv2(latent_dim, hidden_dim, heads=heads, dropout=dropout)
        self.dec_proj = nn.Linear(hidden_dim * 2, spectral_dim)

        # Expression attention fusion layer (Methods Section 4.6)
        self.fusion_att = nn.Linear(n_genes * 2, 2, bias=False)

    def forward(
        self,
        y_spot: torch.Tensor,
        u_mat: torch.Tensor,
        edge_full: torch.Tensor,
        edge_prun: torch.Tensor,
        a_low: torch.Tensor,
        a_high: torch.Tensor,
        v_gene: torch.Tensor,
        x_lp: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_full = self.enc_full(y_spot, edge_full)
        h_prun = self.enc_prun(y_spot, edge_prun)
        z_graph = self.enc_proj(F.elu(torch.cat([h_full, h_prun], dim=1)))

        z_freq, alpha = self.freq_att(u_mat, a_low, a_high)
        if self.freq_att.ablation in ("low_only", "high_only"):
            z = z_freq
        else:
            z = torch.sparse.mm(a_low, z_graph) + z_freq

        dh_full = self.dec_full(z, edge_full)
        dh_prun = self.dec_prun(z, edge_prun)
        y_spot_hat = self.dec_proj(F.elu(torch.cat([dh_full, dh_prun], dim=1)))

        x_dec = F.relu(y_spot_hat @ v_gene.T)
        logits = F.leaky_relu(self.fusion_att(torch.cat([x_dec, x_lp], dim=1)), negative_slope=0.2)
        beta = F.softmax(logits, dim=1)
        x_hat = beta[:, 0:1] * x_dec + beta[:, 1:2] * x_lp

        return {
            "Z": z,
            "Y_spot_hat": y_spot_hat,
            "X_hat": x_hat,
            "alpha": alpha,
            "beta": beta,
        }
