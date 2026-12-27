"""Zero-start dual-graph bottleneck adapter using the ACM 3-channel frequency layer.

Line-by-line aligned with the frozen production training/model.py module.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from . import official_layers


def _sparse_coo(indices: torch.Tensor, values: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    try:
        return torch.sparse_coo_tensor(indices, values, size, check_invariants=False)
    except TypeError:
        return torch.sparse_coo_tensor(indices, values, size)


def spatial_channels(edge_index: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert PyG source/destination edges into row-normalized low-pass and high-pass operators."""
    indices = edge_index.flip(0)
    values = torch.ones(indices.shape[1], dtype=torch.float32, device=indices.device)
    adjacency = _sparse_coo(indices, values, (n, n)).coalesce()
    degree = torch.sparse.sum(adjacency, dim=1).to_dense()
    isolated = torch.where(degree == 0)[0]
    if len(isolated):
        fallback = _sparse_coo(
            torch.stack([isolated, isolated]),
            torch.ones(len(isolated), device=indices.device),
            (n, n),
        )
        adjacency = (adjacency + fallback).coalesce()
        degree = torch.sparse.sum(adjacency, dim=1).to_dense()
    low = _sparse_coo(
        adjacency.indices(),
        adjacency.values() / degree[adjacency.indices()[0]],
        (n, n),
    ).coalesce()
    diagonal = torch.arange(n, device=indices.device)
    identity = _sparse_coo(
        torch.stack([diagonal, diagonal]),
        torch.ones(n, device=indices.device),
        (n, n),
    ).coalesce()
    return low, (identity - low).coalesce()


class ACMInputGAT(nn.Module):
    """Inject unsmoothed multi-frequency expression features before the dual-graph decoder.

    When ``ablation`` is ``"low_only"`` or ``"high_only"``, the standalone single-frequency
    encoder channel is trained end-to-end through the shared dual-graph neural decoder without
    executing the dual-graph encoder (``conv1``, ``conv1_p``, ``conv2``) or boundary-pruned
    ``Z_graph`` / unsmoothed residual ``U`` shortcuts.
    """

    def __init__(
        self,
        original: nn.Module,
        features: torch.Tensor,
        adj_low: torch.Tensor,
        adj_high: torch.Tensor,
        latent_dim: int = 30,
        high_scale: float = 0.5,
        ablation: str | None = None,
    ):
        super().__init__()
        if ablation is not None and ablation not in ("low_only", "high_only"):
            raise ValueError(f"Unsupported ablation mode: {ablation!r}")
        self.original = original
        self.high_scale = float(high_scale)
        self.ablation = ablation
        assert 0.0 <= self.high_scale <= 1.0
        self.register_buffer("expression_features", features)
        self.register_buffer("adj_low", adj_low)
        self.register_buffer("adj_high", adj_high)

        self.channel = official_layers.GraphConvolution(
            features.shape[1], latent_dim, len(features), "acmsgc", dev=features.device
        )

        self.projection = nn.Linear(latent_dim, latent_dim, bias=False).to(features.device)
        if ablation in ("low_only", "high_only"):
            nn.init.eye_(self.projection.weight)
        else:
            nn.init.zeros_(self.projection.weight)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_index_cluster: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = self.original
        if self.ablation == "low_only":
            low_out = torch.spmm(self.adj_low, torch.mm(self.expression_features, self.channel.weight_low))
            self.channel.att_low = torch.ones((len(self.expression_features), 1), device=features.device)
            self.channel.att_high = torch.zeros_like(self.channel.att_low)
            self.channel.att_mlp = torch.zeros_like(self.channel.att_low)
            self.channel.last_channel_attention = torch.cat(
                [self.channel.att_low, self.channel.att_high, self.channel.att_mlp], dim=1
            ).detach()
            z = self.projection(low_out)
        elif self.ablation == "high_only":
            high_out = torch.spmm(self.adj_high, torch.mm(self.expression_features, self.channel.weight_high))
            self.channel.att_high = torch.ones((len(self.expression_features), 1), device=features.device)
            self.channel.att_low = torch.zeros_like(self.channel.att_high)
            self.channel.att_mlp = torch.zeros_like(self.channel.att_high)
            self.channel.last_channel_attention = torch.cat(
                [self.channel.att_low, self.channel.att_high, self.channel.att_mlp], dim=1
            ).detach()
            z = self.projection(high_out)
        else:
            h = F.elu(
                torch.cat(
                    [
                        b.conv1(features, edge_index),
                        b.conv1_p(features, edge_index_cluster),
                    ],
                    dim=1,
                )
            )
            z = b.conv2(h)
            extra = self.channel(self.expression_features, self.adj_low, self.adj_high, None)
            if self.high_scale != 1.0:
                high_output = torch.spmm(
                    self.adj_high,
                    torch.mm(self.expression_features, self.channel.weight_high),
                )
                extra = extra - 3.0 * (1.0 - self.high_scale) * self.channel.att_high * high_output
            z = z + self.projection(extra)

        h = F.elu(
            torch.cat(
                [
                    b.conv3(z, edge_index),
                    b.conv3_p(z, edge_index_cluster),
                ],
                dim=1,
            )
        )
        return z, b.conv4(h)

    def get_frequency_weights(self) -> torch.Tensor:
        """Return per-spot [att_low, att_high, att_mlp] tensor of shape (N, 3)."""
        if self.channel.last_channel_attention is not None:
            return self.channel.last_channel_attention
        return torch.cat(
            [self.channel.att_low, self.channel.att_high, self.channel.att_mlp],
            dim=1,
        )
