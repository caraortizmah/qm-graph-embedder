"""
The GATv2 layer of the embedding: the script's model, with its values taken from the settings.

The network is untrained (ADR 0003): its weights come from PyTorch's initialisation after the
seed. The edge-feature transforms of `forward` are kept exactly as in the script; their purpose
is pending question 4 of ADR 0001. The order in which parameters are created and random numbers
drawn is part of the reference and must not change.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from .settings import GatSettings

# Columns of the edge features read by the transforms (pending question 4 of ADR 0001):
# column 0 is the ETDAC value, columns 4 and 5 are the cross-feature flags.
ETDAC_COLUMN = 0
FLAG_COLUMNS = (4, 5)


class MyGAT(torch.nn.Module):
    """One GATv2Conv layer (heads concatenated, ReLU) after fixed transforms of the edge features."""

    def __init__(self, settings: GatSettings, node_features: int, edge_features: int) -> None:
        super().__init__()
        self.settings = settings
        self.conv = GATv2Conv(
            in_channels=node_features,
            out_channels=settings.out_channels,
            heads=settings.heads,
            edge_dim=edge_features,
            concat=True,
            add_self_loops=False,
            bias=settings.bias,
            negative_slope=settings.negative_slope,
            flow="target_to_source",
            dropout=settings.dropout,
            share_weights=False,
        )
        # Declared as parameters in the script; nothing trains them, so they act as fixed factors.
        self.feature_boosts = nn.Parameter(torch.tensor(list(settings.feature_boosts)))
        self.attention_temp_scale = nn.Parameter(torch.tensor(settings.attention_temp_scale))
        self.att_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        # Feature boosting: one factor per edge column
        scaled_edge_attr = edge_attr * self.feature_boosts.abs()

        # Interaction term: the ETDAC value added again on flagged edges
        flag_mask = (edge_attr[:, FLAG_COLUMNS[0]] > 0) | (edge_attr[:, FLAG_COLUMNS[1]] > 0)
        interaction_term = edge_attr[:, ETDAC_COLUMN] * flag_mask.float()
        scaled_edge_attr[:, ETDAC_COLUMN] += interaction_term * self.settings.interaction_scale

        # Temperature modulation: every column scaled by the boosted ETDAC value
        temp_modulation = 1.0 + self.attention_temp_scale.abs() * scaled_edge_attr[:, ETDAC_COLUMN].unsqueeze(1)
        scaled_edge_attr = scaled_edge_attr * temp_modulation

        # Small noise, only in training mode (pending question 1 of ADR 0001: the run never calls eval())
        if self.training:
            scaled_edge_attr = scaled_edge_attr + torch.randn_like(scaled_edge_attr) * self.settings.noise_std

        x, (edge_index, att_weights) = self.conv(x, edge_index, scaled_edge_attr, return_attention_weights=True)
        x = torch.relu(x)

        # Kept for the attention diagnostics of the run
        self.att_weights = att_weights
        return x
