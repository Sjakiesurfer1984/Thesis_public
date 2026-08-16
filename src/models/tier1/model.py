"""Tier 1 model: two-layer GCN with a static Pearson correlation graph.

The simplest model in the experiment. A standard graph convolutional network
(Kipf & Welling, 2017) with two message-passing layers. Each layer:
  1. Aggregates neighbour features using the graph structure (GCNConv)
  2. Applies ReLU activation
  3. Applies dropout (training only)

The graph is the static Pearson correlation adjacency computed once from the
training window and frozen. This model has no memory, no time encoding, and
no attention. It sees each trading day independently.

Architecture: GCNConv(6->64) -> ReLU -> Dropout -> GCNConv(64->64) -> ReLU -> Dropout -> Linear(64->1)
~4,700 trainable parameters.

PyG's GCNConv applies symmetric normalisation (Kipf & Welling, 2017) by default
(normalize=True), so the adjacency matrix is degree-normalised automatically.
Self-loops are added by the StaticCorrelationStrategy so each node's own features
are always included in the neighbourhood aggregate.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv


class Tier1GCN(nn.Module):
    """Two-layer GCN for cross-sectional volatility prediction.

    Arguments
    ---------
    in_dim: Number of input features per stock. 6 per thesis spec.
    hidden_dim: Hidden layer dimension. 64.
    dropout: Dropout probability. 0.2 (fixed for Tier 1, not swept).
    """

    def __init__(self, in_dim: int = 6, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        # Layer 1: projects the 6 engineered features to 64-dim hidden space, aggregating
        # neighbour information through the graph structure
        self.conv1 = GCNConv(in_dim, hidden_dim)
        # Layer 2: a second round of neighbourhood aggregation in the 64-dim space
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        # Prediction head: maps each stock's 64-dim representation to a scalar
        # volatility prediction
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass for one trading day.

        Arguments
        ---------
        x: Feature matrix, shape (N, 6). One row per stock.
        edge_index: Graph connectivity, shape (2, E). From StaticCorrelationStrategy.

        Returns
        -------
        shape (N,). Predicted volatility per stock.
        """
        # Message passing layer 1: each stock's features are updated by
        # aggregating its neighbours' features through the graph
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Message passing layer 2: same operation on the updated features,
        # effectively a 2-hop neighbourhood aggregate
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Linear head: (N, 64) -> (N, 1) -> squeeze -> (N,)
        return F.softplus(self.head(x)).squeeze(-1)












