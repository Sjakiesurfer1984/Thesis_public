"""Tier 4 model: multivariate Transformer baseline.

Exact spec from thesis Section 3.4.4. Standard Transformer encoder that
processes all N stocks simultaneously at each time step:

1. Input projection: 6 -> 64 (Linear)
2. Two Transformer encoder layers (4 heads, dim 64, FFN 128)
3. Shared linear prediction head: 64 -> 1

No graph. No memory. No positional encoding (stocks have no inherent order).
Each stock's output embedding from the final encoder layer is projected to
a scalar volatility prediction.

~66,900 params. Intentionally larger than Tier 3 (~45,700) by 47%. The H3
comparison is therefore conservative: a Tier 3 win implies the latent graph
+ TGN memory mechanism adds value despite a parameter DISADVANTAGE.

This is a STATELESS model: day 10 is independent of day 9. Multiple days
can be batched in a single forward pass. This is why Tier 4 trains much
faster per checkpoint than Tiers 2 and 3.
"""
from __future__ import annotations

import torch
from torch import nn


class Tier4Transformer(nn.Module):
    """Multivariate Transformer for cross-sectional volatility prediction.

    Arguments
    ---------
    in_dim: Features per stock. 6.
    d_model: Transformer model dimension. 64.
    num_heads: Attention heads. 4.
    num_layers: Encoder layers. 2.
    dim_feedforward: FFN hidden dimension. 128.
    dropout: Dropout rate.
    """

    def __init__(
        self,
        in_dim: int = 6,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process one trading day's feature matrix.

        Arguments
        ---------
        x: shape (N, in_dim). One row per stock, 6 features.

        Returns
        -------
        shape (N,). Predicted volatility per stock.
        """
        # Add batch dimension: (N, 6) -> (1, N, 64) -> encoder -> (1, N, 64) -> (N,)
        h = self.input_proj(x).unsqueeze(0)
        h = self.encoder(h)
        return self.head(h.squeeze(0)).squeeze(-1)




