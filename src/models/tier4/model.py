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
import torch.nn.functional as F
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
        h = self.input_proj(x).unsqueeze(0)
        h = self.encoder(h)
        return F.softplus(self.head(h.squeeze(0))).squeeze(-1)

    def forward_with_attention(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass that also returns per-layer cross-stock attention weights.

        Runs each TransformerEncoderLayer manually so that
        MultiheadAttention can be called with need_weights=True and
        average_attn_weights=False. The standard encoder.forward() discards
        weights for efficiency.

        Arguments
        ---------
        x: shape (N, in_dim).

        Returns
        -------
        predictions: shape (N,).
        layer_attn:  list of length num_layers. Each element is shape
                     (num_heads, N, N). layer_attn[0] is layer 1,
                     layer_attn[1] is layer 2. The (h, i, j) entry is
                     the attention weight from stock j to stock i for
                     head h in that layer.
        """
        # (N, in_dim) -> (1, N, d_model): batch dimension required by encoder.
        h = self.input_proj(x).unsqueeze(0)  # (1, N, d_model)

        layer_attn: list[torch.Tensor] = []

        for layer in self.encoder.layers:
            # Pre-norm variant check: standard PyTorch TransformerEncoderLayer
            # uses post-norm by default (norm_first=False).
            # Replicate TransformerEncoderLayer.forward() with need_weights=True.
            if layer.norm_first:
                # Pre-norm: apply norm before attention
                h_norm = layer.norm1(h)
                attn_out, weights = layer.self_attn(
                    h_norm, h_norm, h_norm,
                    need_weights=True,
                    average_attn_weights=False,
                )
                h = h + layer.dropout1(attn_out)
                h_norm = layer.norm2(h)
                h = h + layer.dropout2(layer._ff_block(h_norm))
            else:
                # Post-norm (default): attention then norm
                attn_out, weights = layer.self_attn(
                    h, h, h,
                    need_weights=True,
                    average_attn_weights=False,
                )
                h = layer.norm1(h + layer.dropout1(attn_out))
                h = layer.norm2(h + layer.dropout2(layer._ff_block(h)))

            # weights: (1, num_heads, N, N) -> (num_heads, N, N)
            layer_attn.append(weights.squeeze(0).detach())

        predictions = F.softplus(self.head(h.squeeze(0))).squeeze(-1)
        return predictions, layer_attn












