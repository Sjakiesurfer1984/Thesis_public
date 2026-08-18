"""Tier 3 model: latent graph inference TGN (the thesis contribution).

Exact spec from thesis Section 3.4.3. The key architectural difference from
Tier 2: attention is over ALL stocks from RAW FEATURES, not over graph
neighbours from memory. No external graph input needed.

~45,700 params (within 5% of Tier 2's ~47,800).

INSTRUMENTATION: forward_instrumented() returns a dict containing every
intermediate tensor produced during the forward pass. These are all tensors
that are computed anyway and normally thrown away after use. Exposing them
costs zero additional compute. The only cost is storing them, which happens
during the test evaluation phase only (740 days, ~600MB per seed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from src.common.modules.time_encoding import TimeEncoding
from src.common.modules.tgn_memory import TGNMemoryModule, MemoryUpdateInternals


@dataclass
class InstrumentedOutput:
    """Everything the model produces in one forward pass, for research archival.

    All tensors are detached from the computation graph (no gradients retained).
    This is the input to the expanded AttentionGraphWriter.
    """

    predictions: torch.Tensor  # (N,) scalar volatility per stock
    attention_weights: torch.Tensor  # (H, N, N) softmax attention (the inferred graph)
    attention_logits: (
        torch.Tensor
    )  # (H, N, N) pre-softmax pairwise compatibility scores
    attention_output: torch.Tensor  # (N, d_model) what the graph told each stock
    memory_before: (
        torch.Tensor
    )  # (N, d_model) memory state BEFORE this day's GRU update
    memory_after: torch.Tensor  # (N, d_model) memory state AFTER this day's GRU update
    update_gate: torch.Tensor  # (N, d_model) GRU update gate (forgetting rate)
    reset_gate: torch.Tensor  # (N, d_model) GRU reset gate
    input_features: (
        torch.Tensor
    )  # (N, in_dim) pass-through of the engineered features, for archival


class LatentGraphAttention(nn.Module):
    """Multi-head self-attention over the current six-dimensional engineered
    feature representation, not over raw OHLCV. The attention score matrix
    IS the inferred latent graph: continuous, asymmetric, recomputed per timestep.

    INSTRUMENTATION: when return_logits=True, also returns the pre-softmax
    QK^T/sqrt(dk) scores. These contain magnitude information that softmax
    destroys. A score of 15.0 vs 2.0 both become relative weights after
    softmax. Their absolute magnitude indicates nothing: softmax is
    invariant to adding a constant across a row, so a large logit is not a
    confident edge. They are pairwise compatibility scores and nothing more.
    """

    def __init__(
        self,
        in_dim: int = 6,
        d_model: int = 64,
        num_heads: int = 4,
        head_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = math.sqrt(head_dim)
        self.W_Q = nn.Linear(in_dim, num_heads * head_dim, bias=False)
        self.W_K = nn.Linear(in_dim, num_heads * head_dim, bias=False)
        self.W_V = nn.Linear(in_dim, num_heads * head_dim, bias=False)
        self.W_O = nn.Linear(num_heads * head_dim, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple:
        """Compute latent graph attention.

        Returns
        -------
        output: (N, d_model)
        attn_weights: (H, N, N) - only if return_attention or return_logits
        attn_logits: (H, N, N) - only if return_logits
        """
        N = x.shape[0]
        H, D = self.num_heads, self.head_dim

        Q = self.W_Q(x).view(N, H, D).permute(1, 0, 2)
        K = self.W_K(x).view(N, H, D).permute(1, 0, 2)
        V = self.W_V(x).view(N, H, D).permute(1, 0, 2)

        # Pre-softmax scores: QK^T / sqrt(d_k). Contains magnitude info.
        logits = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # (H, N, N)
        attn_weights = F.softmax(logits, dim=-1)  # (H, N, N)
        attn_dropped = self.attn_dropout(attn_weights)

        out = torch.bmm(attn_dropped, V)
        out = out.permute(1, 0, 2).contiguous().view(N, H * D)
        output = self.W_O(out)

        if return_logits:
            return output, attn_weights.detach(), logits.detach()
        if return_attention:
            return output, attn_weights.detach()
        return output


class Tier3LatentTGN(nn.Module):
    """Tier 3: latent graph inference TGN.

    Composes LatentGraphAttention + TGNMemoryModule + TimeEncoding.
    Three forward methods:
      - forward(): training, returns predictions only
      - forward_with_attention(): quick eval, returns predictions + attention
      - forward_instrumented(): full eval, returns InstrumentedOutput with
        every intermediate tensor for the research archive
    """

    def __init__(
        self,
        num_stocks: int,
        in_dim: int = 6,
        d_model: int = 64,
        num_heads: int = 4,
        time_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.in_dim = in_dim
        message_dim = d_model + d_model + time_dim  # 64 + 64 + 16 = 144

        self.latent_attention = LatentGraphAttention(
            in_dim=in_dim,
            d_model=d_model,
            num_heads=num_heads,
            head_dim=d_model // num_heads,
            dropout=dropout,
        )
        self.memory_module = TGNMemoryModule(
            num_stocks=num_stocks,
            memory_dim=d_model,
            message_dim=message_dim,
        )
        self.time_encoding = TimeEncoding(num_frequencies=time_dim // 2)
        self.head = nn.Linear(d_model + d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, time_step: float = 0.0) -> torch.Tensor:
        """Training forward pass. Returns predictions only, no instrumentation."""
        N = features.shape[0]
        t = torch.tensor([time_step], device=features.device, dtype=features.dtype)
        time_enc = self.time_encoding(t).expand(N, -1)
        memory = self.memory_module.get_memory()

        attn_output = self.latent_attention(features)
        message = torch.cat([attn_output, memory, time_enc], dim=-1)
        updated_memory = self.memory_module.update(message)

        combined = torch.cat([updated_memory, attn_output], dim=-1)
        combined = self.dropout(combined)
        return F.softplus(self.head(combined)).squeeze(-1)

    def forward_with_attention(
        self, features: torch.Tensor, time_step: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eval forward. Returns (predictions, attention_weights)."""
        N = features.shape[0]
        t = torch.tensor([time_step], device=features.device, dtype=features.dtype)
        time_enc = self.time_encoding(t).expand(N, -1)
        memory = self.memory_module.get_memory()

        attn_output, attn_weights = self.latent_attention(
            features, return_attention=True
        )
        message = torch.cat([attn_output, memory, time_enc], dim=-1)
        updated_memory = self.memory_module.update(message)

        combined = torch.cat([updated_memory, attn_output], dim=-1)
        combined = self.dropout(combined)
        predictions = F.softplus(self.head(combined)).squeeze(-1)
        return predictions, attn_weights

    def forward_instrumented(
        self, features: torch.Tensor, time_step: float = 0.0
    ) -> InstrumentedOutput:
        """Full instrumented forward. Returns every intermediate tensor.

        Used during test-period evaluation only. Captures:
        - attention weights (softmax output) = the inferred graph
        - attention logits (pre-softmax) = pairwise compatibility scores, not confidence
        - attention output = what the graph told each stock
        - memory before and after the GRU update
        - GRU update and reset gate activations
        - input features (pass-through for archival convenience)
        - predictions

        All tensors are detached. Zero additional compute cost over forward().
        """
        N = features.shape[0]
        t = torch.tensor([time_step], device=features.device, dtype=features.dtype)
        time_enc = self.time_encoding(t).expand(N, -1)

        # Capture memory BEFORE this day's update
        memory_before = self.memory_module.get_memory().detach().clone()

        # Attention with logits exposed
        attn_output, attn_weights, attn_logits = self.latent_attention(
            features, return_logits=True
        )

        # Message construction
        message = torch.cat([attn_output, memory_before, time_enc], dim=-1)

        # GRU update with gate exposure
        internals = self.memory_module.update(message, return_internals=True)

        # Prediction
        combined = torch.cat([internals.updated_memory, attn_output], dim=-1)
        combined = self.dropout(combined)
        predictions = F.softplus(self.head(combined)).squeeze(-1)

        return InstrumentedOutput(
            predictions=predictions.detach(),
            attention_weights=attn_weights,
            attention_logits=attn_logits,
            attention_output=attn_output.detach(),
            memory_before=memory_before,
            memory_after=internals.updated_memory.detach(),
            update_gate=internals.update_gate,
            reset_gate=internals.reset_gate,
            input_features=features.detach(),
        )

    def reset_memory(self) -> None:
        self.memory_module.reset()

    def detach_memory(self) -> None:
        self.memory_module.detach_memory()
