"""Tier 2 model: TGN with a rolling heuristic correlation graph.

Exact spec from thesis Section 3.4.2. Five modules:

1. Memory: per-stock, dim 64, GRU-updated (shared TGNMemoryModule)
2. Message function: identity concatenation of (feature + memory + time encoding)
3. Message aggregator: most-recent-message (identity for daily data)
4. Embedding module: 4-head temporal graph attention over graph neighbours
   - Query from target stock's memory (64 -> 16 per head)
   - Key/Value from neighbour memory + time encoding (80 -> 16 per head)
   - Masked by the rolling correlation adjacency matrix
5. Prediction head: linear 128 -> 1 (memory 64 + embedding 64)

The rolling correlation graph is NOT part of this module. It is constructed
externally by RollingCorrelationStrategy and passed in as edge_index, same
Strategy pattern as Tier 1. This module only consumes the graph, it does
not build it.

~47,800 trainable parameters:
  GRU (input 86, hidden 64): ~29,200
  Temporal attention (4 heads, Q from 64, K/V from 80, output 64): ~18,400
  Time encoding (8 learnable frequencies): 8
  Linear head (128 -> 1): 129
  Total: ~47,737

The parameter count is deliberately close to Tier 3 (~45,700) so the H2
comparison isolates the relational mechanism (heuristic vs learnt), not
model capacity.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.common.modules.time_encoding import TimeEncoding
from src.common.modules.tgn_memory import TGNMemoryModule


class TemporalGraphAttention(nn.Module):
    """Multi-head attention over graph neighbours.

    For each stock i, attends only to neighbours j defined by edge_index
    (the rolling correlation graph). Stocks not connected by an edge receive
    zero attention weight (masked out before softmax).

    This is the module that gets replaced by latent attention in Tier 3.
    The difference: Tier 2 attends over a pre-defined neighbourhood from a
    heuristic graph. Tier 3 attends over all stocks with no graph input.

    Arguments
    ---------
    memory_dim:
        Dimension of each stock's memory vector. Used to project queries. 64.
    neighbour_dim:
        Dimension of each neighbour's representation (memory + time encoding).
        Used to project keys and values. 64 + 16 = 80.
    num_heads:
        Number of attention heads. 4.
    head_dim:
        Dimension per attention head. 16 (64 / 4).
    dropout:
        Attention weight dropout. Applied during training only.
    """

    def __init__(
        self,
        memory_dim: int = 64,
        neighbour_dim: int = 80,
        num_heads: int = 4,
        head_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = math.sqrt(head_dim)

        # Query projection: from target stock's memory
        self.W_Q = nn.Linear(memory_dim, num_heads * head_dim, bias=False)
        # Key and Value projections: from neighbour's memory + time encoding
        self.W_K = nn.Linear(neighbour_dim, num_heads * head_dim, bias=False)
        self.W_V = nn.Linear(neighbour_dim, num_heads * head_dim, bias=False)
        # Output projection: concatenated heads back to memory_dim
        self.W_O = nn.Linear(num_heads * head_dim, memory_dim, bias=False)

        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        memory: torch.Tensor,
        time_enc: torch.Tensor,
        edge_index: torch.Tensor,
        num_stocks: int,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute temporal graph attention embeddings.

        Arguments
        ---------
        memory:
            Current memory for all stocks, shape (N, memory_dim).
        time_enc:
            Time encoding for the current timestep, shape (N, time_dim).
            Broadcast from a single time value to all stocks.
        edge_index:
            PyG-format edge connectivity, shape (2, E). Row 0 is source
            (neighbour), row 1 is target (the stock being embedded).
        num_stocks:
            Number of stocks N. Used to construct the dense attention matrix.
        return_attention:
            If True, also return the attention weight matrix (H, N, N) so it
            can be captured for instrumentation. If False (default), return
            only the embedding.

        Returns
        -------
        If return_attention is False: embedding tensor, shape (N, memory_dim),
        one embedding per stock.
        If return_attention is True: a tuple (embedding, attn_weights), where
        attn_weights has shape (H, N, N) and each row sums to 1.
        """
        N = num_stocks
        H = self.num_heads
        D = self.head_dim

        # Queries from each stock's own memory: (N, H*D)
        Q = self.W_Q(memory).view(N, H, D)  # (N, H, D)

        # Neighbour representations: memory + time encoding
        neighbour_repr = torch.cat([memory, time_enc], dim=-1)  # (N, memory_dim + time_dim)
        K = self.W_K(neighbour_repr).view(N, H, D)  # (N, H, D)
        V = self.W_V(neighbour_repr).view(N, H, D)  # (N, H, D)

        # Compute dense attention scores: (H, N, N)
        # Q[i] dot K[j] for all pairs, then mask by adjacency
        Q_t = Q.permute(1, 0, 2)  # (H, N, D)
        K_t = K.permute(1, 0, 2)  # (H, N, D)
        V_t = V.permute(1, 0, 2)  # (H, N, D)

        scores = torch.bmm(Q_t, K_t.transpose(1, 2)) / self.scale  # (H, N, N)

        # Build adjacency mask from edge_index: only allow attention to connected neighbours.
        # edge_index includes self-loops (added in RollingCorrelationStrategy per thesis
        # Section 3.2.4), so a stock can attend to itself and self_attn_head is non-zero.
        mask = torch.full((N, N), float("-inf"), device=memory.device)
        src, dst = edge_index[0], edge_index[1]
        mask[dst, src] = 0.0  # target attends to source (neighbour)
        mask = mask.unsqueeze(0).expand(H, -1, -1)  # (H, N, N)

        scores = scores + mask  # masked positions become -inf -> softmax gives 0
        attn_weights = F.softmax(scores, dim=-1)  # (H, N, N)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of neighbour values
        out = torch.bmm(attn_weights, V_t)  # (H, N, D)
        out = out.permute(1, 0, 2).contiguous().view(N, H * D)  # (N, H*D)

        embedding = self.W_O(out)  # (N, memory_dim)
        if return_attention:
            return embedding, attn_weights.detach()  # (N, memory_dim), (H, N, N)
        return embedding


class Tier2TGN(nn.Module):
    """Tier 2: TGN with rolling heuristic graph and temporal attention.

    Composes (does not inherit from):
      - TGNMemoryModule: persistent per-stock GRU memory
      - TimeEncoding: learnable Fourier time features
      - TemporalGraphAttention: multi-head attention over graph neighbours

    The forward() method processes one trading day at a time. It must be
    called sequentially across days because the GRU memory from day t-1 is
    the hidden state input for day t. This sequential dependency is why
    Tier 2 (and Tier 3) cannot parallelise across days within one job.

    Arguments
    ---------
    num_stocks:
        Number of stocks in the universe. Must match the data.
    in_dim:
        Number of input features per stock per day. 6 per thesis spec.
    memory_dim:
        Dimension of each stock's memory vector. 64.
    num_heads:
        Number of attention heads. 4.
    time_dim:
        Dimension of the time encoding. 16 (8 frequencies x 2).
    dropout:
        Dropout rate for attention weights and prediction head.
    """

    def __init__(
        self,
        num_stocks: int,
        in_dim: int = 6,
        memory_dim: int = 64,
        num_heads: int = 4,
        time_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.memory_dim = memory_dim
        self.time_dim = time_dim

        # Message dimension: feature + memory + time encoding
        # Thesis: "input dimension 86 from feature, memory, and time encoding"
        message_dim = in_dim + memory_dim + time_dim  # 6 + 64 + 16 = 86

        # Shared modules (composition, not inheritance)
        self.memory_module = TGNMemoryModule(
            num_stocks=num_stocks,
            memory_dim=memory_dim,
            message_dim=message_dim,
        )
        self.time_encoding = TimeEncoding(num_frequencies=time_dim // 2)

        # Tier 2's embedding module: temporal graph attention over neighbours
        self.attention = TemporalGraphAttention(
            memory_dim=memory_dim,
            neighbour_dim=memory_dim + time_dim,  # 64 + 16 = 80
            num_heads=num_heads,
            head_dim=memory_dim // num_heads,     # 64 / 4 = 16
            dropout=dropout,
        )

        # Prediction head: maps concatenation of (memory + embedding) to scalar
        # 128 = 64 (memory) + 64 (attention embedding)
        self.head = nn.Linear(memory_dim + memory_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        time_step: float = 0.0,
    ) -> torch.Tensor:
        """Process one trading day: update memory, compute attention, predict.

        Must be called sequentially for each trading day in temporal order.
        The GRU memory from the previous call persists internally.

        Arguments
        ---------
        features:
            Feature matrix for this trading day, shape (N, in_dim). One row
            per stock, columns are the 6 thesis-specified features.
        edge_index:
            Graph connectivity for this day, shape (2, E). From the rolling
            correlation strategy, recomputed every 20 trading days.
        time_step:
            Normalised time value for this day (e.g. day_index / total_days).
            Encoded by the learnable Fourier time encoding.

        Returns
        -------
        Predicted volatility per stock, shape (N,).
        """
        N = features.shape[0]

        # 1. Time encoding: scalar -> (N, time_dim), broadcast to all stocks
        t = torch.tensor([time_step], device=features.device, dtype=features.dtype)
        time_enc = self.time_encoding(t).expand(N, -1)  # (N, time_dim)

        # 2. Get current memory
        memory = self.memory_module.get_memory()  # (N, memory_dim)

        # 3. Construct message: feature || memory || time_encoding
        # Thesis: "identity (concatenation), following the original TGN paper"
        message = torch.cat([features, memory, time_enc], dim=-1)  # (N, 86)

        # 4. Update memory via GRU
        updated_memory = self.memory_module.update(message)  # (N, memory_dim)

        # 5. Compute temporal graph attention embedding over neighbours
        embedding = self.attention(
            memory=updated_memory,
            time_enc=time_enc,
            edge_index=edge_index,
            num_stocks=N,
        )  # (N, memory_dim)

        # 6. Predict: concatenate memory + embedding, project to scalar
        combined = torch.cat([updated_memory, embedding], dim=-1)  # (N, 128)
        combined = self.dropout(combined)
        return F.softplus(self.head(combined)).squeeze(-1)  # (N,)

    def reset_memory(self) -> None:
        """Reset all stock memories to zero. Call at the start of each
        training run (cold start) or before memory replay."""
        self.memory_module.reset()

    def detach_memory(self) -> None:
        """Detach memory from the computation graph. Call between epochs
        to implement truncated BPTT."""
        self.memory_module.detach_memory()

    def forward_instrumented(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        time_step: float = 0.0,
    ) -> dict:
        """Full instrumented forward. Returns dict of all intermediate tensors.

        Same as forward() but also captures: attention weights (the heuristic
        graph's influence), memory before/after GRU update, GRU gate activations.
        Used during test-period evaluation for cross-tier comparison with Tier 3.
        """
        N = features.shape[0]
        t = torch.tensor([time_step], device=features.device, dtype=features.dtype)
        time_enc = self.time_encoding(t).expand(N, -1)

        memory_before = self.memory_module.get_memory().detach().clone()

        message = torch.cat([features, memory_before, time_enc], dim=-1)
        internals = self.memory_module.update(message, return_internals=True)

        embedding, attn_weights = self.attention(
            memory=internals.updated_memory,
            time_enc=time_enc,
            edge_index=edge_index,
            num_stocks=N,
            return_attention=True,
        )

        combined = torch.cat([internals.updated_memory, embedding], dim=-1)
        combined = self.dropout(combined)
        predictions = F.softplus(self.head(combined)).squeeze(-1)

        return {
            "predictions": predictions.detach(),
            "memory_before": memory_before,
            "memory_after": internals.updated_memory.detach(),
            "update_gate": internals.update_gate,
            "reset_gate": internals.reset_gate,
            "attention_output": embedding.detach(),
            "attention_weights": attn_weights,  # (H, N, N), rows sum to 1
            "input_features": features.detach(),
        }












