"""TGN memory module: persistent per-stock memory with GRU updates.

Shared by Tiers 2 and 3 via composition. The only difference between tiers
is the message_dim (what goes INTO the message), not the memory mechanism.

INSTRUMENTATION: the update() method now optionally returns the GRU's
internal gate activations (reset gate, update gate, candidate hidden state).
The update gate is particularly valuable: it controls how much old memory
is retained vs overwritten. High update gate = mostly keep old memory.
Low update gate = mostly overwrite with new information. Tracking this
per stock per day reveals "forgetting rates" and memory stability.

The gate values are computed inside nn.GRUCell anyway - exposing them costs
zero additional compute. We just need to replicate the GRU math manually
when return_internals=True, since PyTorch's GRUCell does not expose gates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass
class MemoryUpdateInternals:
    """All intermediate values from one GRU memory update step.

    Captured during test evaluation for the instrumentation archive.
    Not captured during training (unnecessary overhead).
    """
    updated_memory: torch.Tensor    # (N, memory_dim) - the new memory state
    update_gate: torch.Tensor       # (N, memory_dim) - z_t: how much to keep old vs accept new
    reset_gate: torch.Tensor        # (N, memory_dim) - r_t: how much past memory influences candidate
    candidate: torch.Tensor         # (N, memory_dim) - n_t: the proposed new memory content


class TGNMemoryModule(nn.Module):
    """Persistent per-stock memory with GRU-based updates.

    Arguments
    ---------
    num_stocks: Number of stocks N in the universe.
    memory_dim: Dimension of each stock's memory vector. 64.
    message_dim: Dimension of the pre-constructed message. 86 for Tier 2,
                 144 for Tier 3.
    """

    def __init__(
        self,
        num_stocks: int,
        memory_dim: int = 64,
        message_dim: int = 86,
    ) -> None:
        super().__init__()
        self.num_stocks = num_stocks
        self.memory_dim = memory_dim
        self.message_dim = message_dim

        # Standard GRUCell for normal forward passes (training + fast eval)
        self.gru = nn.GRUCell(input_size=message_dim, hidden_size=memory_dim)

        # Memory buffer: persists across forward calls, not a learned parameter.
        # Gradients flow through it during training because the GRU output
        # (which becomes the new memory) is part of the computation graph.
        self.register_buffer("memory", torch.zeros(num_stocks, memory_dim))

    def get_memory(self) -> torch.Tensor:
        """Return current memory, shape (N, memory_dim). Part of the computation graph."""
        return self.memory

    def update(
        self,
        messages: torch.Tensor,
        return_internals: bool = False,
    ) -> torch.Tensor | MemoryUpdateInternals:
        """Update all stocks' memories with their messages.

        Arguments
        ---------
        messages: shape (N, message_dim). Pre-constructed by the tier's model.
        return_internals: if True, manually compute GRU gates and return them
                         alongside the updated memory. Used during test evaluation
                         for instrumentation. During training, leave False.

        Returns
        -------
        If return_internals=False: updated memory tensor, shape (N, memory_dim).
        If return_internals=True: MemoryUpdateInternals with all gate values.
        """
        if not return_internals:
            # Fast path: standard GRUCell, no gate exposure
            updated = self.gru(messages, self.memory)
            self.memory = updated
            return updated

        # Instrumented path: manually compute GRU equations to expose gates.
        # This produces identical results to self.gru(messages, self.memory)
        # but gives us access to the intermediate gate values.
        #
        # GRU equations (Cho et al., 2014):
        #   z_t = sigmoid(W_iz @ x_t + b_iz + W_hz @ h_{t-1} + b_hz)   [update gate]
        #   r_t = sigmoid(W_ir @ x_t + b_ir + W_hr @ h_{t-1} + b_hr)   [reset gate]
        #   n_t = tanh(W_in @ x_t + b_in + r_t * (W_hn @ h_{t-1} + b_hn))  [candidate]
        #   h_t = (1 - z_t) * n_t + z_t * h_{t-1}                      [output]
        #
        # The update gate z_t is the key diagnostic: values near 1 mean
        # "keep the old memory," values near 0 mean "overwrite with new."

        x = messages        # (N, message_dim)
        h = self.memory     # (N, memory_dim)

        # Extract GRUCell weight matrices. PyTorch packs them as:
        # weight_ih: (3*hidden, input) = [W_ir; W_iz; W_in]
        # weight_hh: (3*hidden, hidden) = [W_hr; W_hz; W_hn]
        # bias_ih: (3*hidden,) = [b_ir; b_iz; b_in]
        # bias_hh: (3*hidden,) = [b_hr; b_hz; b_hn]
        w_ih = self.gru.weight_ih  # (3*memory_dim, message_dim)
        w_hh = self.gru.weight_hh  # (3*memory_dim, memory_dim)
        b_ih = self.gru.bias_ih    # (3*memory_dim,)
        b_hh = self.gru.bias_hh    # (3*memory_dim,)

        md = self.memory_dim

        # Split weights into gate-specific chunks
        # PyTorch GRUCell order: reset, update (z), new (candidate)
        gi = x @ w_ih.t() + b_ih        # (N, 3*md)
        gh = h @ w_hh.t() + b_hh        # (N, 3*md)

        i_r, i_z, i_n = gi[:, :md], gi[:, md:2*md], gi[:, 2*md:]
        h_r, h_z, h_n = gh[:, :md], gh[:, md:2*md], gh[:, 2*md:]

        reset_gate = torch.sigmoid(i_r + h_r)       # r_t
        update_gate = torch.sigmoid(i_z + h_z)      # z_t
        candidate = torch.tanh(i_n + reset_gate * h_n)  # n_t
        updated = (1 - update_gate) * candidate + update_gate * h  # h_t

        self.memory = updated

        return MemoryUpdateInternals(
            updated_memory=updated,
            update_gate=update_gate.detach(),
            reset_gate=reset_gate.detach(),
            candidate=candidate.detach(),
        )

    def reset(self) -> None:
        """Reset all memories to zero. Cold start."""
        self.memory = torch.zeros_like(self.memory)

    def detach_memory(self) -> None:
        """Detach persistent memory after each daily optimisation step.

        Memory is carried forward across trading days, so the forward state is
        genuinely persistent, but the computational graph is cut at each day
        boundary and gradients are not propagated across it. Training therefore
        uses one-step truncated backpropagation through time with persistent
        forward state.

        This is deliberate and is the standard TGN treatment. It is recorded
        here because "memory persists across time" invites the reader to assume
        gradients flow through the sequence, and they do not. Addresses P1.6 of
        the critical review; the thesis carries the matching sentence in 3.4.5.
        """
        self.memory = self.memory.detach()












