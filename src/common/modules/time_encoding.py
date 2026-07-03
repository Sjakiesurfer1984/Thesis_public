"""Functional time encoding from Xu et al. (2020) TGAT.

Maps a scalar time value to a fixed-dimensional vector using learnable
Fourier features: Phi(t) = [cos(w1*t), sin(w1*t), ..., cos(wK*t), sin(wK*t)].

The frequencies w1...wK are learnable parameters, not fixed, so the model
can discover which temporal scales matter for the task. With K=8 frequencies,
the output is 16-dimensional (8 cosines + 8 sines).

Shared by Tiers 2 and 3 (same time encoding, same dimensionality). Tier 4
does not use time encoding (Transformer with no temporal inductive bias).

Reference: Xu, D., Ruan, C., Korpeoglu, E., Kumar, S., & Achan, K. (2020).
Inductive representation learning on temporal graphs. ICLR 2020.
"""
from __future__ import annotations

import torch
from torch import nn


class TimeEncoding(nn.Module):
    """Learnable Fourier time encoding.

    Arguments
    ---------
    num_frequencies:
        Number of learnable frequency pairs (cosine + sine). Default 8,
        producing a 16-dimensional output matching the thesis specification.
    """

    def __init__(self, num_frequencies: int = 8) -> None:
        super().__init__()
        # Learnable frequencies, initialised uniformly in [0, 1] and scaled
        # by 2*pi. The model learns which temporal scales matter during
        # end-to-end training from the MAE loss.
        self.omega = nn.Parameter(torch.randn(num_frequencies) * 0.1)
        self.output_dim = num_frequencies * 2  # cosine + sine per frequency

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Encode a time value (or batch of values) into a fixed-dim vector.

        Arguments
        ---------
        t : shape (N,) or scalar
            Time values to encode (e.g. normalised day index).

        Returns
        -------
        shape (N, output_dim) or (output_dim,)
            Concatenation of [cos(w1*t), sin(w1*t), ..., cos(wK*t), sin(wK*t)].
        """
        if t.dim() == 0:
            t = t.unsqueeze(0)
        # t: (N,), omega: (K,) -> phases: (N, K)
        phases = t.unsqueeze(-1) * self.omega.unsqueeze(0)
        # Concatenate cosine and sine components: (N, 2*K)
        return torch.cat([torch.cos(phases), torch.sin(phases)], dim=-1)












