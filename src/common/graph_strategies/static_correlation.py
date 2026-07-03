"""Tier 1's graph: one-shot Pearson correlation, computed once and frozen.

Computes the full pairwise Pearson correlation matrix from the training-window
log returns, thresholds it at |r| > threshold, and returns the resulting graph.
This graph is used for the entire training run and never recomputed.

The threshold is fixed at 0.3 for Tier 1 (from the config) and is never swept.
Sweeping the reference baseline's graph construction would change what it IS
as a baseline, not calibrate it.

Self-loops are added so each stock's own features are always included in the
GCNConv neighbourhood aggregate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.common.graph_strategies.base import GraphConstructionStrategy


class StaticCorrelationStrategy(GraphConstructionStrategy):
    """Build a static correlation graph, computed once and frozen.

    Arguments
    ---------
    threshold: absolute correlation threshold |r| > threshold. Default 0.3.
    """

    def __init__(self, threshold: float = 0.3) -> None:
        self._threshold = threshold

    def build(self, returns_by_ticker: dict[str, pd.Series]) -> torch.Tensor:
        """Compute Pearson correlation matrix, threshold, return edge_index.

        Arguments
        ---------
        returns_by_ticker: dict of ticker -> log return Series. Uses ALL
            provided returns (the caller is responsible for passing only
            the training window, not the full dataset).

        Returns
        -------
        edge_index: shape (2, num_edges), dtype torch.long. Includes self-loops.
        """
        tickers = sorted(returns_by_ticker.keys())
        # Build a DataFrame with tickers as columns, compute pairwise correlation
        returns_df = pd.DataFrame(returns_by_ticker)[tickers]
        corr = returns_df.corr().to_numpy()

        n = len(tickers)
        # Threshold: keep edges where |correlation| exceeds the threshold
        adjacency = (np.abs(corr) > self._threshold).astype(np.float32)
        # Add self-loops: every stock connects to itself
        np.fill_diagonal(adjacency, 1.0)

        # Convert to PyG edge_index format: (2, num_edges)
        src, dst = np.nonzero(adjacency)
        return torch.tensor(np.stack([src, dst]), dtype=torch.long)












