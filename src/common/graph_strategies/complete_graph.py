"""Complete-graph strategy: every company connected to every other, plus self.

Why this exists
---------------
Hypothesis 2 is written as a comparison of graph construction, heuristic
against learnt, but Tier 2 and Tier 3 differ in three things at once:

  1. the graph. Tier 2 masks attention to correlation neighbours; Tier 3 does
     not mask at all, so its softmax runs over the whole cross-section.
  2. what the attention reads. Tier 2 forms queries from memory and keys and
     values from memory concatenated with the time encoding; Tier 3 forms all
     three from the six engineered features.
  3. pipeline order. Tier 2 updates memory then attends, message dimension 86;
     Tier 3 attends then feeds memory, message dimension 144.

Only the first is the variable the hypothesis names, so a Tier 2 against Tier 3
gap cannot be attributed to graph construction. Handing Tier 2 a complete graph
holds two and three fixed and removes one, which splits the original comparison
into two that can each be attributed:

  Tier 2 against Tier 5   isolates the correlation mask.
  Tier 5 against Tier 3   isolates the attention inputs and the pipeline order,
                          jointly, with the graph now identical on both sides.

Interface
---------
Mirrors RollingCorrelationStrategy so the Tier 2 trainer can consume either
without knowing which it holds: build, maybe_recompute, reset, last_build_label
and current_edge_weights. The graph never changes, so maybe_recompute always
returns the cached tensor after the first build, and the weights are all one:
a complete graph carries no correlation information by construction, and
recording that explicitly is better than leaving the field undefined.

Cost
----
326 companies gives 326 x 326 = 106,276 directed edges including self-loops.
The attention scores are computed densely in Tier 2's forward pass regardless
of the edge set, so the per-day cost is unchanged; only the mask changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.common.graph_strategies.base import GraphConstructionStrategy


class CompleteGraphStrategy(GraphConstructionStrategy):
    """Every ordered pair is an edge, self-loops included.

    The edge set depends only on the number of companies, so it is built once
    and cached. The cache is keyed on that count, so a change in universe size
    rebuilds rather than silently returning a graph of the wrong shape.
    """

    def __init__(self) -> None:
        self._current_graph: torch.Tensor | None = None
        self._current_edge_weights: np.ndarray | None = None
        self._cached_n: int | None = None
        self._last_build_label: object | None = None

    # ------------------------------------------------------------------ build
    def build(self, returns_by_ticker: dict[str, pd.Series]) -> torch.Tensor:
        """Return the complete edge_index for this universe.

        The return series are used only for their count. Nothing about their
        values enters the graph, which is the entire point: this strategy
        supplies no relational information whatsoever.
        """
        n = len(returns_by_ticker)
        if self._current_graph is not None and self._cached_n == n:
            return self._current_graph

        idx = np.arange(n, dtype=np.int64)
        src = np.repeat(idx, n)
        dst = np.tile(idx, n)
        self._current_graph = torch.tensor(np.stack([src, dst]), dtype=torch.long)
        self._current_edge_weights = np.ones(n * n, dtype=np.float32)
        self._cached_n = n
        return self._current_graph

    # ---------------------------------------------------------- refresh hooks
    def maybe_recompute(self, returns_provider, day_label=None) -> torch.Tensor:
        """Return the cached graph, building it on the first call only.

        A complete graph has nothing to refresh, so the returns provider is
        called at most once. Keeping the signature identical to
        RollingCorrelationStrategy is what lets the Tier 2 trainer treat the
        two interchangeably.
        """
        if self._current_graph is None:
            graph = self.build(returns_provider())
            self._last_build_label = day_label
            return graph
        return self._current_graph

    @property
    def last_build_label(self) -> object | None:
        return self._last_build_label

    @property
    def current_edge_weights(self) -> np.ndarray | None:
        """All ones. A complete graph encodes no pairwise strength."""
        return self._current_edge_weights

    def reset(self) -> None:
        """Clear the cache. Called at the start of each checkpoint and again
        before evaluation, matching RollingCorrelationStrategy's contract."""
        self._current_graph = None
        self._current_edge_weights = None
        self._cached_n = None
        self._last_build_label = None
