"""Tier 2's graph: rolling Pearson correlation, recomputed every 20 trading days.

Unlike Tier 1's StaticCorrelationStrategy which computes ONE graph and freezes
it, this strategy produces a SEQUENCE of graphs. Every 20 trading days, the
correlation matrix is recomputed from a trailing 60-day window of log returns,
thresholded, and used as the adjacency for the next 20 days.

The 20-day recomputation cadence is independent of the 60-day model retrain
cadence (thesis Section 3.6.1). Graph recomputation refreshes the relational
structure; model retraining updates the model's parameters. Decoupling them
lets the graph track structural shifts at a finer time scale than full
retraining permits.

The threshold value is selected by Grid B (the threshold sweep). Candidates
are {0.2, 0.3, 0.4, 0.5, 0.6}. The winner is baked into the config before
Grid A runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.common.graph_strategies.base import GraphConstructionStrategy


class RollingCorrelationStrategy(GraphConstructionStrategy):
    """Builds a rolling correlation graph, recomputed every recompute_every days.

    Arguments
    ---------
    threshold:
        Absolute correlation threshold |r| > threshold. Selected by Grid B.
    window_days:
        Trailing window length for the correlation computation. 60 per thesis.
    recompute_every:
        How often (in trading days) to rebuild the graph. 20 per thesis.
    """

    def __init__(
        self,
        threshold: float = 0.3,
        window_days: int = 60,
        recompute_every: int = 20,
    ) -> None:
        self._threshold = threshold
        self._window_days = window_days
        self._recompute_every = recompute_every
        self._current_graph: torch.Tensor | None = None
        self._days_since_recompute: int = 0

    def build(self, returns_by_ticker: dict[str, pd.Series]) -> torch.Tensor:
        """Build a graph from the most recent window_days of returns.

        Called once to set up the initial graph. For subsequent days, call
        maybe_recompute() which only rebuilds when recompute_every days
        have elapsed.
        """
        tickers = sorted(returns_by_ticker.keys())
        returns_matrix = pd.DataFrame(returns_by_ticker)[tickers]

        # Use only the most recent window_days
        recent = returns_matrix.iloc[-self._window_days:]
        corr = recent.corr().to_numpy()

        n = len(tickers)
        adjacency = (np.abs(corr) > self._threshold).astype(np.float32)
        # Add self-loops: every stock connects to itself. Thesis Section 3.2.4
        # requires Tier 2 to receive "the same self-loop and symmetric
        # normalisation treatment" as Tier 1, so this must match
        # StaticCorrelationStrategy. Without self-loops, a stock could not
        # attend to itself and self_attn_head would read 0.
        np.fill_diagonal(adjacency, 1.0)

        src, dst = np.nonzero(adjacency)
        self._current_graph = torch.tensor(np.stack([src, dst]), dtype=torch.long)
        # Retain the absolute correlation behind each surviving edge, in the
        # same order as the edge list. The thresholded adjacency throws this
        # away, which means an archived graph cannot afterwards be re-examined
        # at a different threshold, or weighted at all. Keeping it costs one
        # array per rebuild and makes graph.npz genuinely reusable.
        self._current_edge_weights = np.abs(corr)[src, dst].astype(np.float32)
        self._days_since_recompute = 0
        return self._current_graph

    @property
    def current_edge_weights(self):
        """Absolute correlation for each edge of the cached graph, aligned to
        the edge_index columns. None before the first build."""
        return getattr(self, "_current_edge_weights", None)

    def maybe_recompute(self, returns_provider, day_label=None) -> torch.Tensor:
        """Return the current graph, rebuilding if recompute_every days have passed.

        Called once per trading day. Most calls return the cached graph with no
        computation; every recompute_every-th call triggers a rebuild.

        P1.2 of the critical review: the refresh event is now explicit and the
        build date of the active graph is recorded, so analysis can say which
        graph was used on which day rather than inferring it from a counter.
        """
        self._days_since_recompute += 1
        should_refresh = (
            self._current_graph is None
            or self._days_since_recompute >= self._recompute_every
        )
        if should_refresh:
            graph = self.build(returns_provider())
            self._last_build_label = day_label
            return graph
        return self._current_graph

    @property
    def last_build_label(self):
        """The day the currently cached graph was built from, or None."""
        return getattr(self, "_last_build_label", None)

    def reset(self) -> None:
        """Clear the cached graph, the refresh counter and the build label.

        Called at the start of each checkpoint and again before evaluation,
        so the first evaluation refresh lands on a scheduled day rather than
        on a day determined by how many training days happened to be replayed.
        """
        self._current_graph = None
        self._current_edge_weights = None
        self._days_since_recompute = 0
        self._last_build_label = None












