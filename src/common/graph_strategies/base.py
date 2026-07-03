"""Graph construction strategy interface.

The Strategy pattern applied to graph building. Tiers 1 and 2 both need a
graph built from the raw data, but they build it differently:
  - Tier 1: StaticCorrelationStrategy (compute once, freeze)
  - Tier 2: RollingCorrelationStrategy (recompute every 20 days)

Both implement this interface (one method: build()), and the training code
calls build() without knowing or caring which strategy it received. This is
correct because graph construction IS the experimental variable that H1
tests. Swapping strategies must not require editing training code.

Tiers 3 and 4 do NOT use this interface. Tier 3 infers structure inside the
attention layer (no external graph). Tier 4 has no graph at all. Forcing them
to implement an interface with an empty build() would be worse than not
having them use the interface at all.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd
import torch


class GraphConstructionStrategy(ABC):
    """Interface for graph construction from return data.

    Implementations must return a PyG-format edge_index tensor:
    shape (2, num_edges), dtype long. Row 0 = source nodes, row 1 = target nodes.
    Self-loops should be included.
    """

    @abstractmethod
    def build(self, returns_by_ticker: dict[str, pd.Series]) -> torch.Tensor:
        """Build a graph from ticker-keyed return series.

        Arguments
        ---------
        returns_by_ticker: dict mapping ticker name -> pd.Series of log returns.
            The Series index is the trading day, values are log returns.

        Returns
        -------
        edge_index: shape (2, num_edges), dtype torch.long
        """
        ...












