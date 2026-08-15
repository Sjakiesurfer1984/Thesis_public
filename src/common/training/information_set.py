"""Single source of truth for what is observable when.

Every temporal rule in the experiment is expressed here, so that the target
horizon, the graph buffer and the walk-forward boundary cannot drift apart.
They previously lived in three places: the buffer in the Tier 2 trainer, the
horizon as a default argument in the feature builder, and the training-window
boundary inline in the data module. That separation is how two temporal defects
were able to coexist with prose claiming the opposite.

Definitions
-----------
A forecast made at origin t predicts realised volatility over days t+1 .. t+H,
so its target is not fully observed until day t+H closes.

A correlation window used to build a graph for a forecast at origin t must end
at or before t - B, so that no return entering the graph also enters the target
of any forecast the graph is used for.

Addresses P1.1 of the critical review: centralise the information-set policy.
"""
from __future__ import annotations

TARGET_HORIZON_DAYS: int = 5
GRAPH_LOOKAHEAD_BUFFER_DAYS: int = 5


def target_end_pos(origin_pos: int) -> int:
    """Index of the last trading day entering the target of a forecast made at
    origin_pos."""
    return origin_pos + TARGET_HORIZON_DAYS


def last_admissible_train_pos(cutoff_pos: int) -> int:
    """Index of the last training origin admissible before an evaluation block.

    A training origin t is admissible only when its entire target is observable
    before the block opens, that is t + H <= c - 1 where c is the index of the
    first evaluation day. Rearranged, t <= c - H - 1.

    Without this the final H origins of each training window carry targets built
    partly from returns realised inside the evaluation block, which is leakage
    through the label even when the feature vector is clean.
    """
    return cutoff_pos - TARGET_HORIZON_DAYS - 1


def graph_information_cutoff(forecast_pos: int) -> int:
    """Index of the last trading day whose return may enter a graph built for a
    forecast made at forecast_pos."""
    return max(0, forecast_pos - GRAPH_LOOKAHEAD_BUFFER_DAYS)
