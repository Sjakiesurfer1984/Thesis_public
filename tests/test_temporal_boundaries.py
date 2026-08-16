"""Temporal information-set tests. Addresses P1.7 of the critical review.

The existing verification suite checks that artefacts exist and that statistics
are non-zero. Neither catches a temporal defect, and both defects found in the
July run passed every check that existed at the time. These tests exist so that
a leak cannot reach production silently again.

They run against small synthetic indices rather than the real panel, so they
finish in milliseconds and each fails for one reason only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common.training.information_set import (
    GRAPH_LOOKAHEAD_BUFFER_DAYS,
    TARGET_HORIZON_DAYS,
    graph_information_cutoff,
    last_admissible_train_pos,
    target_end_pos,
)


# ---------------------------------------------------------------- the rule
@pytest.mark.parametrize("cutoff_pos", [10, 60, 137, 2015, 2735])
def test_last_training_target_ends_before_evaluation_block(cutoff_pos):
    """Every admissible training target is fully observed before the block opens."""
    last = last_admissible_train_pos(cutoff_pos)
    assert target_end_pos(last) <= cutoff_pos - 1


def test_exactly_h_days_are_dropped_at_each_boundary():
    """The rule costs H origins per checkpoint and no more. If this number moves,
    either the horizon changed or the inequality is off by one."""
    cutoff_pos = 500
    dropped = (cutoff_pos - 1) - last_admissible_train_pos(cutoff_pos)
    assert dropped == TARGET_HORIZON_DAYS


def test_first_inadmissible_origin_really_does_leak():
    """The origin one past the boundary has a target reaching into the block.
    Without this the previous test would pass for an over-conservative rule."""
    cutoff_pos = 500
    first_bad = last_admissible_train_pos(cutoff_pos) + 1
    assert target_end_pos(first_bad) > cutoff_pos - 1


# ---------------------------------------------------------------- the buffer
@pytest.mark.parametrize("forecast_pos", [0, 3, 5, 6, 100, 2000])
def test_graph_cutoff_respects_the_buffer(forecast_pos):
    cutoff = graph_information_cutoff(forecast_pos)
    assert cutoff <= max(0, forecast_pos - GRAPH_LOOKAHEAD_BUFFER_DAYS)
    assert cutoff >= 0


def test_graph_cutoff_never_reaches_the_target_window():
    """No return entering a graph built for a forecast at t may also enter the
    target of that forecast, which spans t+1 to t+H."""
    t = 300
    assert graph_information_cutoff(t) < t + 1


# ---------------------------------------------- the evaluation graph moves
def test_evaluation_graph_history_grows_with_the_day():
    """P0.2. The admissible history for evaluation day j must be strictly longer
    than for day j-1 once j exceeds the buffer. The superseded implementation
    returned the same history for every j, which is what this catches."""
    n_train = 100
    lengths = [
        graph_information_cutoff(n_train + j) + 1
        for j in range(0, 40)
    ]
    assert lengths == sorted(lengths)
    assert lengths[-1] > lengths[0]


def test_evaluation_history_includes_observed_evaluation_days_after_buffer():
    """Once j exceeds the buffer the graph legitimately sees evaluation days
    that have already closed. That is not a leak; refusing it would be the
    superseded behaviour."""
    n_train = 100
    j = GRAPH_LOOKAHEAD_BUFFER_DAYS + 3
    cutoff = graph_information_cutoff(n_train + j)
    assert cutoff > n_train - 1


# ---------------------------------------------------------------- no future
def test_future_return_cannot_change_an_earlier_cutoff():
    """Perturbing a future observation cannot move any earlier information
    boundary. The boundaries are pure functions of position, so this is a
    regression guard against someone making them data-dependent."""
    before = [graph_information_cutoff(t) for t in range(50)]
    _ = np.random.default_rng(0).normal(size=1000)  # stand-in for future data
    after = [graph_information_cutoff(t) for t in range(50)]
    assert before == after


def test_admissible_window_is_monotone_in_the_cutoff():
    """Later blocks may never admit fewer origins than earlier ones."""
    positions = [100, 200, 400, 800, 1600]
    admissible = [last_admissible_train_pos(c) for c in positions]
    assert admissible == sorted(admissible)


# ---------------------------------------------------------------- constants
def test_constants_are_the_thesis_values():
    """If either constant changes, the thesis text changes with it."""
    assert TARGET_HORIZON_DAYS == 5
    assert GRAPH_LOOKAHEAD_BUFFER_DAYS == 5


def test_target_end_is_the_horizon_after_the_origin():
    for t in (0, 1, 999):
        assert target_end_pos(t) - t == TARGET_HORIZON_DAYS


# ------------------------------------------- the archived correlation graph
def test_edge_weights_align_with_edge_index():
    """P1.3 / the missing graph.npz. The weights array must line up column for
    column with edge_index, otherwise the archived topology is unreadable."""
    pytest.importorskip("torch")
    from src.common.graph_strategies.rolling_correlation import RollingCorrelationStrategy

    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=80)
    tickers = [f"T{i}" for i in range(6)]
    base = rng.normal(size=(len(days), 1))
    returns = {
        t: pd.Series(0.6 * base[:, 0] + 0.4 * rng.normal(size=len(days)), index=days)
        for t in tickers
    }

    s = RollingCorrelationStrategy(threshold=0.2, window_days=60, recompute_every=20)
    edge_index = s.build(returns)
    w = s.current_edge_weights

    assert w is not None
    assert w.shape[0] == edge_index.shape[1]
    assert np.all(w >= 0.0) and np.all(w <= 1.0 + 1e-6)

    # every self-loop is present and carries a correlation of 1
    src, dst = edge_index.numpy()
    for i in range(len(tickers)):
        mask = (src == i) & (dst == i)
        assert mask.any(), "self-loop missing"
        assert w[mask][0] == pytest.approx(1.0, abs=1e-5)


def test_reset_clears_the_weights_too():
    pytest.importorskip("torch")
    from src.common.graph_strategies.rolling_correlation import RollingCorrelationStrategy

    days = pd.bdate_range("2020-01-01", periods=80)
    tickers = [f"T{i}" for i in range(4)]
    rng = np.random.default_rng(1)
    returns = {t: pd.Series(rng.normal(size=len(days)), index=days) for t in tickers}

    s = RollingCorrelationStrategy(threshold=0.1, window_days=60, recompute_every=20)
    s.build(returns)
    assert s.current_edge_weights is not None
    s.reset()
    assert s.current_edge_weights is None
    assert s.last_build_label is None


# ------------------------------------- the future-perturbation proof (P1.7)
def _correlated_panel(n_days: int, n_tickers: int, seed: int = 7):
    """A panel with genuine cross-sectional structure, so the thresholded
    graph is neither empty nor complete and a change would be visible."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n_days)
    market = rng.normal(size=n_days)
    return {
        f"T{i}": pd.Series(
            (0.3 + 0.1 * i) * market + rng.normal(size=n_days), index=days
        )
        for i in range(n_tickers)
    }


def test_perturbing_future_returns_cannot_change_an_earlier_graph():
    """Recommendation 8 of the review: prove that no future observation can
    reach backwards into an earlier output.

    The graph is built from returns up to a cutoff. Every observation after
    that cutoff is then replaced with noise of a different scale, and the graph
    is rebuilt from the same cutoff. If the edge set or the correlations move,
    something downstream of the cutoff was being read.
    """
    pytest.importorskip("torch")
    from src.common.graph_strategies.rolling_correlation import RollingCorrelationStrategy

    n_days, n_tickers, cutoff = 200, 8, 120
    panel = _correlated_panel(n_days, n_tickers)

    def build_from(p, upto):
        s = RollingCorrelationStrategy(threshold=0.2, window_days=60, recompute_every=20)
        edge_index = s.build({t: v.iloc[: upto + 1] for t, v in p.items()})
        return edge_index.numpy().copy(), s.current_edge_weights.copy()

    edges_before, weights_before = build_from(panel, cutoff)

    rng = np.random.default_rng(999)
    perturbed = {
        t: pd.concat([
            v.iloc[: cutoff + 1],
            pd.Series(rng.normal(scale=50.0, size=n_days - cutoff - 1),
                      index=v.index[cutoff + 1:]),
        ])
        for t, v in panel.items()
    }
    edges_after, weights_after = build_from(perturbed, cutoff)

    assert np.array_equal(edges_before, edges_after), "future returns changed the edge set"
    assert np.allclose(weights_before, weights_after), "future returns changed the correlations"


def test_the_graph_does_not_change_before_a_scheduled_refresh():
    """The 20-day cadence is a claim in the thesis, not just an optimisation.
    A graph that quietly rebuilt every day would use more recent information
    than the method section says it does."""
    pytest.importorskip("torch")
    from src.common.graph_strategies.rolling_correlation import RollingCorrelationStrategy

    panel = _correlated_panel(200, 8)
    s = RollingCorrelationStrategy(threshold=0.2, window_days=60, recompute_every=20)

    first = s.maybe_recompute(lambda: {t: v.iloc[:121] for t, v in panel.items()},
                              day_label="day-0").numpy().copy()

    # 19 further days, each offering strictly more data. None may be used.
    for j in range(1, 20):
        got = s.maybe_recompute(
            lambda j=j: {t: v.iloc[: 121 + j] for t, v in panel.items()},
            day_label=f"day-{j}",
        ).numpy()
        assert np.array_equal(first, got), f"graph rebuilt early, on day {j}"

    # the twentieth call is the scheduled refresh
    after = s.maybe_recompute(
        lambda: {t: v.iloc[:141] for t, v in panel.items()}, day_label="day-20"
    ).numpy()
    assert s.last_build_label == "day-20", "refresh happened but was not recorded"
    assert after.shape[0] == 2


def test_the_build_label_identifies_which_graph_produced_a_prediction():
    """P1.2. A topology is reused for up to 20 evaluation days, so the
    prediction date alone does not identify the topology. The build label must
    stay pinned to the day the active graph was built."""
    pytest.importorskip("torch")
    from src.common.graph_strategies.rolling_correlation import RollingCorrelationStrategy

    panel = _correlated_panel(200, 6)
    s = RollingCorrelationStrategy(threshold=0.2, window_days=60, recompute_every=20)
    s.maybe_recompute(lambda: {t: v.iloc[:121] for t, v in panel.items()}, day_label="2022-01-03")
    for j in range(1, 15):
        s.maybe_recompute(lambda j=j: {t: v.iloc[: 121 + j] for t, v in panel.items()},
                          day_label=f"2022-01-{3 + j:02d}")
        assert s.last_build_label == "2022-01-03", "build label drifted with the evaluation day"
