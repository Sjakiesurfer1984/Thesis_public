"""Feature construction strategies, one per task design.

WHY THE PROTOCOL HAS TWO PHASES
-------------------------------
August 1's six features are all per-stock: each one can be computed from a
single stock's OHLCV with no reference to any other stock. August 2 adds a
cross-sectional channel, the daily rank of a stock's trailing volatility among
all stocks that day, which by definition cannot be computed one stock at a
time.

So `FeatureSet` is deliberately two-phase:

    build_per_ticker(ohlcv)  ->  frame for one stock, NaNs left in place
    finalise_panel(frames)   ->  adds cross-sectional columns, then drops NaNs

The NaN handling is the subtle part. The August 1 code dropped NaN rows at the
end of the per-stock computation. If August 2 did the same, each stock would
lose a different set of dates before the cross-sectional rank was computed, and
the rank on a given day would be taken over a different, silently varying
subset of the universe. Deferring the drop to `finalise_panel` means every
stock is ranked against the same population on every day.

WHY THE LEVEL FEATURES ARE NOT Z-SCORED
---------------------------------------
This is the whole point of the August 2 feature set, so it is worth stating
plainly. A 60-day per-stock rolling z-score subtracts each stock's own mean and
divides by its own standard deviation. That is exactly the operation that
destroys the cross-sectional level: after it, a persistently quiet stock and a
persistently wild stock present identical inputs, because each has been
rescaled to its own history. The model is then structurally unable to tell them
apart, and with a median-seeking loss the optimal forecast is a single pooled
number. Measured cross-sectional dispersion ratio in July: 0.007.

The three level features therefore enter RAW, in log space: log trailing
realised volatility at 5, 22 and 66 trading days. Log because volatility is
positive and roughly log-normal, so logs give a well-conditioned scale without
removing the between-stock differences. These are the heterogeneous
autoregressive components, used here purely as an ML feature construction; they
carry no economic claim.

The cross-sectional rank channel is a second, independent route to the same
information, expressed on a bounded [0, 1] scale that is immune to the overall
level of market volatility on any given day.

LEAK-FREEDOM
------------
Every feature at origin t uses data at or before t. The trailing realised
volatilities use `rolling(w).sum()` which ends at t. The cross-sectional rank
uses day t's trailing volatilities across stocks, all of which are observable
at t. No feature reaches forward. Asserted by perturbation tests.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

# August 1's six engineered features, in the order the models expect. This list
# is the registered protocol's feature set and must not be reordered: the
# feature cube is stacked in this order and the first weight matrix of every
# tier is indexed by it.
SHAPE_FEATURE_NAMES: list[str] = [
    "log_return",
    "garman_klass_vol",
    "volume",
    "rolling_hist_vol_20d",
    "sma_ratio_5d",
    "sma_ratio_20d",
]

# August 2's additions. Level features first, then the cross-sectional channel,
# appended after the six shape features so the shape block keeps its indices.
LEVEL_FEATURE_NAMES: list[str] = ["log_rv_5d", "log_rv_22d", "log_rv_66d"]
CROSS_SECTIONAL_FEATURE_NAMES: list[str] = ["xs_vol_rank"]

NORMALISATION_WINDOW_DAYS = 60  # matches the checkpoint cadence, per the thesis
LEVEL_WINDOWS_DAYS = (5, 22, 66)  # daily, monthly, quarterly aggregation

_POSITIVE_EPS = 1e-12


def compute_shape_inputs(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """The six raw (un-normalised) engineered quantities.

    Split out of the August 1 builder unchanged so both feature sets compute
    them from one place and cannot drift apart.
    """
    close = ohlcv["close"]
    open_ = ohlcv["open"]
    high = ohlcv["high"]
    low = ohlcv["low"]
    volume = ohlcv["volume"]

    log_return = np.log(close / close.shift(1))

    garman_klass_vol = np.sqrt(
        np.clip(
            0.5 * np.log(high / low) ** 2
            - (2 * np.log(2) - 1) * np.log(close / open_) ** 2,
            a_min=0.0,
            a_max=None,
        )
    )

    return pd.DataFrame(
        {
            "log_return": log_return,
            "garman_klass_vol": garman_klass_vol,
            "volume": volume,
            "rolling_hist_vol_20d": log_return.rolling(20).std(),
            "sma_ratio_5d": close / close.rolling(5).mean(),
            "sma_ratio_20d": close / close.rolling(20).mean(),
        }
    )


def rolling_zscore(raw: pd.DataFrame, window: int = NORMALISATION_WINDOW_DAYS) -> pd.DataFrame:
    """60-day per-stock rolling z-score, exactly as the August 1 code applies it.

    A zero rolling standard deviation is replaced by NaN rather than by a small
    number, so a constant window produces a missing value that is dropped, not
    a division that explodes.
    """
    rolling_mean = raw.rolling(window).mean()
    rolling_std = raw.rolling(window).std()
    return (raw - rolling_mean) / rolling_std.replace(0.0, np.nan)


class FeatureSet(Protocol):
    """Builds model input features for one task design."""

    #: Column order presented to the model. Length is the model's `in_dim`.
    feature_names: list[str]

    @property
    def name(self) -> str: ...

    def build_per_ticker(self, ohlcv: pd.DataFrame) -> pd.DataFrame: ...

    def finalise_panel(
        self, per_ticker: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]: ...


class ZScoreFeatureSet:
    """August 1: six features, all 60-day per-stock rolling z-scored.

    The registered Thesis A feature set. A regression test asserts that this
    class composed with `AbsoluteVolatilityTarget` reproduces
    `compute_features_and_target` exactly, so the registered protocol cannot
    drift while August 2 is built alongside it.
    """

    feature_names: list[str] = list(SHAPE_FEATURE_NAMES)

    @property
    def name(self) -> str:
        return "zscore_6"

    def build_per_ticker(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        return rolling_zscore(compute_shape_inputs(ohlcv))

    def finalise_panel(
        self, per_ticker: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        # No cross-sectional stage. Dropping here rather than in
        # build_per_ticker keeps the two feature sets on the same contract, and
        # produces the identical result because nothing between the two steps
        # touches these frames.
        return {t: df.dropna() for t, df in per_ticker.items()}


class ThreePartFeatureSet:
    """August 2: ten features in three parts.

    1. Six shape features, 60-day per-stock rolling z-scored. Unchanged from
       August 1, and unchanged deliberately: the shape information was never
       the problem.
    2. Three level features, raw: log trailing realised volatility at 5, 22 and
       66 trading days. These restore the between-stock level that the z-score
       removes.
    3. One cross-sectional feature: the daily rank of trailing 5-day realised
       volatility across the universe, scaled to [0, 1].

    `in_dim` becomes 10. That changes the first weight matrix of every tier, by
    different amounts because the tiers ingest features in different places, so
    the parameter counts move. The two capacity relationships Thesis A commits
    to survive the change; the measurements are in the pre-registration.
    """

    feature_names: list[str] = (
        list(SHAPE_FEATURE_NAMES)
        + list(LEVEL_FEATURE_NAMES)
        + list(CROSS_SECTIONAL_FEATURE_NAMES)
    )

    def __init__(self, level_windows: tuple[int, ...] = LEVEL_WINDOWS_DAYS) -> None:
        self._level_windows = tuple(level_windows)
        if len(self._level_windows) != len(LEVEL_FEATURE_NAMES):
            raise ValueError(
                f"level_windows must have {len(LEVEL_FEATURE_NAMES)} entries to "
                f"match {LEVEL_FEATURE_NAMES}, got {self._level_windows}"
            )

    @property
    def name(self) -> str:
        return "three_part_10"

    def build_per_ticker(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        shape_raw = compute_shape_inputs(ohlcv)
        out = rolling_zscore(shape_raw)

        # Level block. Trailing realised volatility over each window, in logs.
        # rolling(w).sum() at position t covers t-w+1 .. t, so nothing after the
        # origin enters. A degenerate (zero) window becomes NaN and is dropped
        # rather than floored.
        sq = shape_raw["log_return"] ** 2
        for window, column in zip(self._level_windows, LEVEL_FEATURE_NAMES):
            rv = np.sqrt(sq.rolling(window).sum())
            out[column] = np.log(rv.where(rv > _POSITIVE_EPS))

        # The cross-sectional channel needs the whole panel, so only its input
        # is prepared here. `finalise_panel` fills the column itself.
        out[CROSS_SECTIONAL_FEATURE_NAMES[0]] = np.nan
        return out

    def finalise_panel(
        self, per_ticker: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """Fill the cross-sectional rank, then drop incomplete rows.

        The rank is computed from the shortest level feature (`log_rv_5d`),
        which is a monotone transform of trailing 5-day realised volatility, so
        ranking on it is identical to ranking on the volatility itself and
        avoids recomputing it.

        Ranking happens BEFORE the NaN drop, so every stock on a given day is
        ranked against the same population. Ranking after the drop would let
        each stock lose a different set of dates first and would make the rank
        quietly population-dependent.
        """
        xs_column = CROSS_SECTIONAL_FEATURE_NAMES[0]
        source_column = LEVEL_FEATURE_NAMES[0]

        # (days x tickers) panel of the ranking source, aligned on the union of
        # all dates so no stock is silently excluded from a day it has data for.
        panel = pd.DataFrame(
            {t: df[source_column] for t, df in per_ticker.items()}
        )

        # pct=True gives a rank in (0, 1] that is invariant to how many stocks
        # have data on a given day, which matters at the panel edges where
        # coverage is not yet complete. Ties averaged, the pandas default.
        ranks = panel.rank(axis=1, pct=True)

        out: dict[str, pd.DataFrame] = {}
        for ticker, frame in per_ticker.items():
            frame = frame.copy()
            frame[xs_column] = ranks[ticker]
            out[ticker] = frame.dropna()
        return out
