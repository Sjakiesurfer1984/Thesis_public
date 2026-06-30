"""Data quality checker for OHLCV universes.

Single responsibility: given a raw dict[ticker -> OHLCV DataFrame],
verify that the data is complete enough to train on and return only
tickers that pass. Logs a clear summary of what was dropped and why.

Checks performed:
  1. Date coverage: each ticker must have data on at least min_coverage_pct
     of the trading days observed across the full universe. Tickers with
     large gaps (delistings, suspensions, data feed failures) are dropped.

  2. Price sanity: no zero or negative closing prices. These indicate
     bad data from yfinance, not genuine market events.

  3. Common index length: after dropping bad tickers, the intersection
     of all remaining tickers' dates must be at least min_common_days
     long. If not, training is impossible and we raise immediately rather
     than producing silent garbage.

  4. Minimum tickers: at least min_tickers must survive. A single-stock
     universe is not a graph problem.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class QualityReport:
    """Summary of what passed and what was dropped, and why."""
    passed: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)  # ticker -> reason
    common_days: int = 0
    common_start: str = ""
    common_end: str = ""


class DataQualityChecker:
    """Filters a raw OHLCV universe, keeping only tickers that meet quality thresholds."""

    def __init__(
        self,
        min_coverage_pct: float = 0.90,
        min_common_days: int = 200,
        min_tickers: int = 2,
    ) -> None:
        self._min_coverage = min_coverage_pct
        self._min_common_days = min_common_days
        self._min_tickers = min_tickers

    def check_and_filter(
        self,
        raw_data: dict[str, pd.DataFrame],
    ) -> dict[str, pd.DataFrame]:
        """Filter the universe and return only tickers that pass all checks.

        Raises
        ------
        ValueError
            If fewer than min_tickers pass, or if the common date index
            is shorter than min_common_days.
        """
        if not raw_data:
            raise ValueError("no tickers in universe")

        report = QualityReport()

        # 1. Union of all dates = the expected trading calendar
        all_dates = set()
        for df in raw_data.values():
            all_dates.update(df.index.tolist())
        n_union = len(all_dates)

        # 2. Per-ticker checks
        clean: dict[str, pd.DataFrame] = {}
        for ticker, df in raw_data.items():

            # Coverage check
            coverage = len(df) / n_union
            if coverage < self._min_coverage:
                reason = (f"coverage {coverage:.1%} < {self._min_coverage:.1%} "
                          f"({len(df)} of {n_union} expected trading days)")
                logger.warning("[quality] dropping %s: %s", ticker, reason)
                report.dropped[ticker] = reason
                continue

            # Price sanity check
            if (df["close"] <= 0).any():
                n_bad = (df["close"] <= 0).sum()
                reason = f"{n_bad} rows with zero or negative close price"
                logger.warning("[quality] dropping %s: %s", ticker, reason)
                report.dropped[ticker] = reason
                continue

            clean[ticker] = df
            report.passed.append(ticker)

        # 3. Minimum tickers check
        if len(clean) < self._min_tickers:
            raise ValueError(
                f"only {len(clean)} tickers passed quality checks "
                f"(minimum {self._min_tickers}). dropped: {report.dropped}"
            )

        # 4. Common index length check
        common = clean[report.passed[0]].index
        for t in report.passed[1:]:
            common = common.intersection(clean[t].index)
        common = common.sort_values()

        report.common_days = len(common)
        if len(common) > 0:
            report.common_start = str(common[0].date())
            report.common_end = str(common[-1].date())

        if len(common) < self._min_common_days:
            raise ValueError(
                f"common date index has only {len(common)} days "
                f"(minimum {self._min_common_days}). "
                f"check that tickers overlap on the requested date range."
            )

        # Log summary
        logger.info(
            "[quality] universe: %d tickers passed, %d dropped. "
            "common index: %d trading days (%s to %s)",
            len(report.passed), len(report.dropped),
            report.common_days, report.common_start, report.common_end,
        )
        if report.dropped:
            logger.info("[quality] dropped tickers: %s", report.dropped)

        return clean
