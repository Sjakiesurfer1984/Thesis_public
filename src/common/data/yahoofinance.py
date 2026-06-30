"""yfinance OHLCV loader with data quality validation.

Returns the same shape as the synthetic loader: dict[ticker -> DataFrame]
with lowercase columns open, high, low, close, volume. The DataQualityChecker
runs immediately after download and drops any ticker that fails coverage,
price sanity, or date range checks before returning. Raises ValueError if
the remaining universe is too small to train on.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.common.data.quality import DataQualityChecker

logger = logging.getLogger(__name__)


def load_yahoofinance_universe(
    tickers: list[str],
    start_date: str,
    end_date: str,
    min_coverage_pct: float = 0.90,
    min_common_days: int = 200,
    min_tickers: int = 2,
) -> dict[str, pd.DataFrame]:
    """Download OHLCV via yfinance, validate quality, return clean universe.

    Arguments
    ---------
    tickers: list of ticker symbols (e.g. ["AAPL", "MSFT"]).
    start_date, end_date: ISO date strings.
    min_coverage_pct: minimum fraction of union trading days a ticker must have.
    min_common_days: minimum common date index length after filtering.
    min_tickers: minimum number of tickers that must survive quality checks.

    Returns
    -------
    dict[ticker -> DataFrame] with columns: open, high, low, close, volume.
    Only tickers that passed all quality checks.

    Raises
    ------
    ValueError if the clean universe is too small to train on.
    """
    import yfinance as yf

    # --- download ---
    raw: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        logger.info("[yfinance] downloading %s (%s to %s)", ticker, start_date, end_date)
        df = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )
        if df.empty:
            logger.warning("[yfinance] no data for %s, skipping", ticker)
            continue

        # Flatten any MultiIndex columns yfinance occasionally returns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        raw[ticker] = df
        logger.info("[yfinance] %s: %d bars", ticker, len(df))

    logger.info("[yfinance] downloaded %d of %d requested tickers", len(raw), len(tickers))

    # --- quality checks ---
    checker = DataQualityChecker(
        min_coverage_pct=min_coverage_pct,
        min_common_days=min_common_days,
        min_tickers=min_tickers,
    )
    return checker.check_and_filter(raw)
