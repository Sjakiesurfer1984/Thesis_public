"""Data loading: turn a data source config into a universe of OHLCV frames.

load_universe is the single entry point the training pipeline calls. It is a
Factory: it dispatches on the data source config type and returns a uniform
dict[ticker -> OHLCV DataFrame]. Downstream code (feature engineering, graph
construction, training) never knows or cares where the data came from. Adding
a new source (e.g. a WRDS CSV loader for the full survivor universe) means
adding one branch here and one loader function; nothing downstream changes.

Every returned DataFrame has:
  - columns: open, high, low, close, volume
  - a real DatetimeIndex, so the date-bounded walk-forward split in
    DataModule works identically for every source.
"""
from __future__ import annotations

import pandas as pd

from src.common.config.data_source import (
    DataSourceConfig,
    YahooFinanceDataConfig,
)

__all__ = ["load_universe"]

# Module-level cache for yfinance downloads, keyed on (tickers, start, end).
# Every job in one container process shares the same download instead of
# each of the smoke-test jobs hitting Yahoo's API again. Populated on the
# first job, reused by the rest.
_yfinance_cache: dict[tuple, dict[str, pd.DataFrame]] = {}


def load_universe(config: DataSourceConfig, seed: int) -> dict[str, pd.DataFrame]:
    """Return {ticker: OHLCV DataFrame} for the given data source config.

    seed is accepted for interface stability across sources but is not used
    by the yfinance source (real data is deterministic).
    """
    if isinstance(config, YahooFinanceDataConfig):
        import logging
        cache_key = (tuple(config.tickers), config.start_date, config.end_date)
        if cache_key not in _yfinance_cache:
            logging.getLogger(__name__).info(
                "downloading yfinance universe (%d tickers, first job; caching for this run)",
                len(config.tickers),
            )
            _yfinance_cache[cache_key] = _load_yahoofinance_universe(config)
        else:
            logging.getLogger(__name__).info(
                "using cached yfinance universe (%d tickers)",
                len(_yfinance_cache[cache_key]),
            )
        return _yfinance_cache[cache_key]

    raise ValueError(f"unsupported data source config: {type(config).__name__}")


def _load_yahoofinance_universe(
    config: YahooFinanceDataConfig,
) -> dict[str, pd.DataFrame]:
    """Download OHLCV per ticker over [start_date, end_date] via yfinance.

    Returns {ticker: DataFrame with
    columns open, high, low, close, volume}, date-indexed. Tickers that come
    back empty (delisted, wrong symbol, no coverage in the window) are
    skipped with a warning rather than aborting the whole run, so a single
    bad symbol in a large survivor list cannot sink the experiment. The
    DataQualityChecker downstream applies the stricter coverage filtering.
    """
    import logging

    import yfinance as yf

    logger = logging.getLogger(__name__)

    universe: dict[str, pd.DataFrame] = {}
    for ticker in config.tickers:
        raw = yf.download(
            ticker,
            start=config.start_date,
            end=config.end_date,
            auto_adjust=True,       # adjusted OHLC (splits + dividends), per thesis
            progress=False,
        )
        if raw is None or raw.empty:
            logger.warning("yfinance returned no data for %s; skipping", ticker)
            continue

        # yfinance can return either flat or MultiIndex columns depending on
        # version and single vs multi ticker. Normalise to lower-case OHLCV.
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        frame = pd.DataFrame(
            {
                "open": raw["Open"],
                "high": raw["High"],
                "low": raw["Low"],
                "close": raw["Close"],
                "volume": raw["Volume"],
            }
        ).dropna()

        if frame.empty:
            logger.warning("%s had only null OHLCV in the window; skipping", ticker)
            continue

        universe[ticker] = frame

    if not universe:
        raise ValueError(
            "yfinance returned no usable data for any ticker. Check the ticker "
            f"list and the date range {config.start_date} .. {config.end_date}."
        )

    return universe
