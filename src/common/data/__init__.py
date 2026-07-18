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
    ParquetPanelDataConfig,
    YahooFinanceDataConfig,
)

__all__ = ["load_universe"]

# Module-level cache for yfinance downloads, keyed on (tickers, start, end).
# Every job in one container process shares the same download instead of
# each of the smoke-test jobs hitting Yahoo's API again. Populated on the
# first job, reused by the rest.
_yfinance_cache: dict[tuple, dict[str, pd.DataFrame]] = {}

# Same caching rationale for the parquet panel: one read per container process,
# shared across every job in that process rather than re-reading the file.
_parquet_cache: dict[tuple, dict[str, pd.DataFrame]] = {}


def load_universe(config: DataSourceConfig, seed: int) -> dict[str, pd.DataFrame]:
    """Return {ticker: OHLCV DataFrame} for the given data source config.

    seed is accepted for interface stability across sources but is not used
    by the yfinance source (real data is deterministic).
    """
    if isinstance(config, ParquetPanelDataConfig):
        cache_key = (config.panel_path, config.constituents_path,
                     config.start_date, config.end_date)
        if cache_key not in _parquet_cache:
            import logging
            logging.getLogger(__name__).info(
                "loading parquet survivor panel from %s (first job; caching for this run)",
                config.panel_path,
            )
            _parquet_cache[cache_key] = _load_parquet_panel_universe(config)
        return _parquet_cache[cache_key]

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


def _load_parquet_panel_universe(
    config: ParquetPanelDataConfig,
) -> dict[str, pd.DataFrame]:
    """Turn the rectangular survivor panel parquet into {ticker: OHLCV frame}.

    The panel is one long DataFrame keyed by (permno, date). This splits it
    into one OHLCV frame per stock, indexed by date, exactly matching the
    contract every other source obeys: columns open/high/low/close/volume and
    a DatetimeIndex. permno is mapped to its ticker via the constituents file
    when available, so downstream labels (and the attention instrumentation)
    read as tickers rather than opaque numeric ids.
    """
    import logging

    logger = logging.getLogger(__name__)

    panel = pd.read_parquet(config.panel_path)
    required = {"permno", "date", "open", "high", "low", "close", "volume"}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(
            f"parquet panel {config.panel_path} is missing columns: {sorted(missing)}"
        )

    # normalise dtypes: the WRDS pull uses pandas nullable Int64/Float64; cast
    # to plain numpy floats so torch and numpy downstream never see pd.NA.
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    for col in ("open", "high", "low", "close", "volume"):
        panel[col] = pd.to_numeric(panel[col], errors="coerce").astype("float64")

    # inclusive date window
    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date)
    panel = panel[(panel["date"] >= start) & (panel["date"] <= end)]

    # permno -> ticker mapping
    permno_to_ticker: dict[int, str] = {}
    if config.constituents_path:
        cons = pd.read_parquet(config.constituents_path)
        if {"permno", "ticker"}.issubset(cons.columns):
            permno_to_ticker = {
                int(p): str(t)
                for p, t in zip(cons["permno"], cons["ticker"])
                if pd.notna(t)
            }
        else:
            logger.warning(
                "constituents file %s lacks permno/ticker columns; using permno keys",
                config.constituents_path,
            )

    universe: dict[str, pd.DataFrame] = {}
    for permno, group in panel.groupby("permno", sort=True):
        key = permno_to_ticker.get(int(permno), str(int(permno)))
        frame = (
            group.set_index("date")[["open", "high", "low", "close", "volume"]]
            .sort_index()
        )
        if frame[["open", "high", "low", "close"]].isna().all(axis=None):
            logger.warning("permno %s (%s) had only null OHLCV; skipping", permno, key)
            continue
        universe[key] = frame

    # optional cap for fast local plumbing tests: keep the first N tickers
    # alphabetically so the subset is deterministic across runs.
    if config.max_stocks is not None and len(universe) > config.max_stocks:
        kept = sorted(universe)[: config.max_stocks]
        universe = {k: universe[k] for k in kept}
        logger.info("parquet panel capped to %d stocks for this run", len(universe))

    if not universe:
        raise ValueError(
            f"parquet panel {config.panel_path} yielded no usable stocks in "
            f"window {config.start_date} .. {config.end_date}."
        )

    logger.info("parquet panel loaded: %d stocks, %d trading days",
                len(universe), panel["date"].nunique())
    return universe
