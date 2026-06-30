"""Data sources for the training pipeline.

Single entry point: load_universe(data_source, seed) returns a dict of
{ticker: OHLCV DataFrame} regardless of which underlying source produced
the data. Train_units call this function once and never know whether they
got synthetic or yfinance data.

CACHING: yfinance downloads are cached at module level by (tickers, start_date,
end_date). All 87 jobs in one container process share the same download.
Synthetic data is NOT cached because it is seed-dependent and fast to generate.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.common.config.data_source import (
    DataSourceConfig, SyntheticDataConfig, YahooFinanceDataConfig,
)

logger = logging.getLogger(__name__)

# Module-level cache for yfinance downloads.
# Key: (tickers_tuple, start_date, end_date) -> dict[ticker -> DataFrame]
# Populated on first download, reused by every subsequent job in this process.
_yfinance_cache: dict[tuple, dict[str, pd.DataFrame]] = {}


def load_universe(
    data_source: DataSourceConfig,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    """Dispatch to the correct data loader based on the source type.

    Arguments
    ---------
    data_source: SyntheticDataConfig or YahooFinanceDataConfig
    seed: used only for synthetic data. ignored for yfinance.

    Returns
    -------
    dict[ticker -> DataFrame with columns open, high, low, close, volume]
    """
    if isinstance(data_source, SyntheticDataConfig):
        from src.common.data.synthetic import generate_synthetic_universe
        return generate_synthetic_universe(
            num_tickers=data_source.num_tickers,
            num_days=data_source.num_days,
            seed=seed,
            start_date=data_source.start_date,
        )

    if isinstance(data_source, YahooFinanceDataConfig):
        cache_key = (tuple(data_source.tickers), data_source.start_date, data_source.end_date)
        if cache_key not in _yfinance_cache:
            logger.info("[data] downloading yfinance universe (first job, will cache for this run)")
            from src.common.data.yahoofinance import load_yahoofinance_universe
            _yfinance_cache[cache_key] = load_yahoofinance_universe(
                tickers=list(data_source.tickers),
                start_date=data_source.start_date,
                end_date=data_source.end_date,
            )
        else:
            logger.debug("[data] using cached yfinance universe (%d tickers)", len(_yfinance_cache[cache_key]))
        return _yfinance_cache[cache_key]

    raise ValueError(f"unknown data source: {type(data_source).__name__}")
