"""Synthetic OHLCV generator for local testing.

Produces data shaped exactly like the real pipeline expects: same six
features, same formulas, same target. The only thing fake is the price
series itself (a random walk), not the feature engineering. Swapping this
for real yfinance data later means changing the price source, nothing about
feature computation or downstream code changes.

Feature formulas and the 60-day rolling z-score normalisation window are
taken directly from the thesis methodology (Section 3.2.3), not approximated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "log_return",
    "garman_klass_vol",
    "volume",
    "rolling_hist_vol_20d",
    "sma_ratio_5d",
    "sma_ratio_20d",
]

NORMALISATION_WINDOW_DAYS = 60  # matches the checkpoint cadence, per the thesis


def generate_synthetic_universe(
    num_tickers: int,
    num_days: int,
    seed: int = 0,
    start_date: str = "2018-01-01",
) -> dict[str, pd.DataFrame]:
    """Returns {ticker: DataFrame with columns open, high, low, close, volume},
    one entry per synthetic ticker.

    Indexed by a REAL business-day DatetimeIndex anchored at start_date, so
    the date-bounded train/val/test slicing in DataModule works identically
    for synthetic and real data with no special-casing anywhere. (The
    original generator used an integer RangeIndex; the pipeline's date-aware
    walk-forward split needs a genuine calendar, which is what
    data_source.py's SyntheticDataConfig documents.)
    """
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(start=start_date, periods=num_days)
    universe: dict[str, pd.DataFrame] = {}

    for i in range(num_tickers):
        ticker = f"SYN{i:03d}"
        daily_vol = rng.uniform(0.01, 0.03)
        log_returns = rng.normal(loc=0.0002, scale=daily_vol, size=num_days)
        close = 100.0 * np.exp(np.cumsum(log_returns))

        intraday_range = np.abs(rng.normal(loc=0.0, scale=daily_vol * 0.6, size=num_days))
        high = close * (1 + intraday_range)
        low = close * (1 - intraday_range)
        open_ = low + (high - low) * rng.uniform(0.2, 0.8, size=num_days)
        volume = rng.lognormal(mean=14.0, sigma=0.4, size=num_days)

        universe[ticker] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=index,
        )

    return universe


def compute_features_and_target(
    ohlcv: pd.DataFrame,
    forward_horizon_days: int = 5,
) -> pd.DataFrame:
    """Computes the 6 raw features, applies the 60-day rolling per-stock
    z-score, and computes the 5-day forward realised volatility target.
    Rows without enough history (normalisation window) or lookahead
    (forward target window) are dropped, as they must be for any real run.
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

    rolling_hist_vol_20d = log_return.rolling(20).std()
    sma_ratio_5d = close / close.rolling(5).mean()
    sma_ratio_20d = close / close.rolling(20).mean()

    raw = pd.DataFrame(
        {
            "log_return": log_return,
            "garman_klass_vol": garman_klass_vol,
            "volume": volume,
            "rolling_hist_vol_20d": rolling_hist_vol_20d,
            "sma_ratio_5d": sma_ratio_5d,
            "sma_ratio_20d": sma_ratio_20d,
        }
    )

    # rolling 60-day per-stock z-score, matching the thesis normalisation spec
    rolling_mean = raw.rolling(NORMALISATION_WINDOW_DAYS).mean()
    rolling_std = raw.rolling(NORMALISATION_WINDOW_DAYS).std()
    normalised = (raw - rolling_mean) / rolling_std.replace(0.0, np.nan)

    # target: 5-day forward realised volatility, sqrt(sum of squared forward returns)
    forward_sq_returns = log_return.shift(-1) ** 2
    target = np.sqrt(
        forward_sq_returns.rolling(forward_horizon_days).sum().shift(-(forward_horizon_days - 1))
    )

    result = normalised.copy()
    result["target"] = target
    return result.dropna()
