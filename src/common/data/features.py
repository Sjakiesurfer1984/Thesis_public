"""Feature engineering and target construction, shared by every data source.

This is the real feature pipeline, not tied to any particular data source. It
takes raw OHLCV and produces the six model input features plus the prediction
target, exactly as specified in the thesis methodology (Section 3.2.3):

  Features (per stock, per day):
    log_return            log(close_t / close_{t-1})
    garman_klass_vol      Garman-Klass intraday volatility estimator
    volume                raw volume (z-scored below)
    rolling_hist_vol_20d  20-day rolling std of log returns
    sma_ratio_5d          close / 5-day simple moving average
    sma_ratio_20d         close / 20-day simple moving average

  Normalisation: 60-day rolling per-stock z-score.
  Target: 5-day forward realised volatility.

(Previously this lived in a module called synthetic.py, which was misleading:
none of this is synthetic. It applies identically to real yfinance data and,
later, the full WRDS survivor universe.)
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


def compute_features_and_target(
    ohlcv: pd.DataFrame,
    forward_horizon_days: int = 5,
) -> pd.DataFrame:
    """Compute the 6 features, apply the 60-day rolling per-stock z-score, and
    compute the 5-day forward realised volatility target. Rows without enough
    history (normalisation window) or lookahead (forward target window) are
    dropped, as they must be for any real run.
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

    # target: 5-day forward realised volatility
    forward_sq_returns = log_return.shift(-1) ** 2
    target = np.sqrt(
        forward_sq_returns.rolling(forward_horizon_days).sum().shift(-(forward_horizon_days - 1))
    )

    result = normalised.copy()
    result["target"] = target
    return result.dropna()
