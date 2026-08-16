"""Feature engineering proofs, promoted from the 16 August walkthrough.

These execute the REAL compute_features_and_target against synthetic OHLCV and
assert the five properties the thesis claims: the target is exactly the next
five days' realised volatility, no feature can see the future, the target
responds only to its own window, the z-score is trailing, and Garman-Klass
matches the published formula. Only numpy and pandas are needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common.data.features import compute_features_and_target


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(42)
    n = 300
    days = pd.bdate_range("2020-01-01", periods=n)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=days)
    open_ = close.shift(1).fillna(100.0) * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, n)))
    vol = pd.Series(rng.integers(1_000_000, 5_000_000, n).astype(float), index=days)
    ohlcv = pd.DataFrame({"open": open_, "high": high, "low": low,
                          "close": close, "volume": vol})
    return days, ohlcv, compute_features_and_target(ohlcv)


def test_target_is_exactly_next_five_days_realised_vol(panel):
    days, ohlcv, out = panel
    log_ret = np.log(ohlcv["close"] / ohlcv["close"].shift(1))
    for t in out.index[:200]:
        pos = days.get_loc(t)
        manual = np.sqrt(np.nansum(log_ret.iloc[pos + 1: pos + 6] ** 2))
        assert np.isclose(out.loc[t, "target"], manual, atol=1e-12)


def test_no_feature_sees_the_future(panel):
    days, ohlcv, out = panel
    rng = np.random.default_rng(7)
    cut = 200
    o2 = ohlcv.copy()
    o2.iloc[cut + 1:] = o2.iloc[cut + 1:] * rng.uniform(0.5, 2.0, (len(days) - cut - 1, 1))
    out2 = compute_features_and_target(o2)
    common = out.index.intersection(out2.index)
    common = common[common <= days[cut]]
    feat_cols = [c for c in out.columns if c != "target"]
    diff = (out.loc[common, feat_cols] - out2.loc[common, feat_cols]).abs().max().max()
    assert diff == 0.0, "a feature at or before the cut moved when only the future changed"


def test_target_responds_only_to_its_own_window(panel):
    days, ohlcv, out = panel
    rng = np.random.default_rng(7)
    cut = 200
    o2 = ohlcv.copy()
    o2.iloc[cut + 1:] = o2.iloc[cut + 1:] * rng.uniform(0.5, 2.0, (len(days) - cut - 1, 1))
    out2 = compute_features_and_target(o2)
    common = out.index.intersection(out2.index)
    touched = out.loc[common, "target"] != out2.loc[common, "target"]
    first = days.get_loc(touched[touched].index.min())
    assert first == cut + 1 - 5, (
        "the earliest target allowed to change is the one whose 5-day window "
        "first reaches the perturbation")


def test_zscore_window_is_trailing(panel):
    days, ohlcv, out = panel
    log_ret = np.log(ohlcv["close"] / ohlcv["close"].shift(1))
    z = (log_ret - log_ret.rolling(60).mean()) / log_ret.rolling(60).std()
    t = out.index[100]
    assert np.isclose(out.loc[t, "log_return"], z.loc[t], atol=1e-10)


def test_garman_klass_matches_the_published_formula(panel):
    days, ohlcv, out = panel
    high, low, close, open_ = ohlcv["high"], ohlcv["low"], ohlcv["close"], ohlcv["open"]
    gk = np.sqrt(np.clip(0.5 * np.log(high / low) ** 2
                         - (2 * np.log(2) - 1) * np.log(close / open_) ** 2, 0, None))
    t = out.index[50]
    zm = gk.rolling(60).mean().loc[t]
    zs = gk.rolling(60).std().loc[t]
    recovered = out.loc[t, "garman_klass_vol"] * zs + zm
    assert np.isclose(recovered, gk.loc[t], atol=1e-10)
