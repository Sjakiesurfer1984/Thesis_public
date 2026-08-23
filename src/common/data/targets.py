"""Target construction strategies, one per task design.

WHY A STRATEGY AND NOT AN IF-STATEMENT
--------------------------------------
The August 1 and August 2 experiments differ in what the model is asked to
predict. That difference has to coexist in one codebase, because August 1 is
the registered protocol and must remain executable byte-for-byte after
August 2 exists. A branch inside `compute_features_and_target` would make the
two task designs share a function body, and any later edit would silently
change both. A Strategy keeps them as separate objects selected by
configuration, so the August 1 path is closed to modification.

THE TWO TARGETS
---------------
`AbsoluteVolatilityTarget` (August 1). Forward 5-day realised volatility at
origin t, computed over days t+1 .. t+5. This reproduces the arithmetic that
was inline in `features.py` and is the registered Thesis A target.

`LogRatioTarget` (August 2). The log ratio of forward to trailing realised
volatility:

    RV_fwd(t)   = sqrt( sum_{k=1..H} r_{t+k}^2 )     forward,  days t+1 .. t+H
    RV_trail(t) = sqrt( sum_{k=0..H-1} r_{t-k}^2 )   trailing, days t-H+1 .. t
    y(t)        = log( RV_fwd(t) / RV_trail(t) )

Both components are needed at evaluation time, so `LogRatioTarget` also emits
`trailing_rv` as a carried column. That is not a model input; it is the
constant that converts the model's output back into an absolute volatility
forecast:

    RV_fwd_hat(t) = RV_trail(t) * exp( y_hat(t) )

RV_trail(t) is fully observed at origin t, so the recovery introduces no
information the model did not have. The ratio is an internal learning
representation, not the deliverable. The deliverable is an absolute per-stock
volatility forecast in the same units as August 1.

INFORMATION SET
---------------
y(t) depends only on returns in [t-H+1, t+H]. The trailing side uses
`rolling(H).sum()` which at position t covers t-H+1 .. t, all observable at
origin t. The forward side is shifted so it covers t+1 .. t+H, which is the
quantity being forecast. Nothing outside that window enters the label. This is
asserted by a perturbation test rather than by this comment.

THE SIGN PROBLEM THIS TARGET CREATES
------------------------------------
y(t) is negative whenever volatility falls over the forecast window, which is
roughly half the time. Any model predicting y directly therefore needs a
real-valued output head. The August 1 models end in Softplus, which is
strictly positive, so the August 2 task design also requires the head change
recorded in the pre-registration. That coupling is deliberate and is the
reason the two designs are selected together as one `TaskDesign` object rather
than as independent switches.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

# Realised volatility can be exactly zero for a stock whose closes do not move
# across the whole window. log(0) is -inf, which would poison the label and any
# level feature derived from it. Rows where the trailing window is degenerate
# are dropped rather than floored, because flooring would invent a volatility
# the data does not support. The epsilon below is only a strict-positivity
# test, not a replacement value.
_POSITIVE_EPS = 1e-12


class TargetStrategy(Protocol):
    """Builds the prediction target from one stock's OHLCV history.

    Implementations return a frame indexed like `ohlcv` containing at least a
    `target` column, plus any carried columns the evaluator needs. NaN rows are
    left in place; dropping is the panel builder's job, because a
    cross-sectional feature cannot be computed after rows have been dropped
    unevenly across stocks.
    """

    #: Columns this strategy emits besides `target`. Carried through to the
    #: trainer but never presented to the model as an input feature.
    carried_columns: tuple[str, ...]

    @property
    def name(self) -> str: ...

    def build(self, log_return: pd.Series) -> pd.DataFrame: ...


class AbsoluteVolatilityTarget:
    """August 1: forward 5-day realised volatility, in level form.

    Reproduces exactly the arithmetic previously inline in
    `compute_features_and_target`, including the shift convention:

        forward_sq = log_return.shift(-1) ** 2
        target     = sqrt( forward_sq.rolling(H).sum().shift(-(H - 1)) )

    A regression test asserts equality against the original implementation, so
    this class cannot drift away from the registered protocol unnoticed.
    """

    carried_columns: tuple[str, ...] = ()

    def __init__(self, horizon_days: int = 5) -> None:
        self._horizon = int(horizon_days)

    @property
    def name(self) -> str:
        return "absolute_volatility"

    @property
    def horizon_days(self) -> int:
        return self._horizon

    def build(self, log_return: pd.Series) -> pd.DataFrame:
        h = self._horizon
        forward_sq_returns = log_return.shift(-1) ** 2
        target = np.sqrt(forward_sq_returns.rolling(h).sum().shift(-(h - 1)))
        return pd.DataFrame({"target": target}, index=log_return.index)


class LogRatioTarget:
    """August 2: log ratio of forward to trailing realised volatility.

    Emits `target` (the label y) and `trailing_rv` (the carried constant that
    recovers the absolute level at inference).

    Both realised volatilities are square roots of sums of squared log returns,
    matching the estimator August 1 uses, so the only change is the framing of
    the quantity to be predicted, not how volatility itself is measured.
    """

    carried_columns: tuple[str, ...] = ("trailing_rv",)

    def __init__(self, horizon_days: int = 5) -> None:
        self._horizon = int(horizon_days)

    @property
    def name(self) -> str:
        return "log_ratio"

    @property
    def horizon_days(self) -> int:
        return self._horizon

    def build(self, log_return: pd.Series) -> pd.DataFrame:
        h = self._horizon
        sq = log_return**2

        # Forward: days t+1 .. t+h. Same convention as August 1, so the two
        # designs forecast the identical quantity and differ only in framing.
        forward_rv = np.sqrt(sq.shift(-1).rolling(h).sum().shift(-(h - 1)))

        # Trailing: days t-h+1 .. t. rolling(h).sum() at position t already
        # ends at t, so no shift is applied and nothing after t is touched.
        trailing_rv = np.sqrt(sq.rolling(h).sum())

        # A zero or missing trailing volatility makes the ratio undefined. Mark
        # those rows NaN so the panel builder drops them, rather than floor them
        # and manufacture a label.
        safe_trailing = trailing_rv.where(trailing_rv > _POSITIVE_EPS)
        safe_forward = forward_rv.where(forward_rv > _POSITIVE_EPS)

        target = np.log(safe_forward / safe_trailing)

        return pd.DataFrame(
            {"target": target, "trailing_rv": safe_trailing},
            index=log_return.index,
        )

    @staticmethod
    def recover_level(
        y_hat: np.ndarray | pd.Series,
        trailing_rv: np.ndarray | pd.Series,
    ) -> np.ndarray:
        """Convert model output back to an absolute volatility forecast.

        RV_fwd_hat = RV_trail * exp(y_hat)

        Exact inverse of `build`: applying this to the true label reproduces the
        forward realised volatility to floating-point precision. Asserted by
        test rather than claimed here.
        """
        return np.asarray(trailing_rv) * np.exp(np.asarray(y_hat))
