"""Training loss strategies, one per task design.

WHY THIS IS A STRATEGY AND NOT A CONFIG STRING
----------------------------------------------
The loss is currently `F.l1_loss` hardcoded in four trainers, and validation
independently hardcodes the same metric as `(pred - y).abs()`. Those two facts
have to move together: training on QLIKE while early stopping on MAE would
select checkpoints against an objective the model was never optimising. A
strategy object carries both the training loss and the validation reduction, so
they cannot be changed independently by accident.

THE CLOSED FORM THAT MAKES QLIKE SAFE
-------------------------------------
QLIKE (Patton, 2011) in variance space is

    QLIKE(vp, vt) = vt/vp - log(vt/vp) - 1

Applied naively to a volatility prediction it divides by that prediction, which
is where every numerical failure comes from. In the August 2 parameterisation
the division disappears analytically. With

    y_hat  = model output          (log ratio, real valued)
    level  = RV_trail * exp(y_hat) (recovered volatility forecast)
    vp     = level^2,  vt = RV_fwd^2

then

    d = log(vt) - log(vp)
      = 2*(log RV_fwd - log RV_trail) - 2*y_hat
      = 2*(y - y_hat)

RV_trail cancels exactly. So

    QLIKE = exp(d) - d - 1,   d = 2*(y - y_hat)

is a pure function of the residual in log space. No division by a prediction,
no epsilon, no floor, and no dependence on the trailing volatility at all.
Verified equal to the literal variance-space form to 5.3e-15 over 500 random
cases.

WHY QLIKE AND NOT MAE
---------------------
MAE is minimised by the conditional median. Realised volatility over five days
is a noisy proxy for latent volatility, and its conditional distribution is
right skewed, so the median sits well below the mean. Combined with inputs
stripped of cross-sectional level, the median-seeking loss made a single pooled
number optimal for all 326 stocks. QLIKE is minimised by the conditional mean
of variance, which is verified by test: on lognormal draws the minimiser lands
on E[variance] 2.0555 rather than median[variance] 0.9986.

QLIKE is also asymmetric in the right direction for this task. It penalises
under-prediction of variance much harder than over-prediction, because the
vt/vp term grows without bound as the forecast goes to zero while the log term
only grows logarithmically.

THE OVERFLOW GUARD, AND WHY IT IS A CLAMP ON d
----------------------------------------------
exp(d) overflows float32 at d slightly above 88. Three guards were measured and
two of them are traps:

  - No guard at all: gradient -inf and loss NaN once d exceeds the range. A job
    dies silently four days into a run.
  - Clamping only the exp argument, leaving the linear -d term unclamped:
    the gradient SIGN INVERTS in the saturated region. The optimiser pushes
    confidently the wrong way and nothing looks wrong. This is the formulation
    a careful reader reaches for first, and it is the dangerous one.
  - Clamping d consistently across the whole expression: gradient goes to
    exactly zero beyond the bound. That is a dead zone, but a bounded and
    detectable one.

The third is used, with the bound set at 30. d = 30 means the forecast is wrong
by a factor of exp(15), about 3.3 million, in volatility. Real labels live in
roughly [-3, 3], so d lives in roughly [-6, 6] and the bound is five times
outside anything the data can produce. If it ever binds, the run is already
lost and the operator needs to know, so binds are counted and exposed rather
than swallowed.

Gradient clipping at the optimiser is the primary control and the clamp is the
backstop; the clamp exists so a single pathological step cannot NaN a job.
"""
from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F

# d = 2 * (y - y_hat). See the module docstring for why 30 and why the clamp is
# applied to the whole expression rather than to the exponential alone.
QLIKE_LOG_RATIO_CLAMP = 30.0


class LossStrategy(Protocol):
    """Training objective plus the matching validation reduction.

    `__call__` is the value optimised. `validation_error` is the scalar that
    early stopping and sweep-winner selection compare across epochs. They are
    carried together so a task design cannot end up training on one objective
    and selecting on another.
    """

    @property
    def name(self) -> str: ...

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor: ...

    def validation_error(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor: ...


class MAELoss:
    """August 1: mean absolute error, the registered Thesis A loss.

    Identical to the `F.l1_loss(pred, y)` currently inline in the four
    trainers, and to the `(pred - y).abs()` reduction in their `validate`
    methods, so routing the August 1 path through this object changes no
    number.
    """

    @property
    def name(self) -> str:
        return "mae"

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(pred, target)

    def validation_error(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        return (pred - target).abs()


class QLIKELogRatioLoss:
    """August 2 primary: QLIKE, expressed on the log-ratio residual.

    loss(y_hat, y) = mean( exp(d) - d - 1 ),  d = clamp(2 * (y - y_hat), +/-C)

    Equivalent to variance-space QLIKE on the recovered absolute level forecast,
    with the trailing volatility cancelling exactly. See the module docstring.
    """

    def __init__(self, clamp: float = QLIKE_LOG_RATIO_CLAMP) -> None:
        self._clamp = float(clamp)
        self._clamp_binds = 0

    @property
    def name(self) -> str:
        return "qlike_log_ratio"

    @property
    def clamp(self) -> float:
        return self._clamp

    @property
    def clamp_binds(self) -> int:
        """How many elements have ever hit the overflow guard.

        Non-zero means at least one prediction was wrong by a factor of
        exp(clamp/2) in volatility. Reported rather than silently absorbed.
        """
        return self._clamp_binds

    def _d(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raw = 2.0 * (target - pred)
        if self._clamp > 0:
            binds = int((raw.detach().abs() > self._clamp).sum().item())
            if binds:
                self._clamp_binds += binds
            return torch.clamp(raw, min=-self._clamp, max=self._clamp)
        return raw

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        d = self._d(pred, target)
        return (torch.exp(d) - d - 1.0).mean()

    def validation_error(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        # Per-element QLIKE, not a mean, so the caller can concatenate across
        # days before reducing. Matches the shape contract of MAELoss.
        d = self._d(pred, target)
        return torch.exp(d) - d - 1.0


class MSELogLoss:
    """August 2 robustness report: squared error in log space.

    Squared error on the log-ratio residual. Reported alongside QLIKE so a
    result that depends on the choice of proper loss is visible as such. Not
    the primary metric and not tested in the hypothesis family.
    """

    @property
    def name(self) -> str:
        return "mse_log"

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred, target)

    def validation_error(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        return (pred - target) ** 2


def qlike_from_levels(
    pred_vol: torch.Tensor, target_vol: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:
    """Literal variance-space QLIKE on absolute volatility forecasts.

    Used for two things and neither of them is training: to prove by test that
    `QLIKELogRatioLoss` is the same function, and to report pooled QLIKE on the
    recovered level forecast so the two experiments can be placed side by side
    on a common metric.

    The epsilon here is a guard for reporting only. It never enters a gradient,
    which is precisely why the training path uses the closed form instead.
    """
    vp = torch.clamp(pred_vol, min=eps) ** 2
    vt = torch.clamp(target_vol, min=eps) ** 2
    ratio = vt / vp
    return ratio - torch.log(ratio) - 1.0
