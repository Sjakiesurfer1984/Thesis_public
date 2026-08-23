"""TaskDesign: the one object that names an experiment's task specification.

WHY THE THREE CHOICES ARE BOUND TOGETHER
----------------------------------------
Target, feature set, loss and output head are not four independent switches.
They are one decision with four consequences, and the couplings are hard:

  - The log-ratio target is negative roughly half the time, so it REQUIRES a
    real-valued output head. A Softplus head cannot represent the label at all.
  - QLIKE's closed form is only available in the log-ratio parameterisation.
    Applied to an absolute volatility prediction it divides by that prediction
    and the numerical failures come straight back.
  - The three-part feature set exists to restore the cross-sectional level that
    a median-seeking loss cannot exploit anyway. Adding it without changing the
    loss fixes half the problem and proves nothing.

Exposing these as four YAML keys would let an operator combine them into
designs that are silently broken, and every such combination would look like a
legitimate experiment in the manifest. `TaskDesign` makes the valid
combinations a closed set of two, selected by one key.

SELECTION
---------
`task_design: august1 | august2` in the model config. `august1` is the default
so that every existing config file keeps its current behaviour with no edit,
which is what keeps the registered protocol executable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from src.common.data.feature_sets import (
    FeatureSet,
    ThreePartFeatureSet,
    ZScoreFeatureSet,
)
from src.common.data.targets import (
    AbsoluteVolatilityTarget,
    LogRatioTarget,
    TargetStrategy,
)
from src.common.training.losses import (
    LossStrategy,
    MAELoss,
    QLIKELogRatioLoss,
)


@dataclass(frozen=True)
class TaskDesign:
    """A complete, internally consistent task specification.

    Frozen because a task design is an identity, not a mutable setting: two
    jobs carrying the same design name must have run the same experiment.
    """

    name: str
    features: FeatureSet
    target: TargetStrategy
    #: A factory rather than an instance. Loss objects carry per-run state (the
    #: QLIKE clamp-bind counter), so each job must get its own.
    make_loss: Callable[[], LossStrategy]

    #: True when the output head must be real-valued. The August 1 tiers end in
    #: Softplus; a design whose label goes negative cannot use them unchanged.
    #: Read by the model builders so the coupling is enforced in code, not by a
    #: line in a document.
    requires_real_valued_head: bool

    @property
    def feature_names(self) -> list[str]:
        return list(self.features.feature_names)

    @property
    def in_dim(self) -> int:
        """Input width the models must be configured with for this design."""
        return len(self.features.feature_names)

    @property
    def carried_columns(self) -> tuple[str, ...]:
        """Non-feature columns the trainer must carry to evaluation."""
        return tuple(self.target.carried_columns)

    def build_panel(
        self, universe: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """Features, target and carried columns for every stock.

        Two phases, because the cross-sectional feature cannot be computed one
        stock at a time and the NaN drop must happen after it, not before. See
        `feature_sets.FeatureSet` for why that ordering matters.
        """
        staged: dict[str, pd.DataFrame] = {}
        for ticker, ohlcv in universe.items():
            features = self.features.build_per_ticker(ohlcv)
            target = self.target.build(_log_return_of(ohlcv))
            staged[ticker] = features.join(target)
        return self.features.finalise_panel(staged)


def _log_return_of(ohlcv: pd.DataFrame) -> pd.Series:
    """Log return, computed identically to the feature builder.

    Kept as one expression used by both the feature path and the target path so
    the two cannot diverge. Deliberately not imported from the feature module's
    output frame, because that frame is z-scored and the target needs the raw
    series.
    """
    import numpy as np

    close = ohlcv["close"]
    return np.log(close / close.shift(1))


AUGUST_1 = TaskDesign(
    name="august1",
    features=ZScoreFeatureSet(),
    target=AbsoluteVolatilityTarget(horizon_days=5),
    make_loss=MAELoss,
    requires_real_valued_head=False,
)

AUGUST_2 = TaskDesign(
    name="august2",
    features=ThreePartFeatureSet(),
    target=LogRatioTarget(horizon_days=5),
    make_loss=QLIKELogRatioLoss,
    requires_real_valued_head=True,
)

TASK_DESIGNS: dict[str, TaskDesign] = {
    AUGUST_1.name: AUGUST_1,
    AUGUST_2.name: AUGUST_2,
}

DEFAULT_TASK_DESIGN = AUGUST_1.name


def get_task_design(name: str | None) -> TaskDesign:
    """Resolve a task design by name.

    None resolves to August 1, so a config written before this key existed
    keeps its registered behaviour. An unknown name is an error rather than a
    fallback: silently running the wrong task design is the failure mode this
    whole module exists to prevent.
    """
    key = (name or DEFAULT_TASK_DESIGN).strip().lower()
    if key not in TASK_DESIGNS:
        raise ValueError(
            f"unknown task_design {name!r}. known designs: "
            f"{sorted(TASK_DESIGNS)}. this is not defaulted on purpose: a "
            f"typo here would run a different experiment and record it under "
            f"the name you meant."
        )
    return TASK_DESIGNS[key]
