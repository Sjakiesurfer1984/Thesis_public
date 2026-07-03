"""Experiment configuration: what to run.

Three experiment types, each with its own config class.

WalkForwardConfig now carries the FULL locked schedule, not just the test
window. This is the single source of truth for every date boundary used
anywhere in training:

    train_start .. train_end   -- Grid C/B tune on this window
    val_start   .. val_end     -- Grid C/B evaluate on this window
    test_start  .. test_end    -- Grid A walks forward across this window

Grid C and Grid B jobs always use [train_start, train_end] to train and
[val_start, val_end] to evaluate (thesis Section 3.6.1: "Hyperparameters
are tuned on the validation set"). Grid A jobs use an expanding window
from train_start up to the start of their test chunk, evaluated on that
chunk only. DataModule (train_data.py) is what actually slices the data
by these dates; this module just carries the locked numbers.

The checkpoint COUNT is computed by compute_num_checkpoints() using the
real NYSE trading calendar (not a calendar-day approximation), so it
reflects the actual number of trading days in the test window. This
number is DERIVED, never hardcoded, per the existing design principle.
If pandas_market_calendars is unavailable for some reason, a 252/365
calendar-day approximation is used as a fallback, with a loud warning,
since an approximation should never fail silently into "looks right".

If pandas_market_calendars is unavailable for some reason, a 252/365
calendar-day approximation is used as a fallback, with a loud warning,
since an approximation should never fail silently into "looks right".

NOTE on data sources: the data source is NOT carried by these config
classes. It comes from the single --data-source CLI flag in
run_experiment.py and is threaded through ExperimentRunner independently
of which grid a job belongs to. An earlier version of this module let
each experiment YAML carry its own inline data_source: section, but
ExperimentRunner never read it -- only the CLI flag's value was ever
used. That field has been removed rather than left as dead config that
looks like it does something.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WalkForwardConfig:
    """Grid A: the main walk-forward experiment. Also the single source of
    truth for the locked train/val/test date boundaries used by every grid.

    Checkpoint count is COMPUTED from walkforward_period_days and the
    test_start..test_end range via the real NYSE trading calendar. Never
    hardcoded.
    """
    type: str = "walkforward"
    seeds: dict = field(default_factory=dict)         # {tier: [seed0, seed1, ...]}
    walkforward_period_days: int = 60                 # retrain cadence (trading days)

    # Locked date boundaries (thesis Section 3.6.1). ISO dates, inclusive.
    train_start: str = "2014-01-01"
    train_end: str = "2019-12-31"
    val_start: str = "2020-01-01"
    val_end: str = "2021-12-31"
    test_start: str = "2022-01-03"
    test_end: str = "2024-12-31"


@dataclass(frozen=True)
class HyperparameterConfig:
    """Grid C: LR/dropout pilot sweep across all tiers."""
    type: str = "hyperparameter"
    learning_rate_grid: tuple = (0.0001, 0.0005, 0.001)
    dropout_grid: tuple = (0.1, 0.2, 0.3)
    tuning_seeds: tuple = (0, 1, 2)


@dataclass(frozen=True)
class ThresholdConfig:
    """Grid B: Tier 2 correlation threshold sweep."""
    type: str = "threshold"
    candidates: tuple = (0.2, 0.3, 0.4, 0.5, 0.6)
    tuning_seeds: tuple = (0, 1, 2)


ExperimentConfig = WalkForwardConfig | HyperparameterConfig | ThresholdConfig


def load_experiment_config(path: str) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    exp_type = raw.get("type", "walkforward")

    if exp_type == "walkforward":
        seeds_raw = raw.get("seeds", {})
        return WalkForwardConfig(
            seeds={int(k): list(v) for k, v in seeds_raw.items()},
            walkforward_period_days=int(raw.get("walkforward_period_days", 60)),
            train_start=str(raw.get("train_start", "2014-01-01")),
            train_end=str(raw.get("train_end", "2019-12-31")),
            val_start=str(raw.get("val_start", "2020-01-01")),
            val_end=str(raw.get("val_end", "2021-12-31")),
            test_start=str(raw.get("test_start", "2022-01-03")),
            test_end=str(raw.get("test_end", "2024-12-31")),
        )

    if exp_type == "hyperparameter":
        return HyperparameterConfig(
            learning_rate_grid=tuple(raw.get("learning_rate_grid", [0.0001, 0.0005, 0.001])),
            dropout_grid=tuple(raw.get("dropout_grid", [0.1, 0.2, 0.3])),
            tuning_seeds=tuple(raw.get("tuning_seeds", [0, 1, 2])),
        )

    if exp_type == "threshold":
        return ThresholdConfig(
            candidates=tuple(raw.get("candidates", [0.2, 0.3, 0.4, 0.5, 0.6])),
            tuning_seeds=tuple(raw.get("tuning_seeds", [0, 1, 2])),
        )

    raise ValueError(f"unknown experiment type: {exp_type!r}")


def _nyse_trading_days(start: str, end: str) -> int:
    """Count actual NYSE trading days between two ISO dates, inclusive.

    Falls back to the 252/365 calendar-day approximation only if
    pandas_market_calendars is not installed, with a loud warning so the
    approximation is never mistaken for the precise count.
    """
    try:
        import pandas_market_calendars as mcal
        nyse = mcal.get_calendar("NYSE")
        schedule = nyse.schedule(start_date=start, end_date=end)
        return len(schedule)
    except ImportError:
        from datetime import date
        logger.warning(
            "pandas_market_calendars not installed; falling back to a "
            "252/365 calendar-day approximation for trading-day counts. "
            "This is imprecise -- install pandas_market_calendars for "
            "production runs."
        )
        calendar_days = (date.fromisoformat(end) - date.fromisoformat(start)).days
        return int(calendar_days * 252 / 365)


def compute_num_checkpoints(config: WalkForwardConfig) -> int:
    """Derive the checkpoint count from period and the real trading calendar.

    Checkpoint i covers test-period trading days
    [i * period, min((i+1) * period, total_test_days)). The count is the
    number of such chunks needed to fully cover the test period -- i.e.
    ceil(total_test_days / period). This is equivalent to the more common
    floor(n / period) + 1 form whenever n is not an exact multiple of
    period (the normal case for date-bounded trading calendars), and
    guarantees there is no leftover tail of test days with no checkpoint
    assigned to predict them.
    """
    import math
    trading_days = _nyse_trading_days(config.test_start, config.test_end)
    if trading_days == 0:
        raise ValueError(
            f"no NYSE trading days found between {config.test_start} and "
            f"{config.test_end}. Check the date range."
        )
    return math.ceil(trading_days / config.walkforward_period_days)


def describe_schedule(config: WalkForwardConfig) -> str:
    """Human-readable one-line summary for startup logging."""
    n = compute_num_checkpoints(config)
    return (
        f"train={config.train_start}..{config.train_end}  "
        f"val={config.val_start}..{config.val_end}  "
        f"test={config.test_start}..{config.test_end}  "
        f"period={config.walkforward_period_days}d  "
        f"-> {n} checkpoints"
    )










