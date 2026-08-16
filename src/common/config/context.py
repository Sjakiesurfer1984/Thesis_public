"""TrainContext: a proper aggregate of what a train_unit needs.

Previously this was an adapter that collapsed ModelConfig into a string-keyed
dict (model_hyperparams). That was a code smell because it lost type
information and made the train_unit access values through string keys rather
than typed attributes.

TrainContext is now a proper aggregate: it holds a ModelConfig object directly,
so train_units access context.model_config.learning_rate (typed, autocompleted,
immediately obvious) instead of context.hyperparams["learning_rate"] (stringly
typed, no autocompletion, requires knowing the key name).

Grid C per-job hyperparameter overrides are handled at the point of use inside
each train_unit via:
    lr = job.hyperparams.get("learning_rate", context.model_config.learning_rate)

This keeps the override logic close to where it matters (the training function)
rather than buried in an adapter layer.

TrainContext still serves a real purpose: it bundles the things a train_unit
needs from infrastructure config (db_dsn, device, universe_size) alongside the
model config, so the dispatch table only needs to bind one object via
functools.partial rather than three separate arguments.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.common.config.data_source import DataSourceConfig
from src.common.config.experiment import WalkForwardConfig
from src.common.config.model import ModelConfig


@dataclass(frozen=True)
class TrainContext:
    """Immutable bundle of everything a train_unit needs at runtime.

    Built by ExperimentRunner at startup, bound into train functions via
    functools.partial. The train_unit signature (job, storage) -> None is
    unchanged.

    Universe size is derived from the data at runtime via len(per_ticker).
    Number of checkpoints is computed from walkforward_period_days and the
    test date range, not stored here.

    schedule carries the locked train/val/test date boundaries (see
    src.common.config.experiment.WalkForwardConfig). It is always the
    walkforward experiment's schedule, regardless of which grid a given
    job belongs to: Grid C/B jobs use schedule.train_start..val_end to
    tune; Grid A jobs use the full schedule to walk forward. DataModule
    is the only place that interprets these dates.
    """
    model_config: ModelConfig      # typed model architecture + hyperparams
    data_source: DataSourceConfig  # where training data comes from
    device: str                    # "cpu" or "cuda"
    db_dsn: str                    # for instrumentation writer (Tiers 2, 3)
    schedule: WalkForwardConfig    # locked train/val/test date boundaries

    # E1b: which seeds write attention_graph_edges rows. From the
    # infrastructure config; see InfrastructureConfig.edge_table_seeds.
    edge_table_seeds: tuple = (0, 1)












