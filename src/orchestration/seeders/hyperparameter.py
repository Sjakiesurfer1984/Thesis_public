"""HyperparameterSeeder: generates Grid C jobs with no prerequisites.

Grid C runs first. Every Grid C job for tier X contributes to the
prerequisite set 'gridc:tierX' that downstream Grid A (and Grid B for
Tier 2) jobs depend on.
"""
from __future__ import annotations

from src.common.config.experiment import HyperparameterConfig
from src.common.config.model import ModelConfig
from src.common.training.manifest import JobSpec
from src.orchestration.seeders.base import Seeder


class HyperparameterSeeder(Seeder):
    """Generates hyperparam_sweep JobSpecs. No prerequisites, claimable immediately."""

    def __init__(
        self,
        experiment: HyperparameterConfig,
        model_configs: dict[int, ModelConfig],
    ) -> None:
        self._experiment = experiment
        self._model_configs = model_configs

    def generate(self) -> list[JobSpec]:
        jobs: list[JobSpec] = []
        for tier in sorted(self._model_configs):
            # A tier can opt out of Grid C entirely. Tier 5, the complete-graph
            # ablation of Tier 2, does: it adopts Tier 2's winning learning rate
            # and dropout so that the only thing differing between the two is
            # the graph. Sweeping its own would move two variables at once.
            if not self._model_configs[tier].participates_in_hyperparameter_sweep:
                continue

            # Whether to sweep dropout is a per-tier design decision declared
            # in the tier's config (sweep_dropout), not a hardcoded tier check.
            # A tier that locks dropout sweeps learning rate only.
            if self._model_configs[tier].sweep_dropout:
                combos = [{"learning_rate": lr, "dropout": dr}
                          for lr in self._experiment.learning_rate_grid
                          for dr in self._experiment.dropout_grid]
            else:
                combos = [{"learning_rate": lr, "dropout": self._model_configs[tier].dropout}
                          for lr in self._experiment.learning_rate_grid]

            for combo in combos:
                for seed in self._experiment.tuning_seeds:
                    jobs.append(JobSpec(
                        job_type="hyperparam_sweep",
                        tier=tier,
                        seed=seed,
                        checkpoint_idx=0,
                        hyperparams=combo,
                        prerequisite_set=None,                 # no prerequisites
                        prerequisite_set_provides=f"gridc:tier{tier}",
                    ))
        return jobs












