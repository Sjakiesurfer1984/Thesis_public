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
            if tier == 1:
                combos = [{"learning_rate": lr, "dropout": 0.2}
                          for lr in self._experiment.learning_rate_grid]
            else:
                combos = [{"learning_rate": lr, "dropout": dr}
                          for lr in self._experiment.learning_rate_grid
                          for dr in self._experiment.dropout_grid]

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












