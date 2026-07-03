"""ThresholdSeeder: generates Grid B jobs that depend on Grid C tier 2.

Grid B runs after Grid C for Tier 2. Each Grid B job contributes to the
'gridb:tier2' set which Tier 2's Grid A jobs depend on.
"""
from __future__ import annotations

from src.common.config.experiment import ThresholdConfig
from src.common.training.manifest import JobSpec
from src.orchestration.seeders.base import Seeder


class ThresholdSeeder(Seeder):
    """Generates threshold_sweep JobSpecs for Tier 2.

    Depends on Grid C tier 2 (the Grid B train_unit queries Grid C winner
    for LR/dropout). Provides 'gridb:tier2' so Tier 2's Grid A jobs can
    become claimable once all Grid B candidates have been evaluated.
    """

    def __init__(self, experiment: ThresholdConfig) -> None:
        self._experiment = experiment

    def generate(self) -> list[JobSpec]:
        return [
            JobSpec(
                job_type="threshold_sweep",
                tier=2,
                seed=seed,
                checkpoint_idx=0,
                hyperparams={"correlation_threshold": candidate},
                prerequisite_set="gridc:tier2",                # wait for Grid C
                prerequisite_set_provides="gridb:tier2",       # feed Grid A tier 2
            )
            for candidate in self._experiment.candidates
            for seed in self._experiment.tuning_seeds
        ]












