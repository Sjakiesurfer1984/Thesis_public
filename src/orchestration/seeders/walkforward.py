"""WalkForwardSeeder: generates Grid A jobs with prerequisite sets.

Each Grid A job depends on the upstream sweep results for its tier:
  Tier 1: depends on Grid C tier 1 (gridc:tier1)
  Tier 2: depends on Grid B tier 2 (gridb:tier2), which transitively depends on Grid C tier 2
  Tier 3: depends on Grid C tier 3 (gridc:tier3)
  Tier 4: depends on Grid C tier 4 (gridc:tier4)
  Tier 5: depends on Grid C tier 2 (gridc:tier2), because it adopts Tier 2's
          hyperparameters rather than sweeping its own

This means Tiers 1, 3, 4 can start their Grid A as soon as their Grid C
finishes. Only Tier 2 has to wait for Grid B as well.
"""
from __future__ import annotations

from src.common.config.experiment import WalkForwardConfig, compute_num_checkpoints
from src.common.config.model import ModelConfig
from src.common.training.manifest import JobSpec
from src.orchestration.seeders.base import Seeder


class WalkForwardSeeder(Seeder):
    """Generates walkforward JobSpecs with correct prerequisite sets."""

    def __init__(
        self,
        experiment: WalkForwardConfig,
        model_configs: dict[int, ModelConfig],
    ) -> None:
        self._experiment = experiment
        self._model_configs = model_configs

    def generate(self) -> list[JobSpec]:
        num_checkpoints = compute_num_checkpoints(self._experiment)
        jobs: list[JobSpec] = []
        for tier in sorted(self._model_configs):
            # Whether this tier's Grid A waits on a Grid B threshold sweep is
            # declared per-tier (requires_threshold_sweep), not a tier check.
            mc = self._model_configs[tier]
            # A tier that inherits another tier's hyperparameters must wait for
            # THAT tier's sweep, not its own, which may not exist.
            source = mc.hyperparam_source_tier
            if mc.requires_threshold_sweep:
                prereq = f"gridb:tier{source}"  # waits for Grid B (which waits for Grid C)
            else:
                prereq = f"gridc:tier{source}"  # waits only for the source tier's Grid C

            seeds = self._experiment.seeds.get(tier, [0])
            for seed in seeds:
                for ckpt in range(num_checkpoints):
                    jobs.append(JobSpec(
                        job_type="walkforward",
                        tier=tier,
                        seed=seed,
                        checkpoint_idx=ckpt,
                        hyperparams={},
                        prerequisite_set=prereq,
                        prerequisite_set_provides=None,  # nothing depends on Grid A
                    ))
        return jobs












