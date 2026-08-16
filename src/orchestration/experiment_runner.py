"""ExperimentRunner: orchestrates the full multi-grid experiment lifecycle.

Single responsibility: seed all three grids together, start the reaper,
drain the queue. The manifest's prerequisite-based scheduling handles
execution ordering automatically (Grid C runs before Grid B runs before
Grid A, per tier). No ML logic. No per-stage human intervention.

Responsibilities:
  1. Create database schema (manifest + sweep_results, idempotent)
  2. Seed Grid C, Grid B, Grid A all at once via three seeders
  3. Start the Reaper as a background thread
  4. Build the dispatch table per tier
  5. Run the JobRunner. Workers claim only jobs whose prerequisites are met.
  6. Return success/failure status

Why all-at-once seeding: workers automatically run Grid C first because
those are the only claimable jobs. As Grid C results land per tier,
downstream jobs become claimable per the prerequisite rules. Maximum
parallelism across tiers. No human intervention between stages.

----------------------------------------------------------------------------
WHERE THIS CLASS'S INPUTS COME FROM (all injected via __init__, none created here):
  infra                 <- scripts/run_experiment.py, from --infra YAML
                           (InfrastructureConfig: db DSN, storage, device)
  model_configs         <- run_experiment.py, from --models YAMLs ({tier: ModelConfig})
  hyperparameter/threshold/walkforward_experiment
                        <- run_experiment.py, from the three experiment YAMLs
  data_source           <- run_experiment.py, from --data-source YAML
                           (used later by load_universe() at training time)
Construction does NOTHING but store these. All work happens in run().

WHAT run() TOUCHES (and where it lives):
  schema/seeding  -> JobManifest (src/common/training/manifest.py)
  the seeders     -> src/orchestration/seeders/ (Hyperparameter/Threshold/WalkForward)
  the reaper      -> src/orchestration/reaper.py (crash recovery)
  the worker      -> JobRunner (src/orchestration/job_runner.py) -> per-tier trainers
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time

from src.common.config.context import TrainContext
from src.common.config.data_source import DataSourceConfig
from src.common.config.experiment import (
    HyperparameterConfig,
    ThresholdConfig,
    WalkForwardConfig,
)
from src.common.config.infrastructure import InfrastructureConfig
from src.common.config.model import ModelConfig
from src.common.training.manifest import JobManifest
from src.common.training.storage_repository import build_storage_repository_from_infra
from src.orchestration.job_runner import JobRunner, TierHandler
from src.orchestration.seeders.hyperparameter import HyperparameterSeeder
from src.orchestration.seeders.threshold import ThresholdSeeder
from src.orchestration.seeders.walkforward import WalkForwardSeeder

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Orchestrates the multi-grid experiment via prerequisite scheduling."""

    def __init__(
        self,
        infra: InfrastructureConfig,
        model_configs: dict[int, ModelConfig],
        hyperparameter_experiment: HyperparameterConfig,
        threshold_experiment: ThresholdConfig,
        walkforward_experiment: WalkForwardConfig,
        data_source: DataSourceConfig,
    ) -> None:
        self._infra = infra
        self._model_configs = model_configs
        self._hp_experiment = hyperparameter_experiment
        self._th_experiment = threshold_experiment
        self._wf_experiment = walkforward_experiment
        self._data_source = data_source

    def run(self) -> int:
        """Run all three grids in dependency order. Returns 0 on success, 1 if any failed."""

        # ── 1. Schema (idempotent) ──────────────────────────────────────
        manifest = JobManifest(self._infra.db_dsn)
        manifest.create_schema()
        from src.common.attention_graph.schema import create_attention_graph_schema

        create_attention_graph_schema(manifest._conn)
        logger.info("schema ready (manifest + sweep_results + attention graph tables)")

        from src.common.config.experiment import (
            compute_num_checkpoints,
            describe_schedule,
        )

        n_checkpoints = compute_num_checkpoints(self._wf_experiment)
        logger.info("walk-forward schedule: %s", describe_schedule(self._wf_experiment))

        # ── 2. Seed ALL THREE grids at once ─────────────────────────────
        # Grid C (no prerequisites, immediately claimable)
        hp_jobs = HyperparameterSeeder(
            self._hp_experiment, self._model_configs
        ).generate()
        n_hp = manifest.seed_jobs(hp_jobs)
        logger.info(
            "Grid C: seeded %d new jobs (%d existed)", n_hp, len(hp_jobs) - n_hp
        )

        # Grid B (depends on Grid C tier 2)
        # Only seed if Tier 2 is in the model configs
        if 2 in self._model_configs:
            th_jobs = ThresholdSeeder(self._th_experiment).generate()
            n_th = manifest.seed_jobs(th_jobs)
            logger.info(
                "Grid B: seeded %d new jobs (%d existed)", n_th, len(th_jobs) - n_th
            )

        # Grid A (depends on Grid C/Grid B per tier)
        wf_jobs = WalkForwardSeeder(self._wf_experiment, self._model_configs).generate()
        n_wf = manifest.seed_jobs(wf_jobs)
        logger.info(
            "Grid A: seeded %d new jobs (%d existed)", n_wf, len(wf_jobs) - n_wf
        )

        # ── 3. Reaper ───────────────────────────────────────────────────
        reaper = threading.Thread(
            target=self._reaper_loop,
            args=(manifest, self._infra.stale_timeout_seconds),
            daemon=True,
            name="reaper",
        )
        reaper.start()
        logger.info(
            "reaper started (stale timeout: %ds)", self._infra.stale_timeout_seconds
        )

        # ── 4. Dispatch table ───────────────────────────────────────────
        # Importing each tier's train_unit registers its builder into the
        # TierRegistry. The dispatch table is then built by asking the
        # registry for each tier present in the model configs, so no tier
        # number is hardcoded here. Adding a Tier 5 means adding its
        # train_unit (which self-registers); this block does not change.
        import src.models.tier1.train_unit  # noqa: F401  (registers tier 1)
        import src.models.tier2.train_unit  # noqa: F401  (registers tier 2)
        import src.models.tier3.train_unit  # noqa: F401  (registers tier 3)
        import src.models.tier4.train_unit  # noqa: F401  (registers tier 4)
        import src.models.tier2b.train_unit  # noqa: F401  (registers Tier 2B, the integer 5)

        from src.orchestration.tier_registry import build_train_fn_for

        dispatch: dict[int, TierHandler] = {}
        for tier, model_cfg in self._model_configs.items():
            context = TrainContext(
                model_config=model_cfg,
                data_source=self._data_source,
                device=self._infra.device,
                db_dsn=self._infra.db_dsn,
                schedule=self._wf_experiment,
                edge_table_seeds=self._infra.edge_table_seeds,
            )
            storage = build_storage_repository_from_infra(self._infra, tier)
            train_fn = build_train_fn_for(tier, context)
            dispatch[tier] = TierHandler(storage=storage, train_fn=train_fn)

        # ── 5. Worker (drain the queue, all grids) ──────────────────────
        worker_id = f"{socket.gethostname()}-{os.getpid()}"
        runner = JobRunner(
            manifest=manifest,
            dispatch=dispatch,
            worker_id=worker_id,
            heartbeat_interval_seconds=self._infra.heartbeat_interval_seconds,
            # No job_type filter: workers drain everything in dependency order
        )
        logger.info(
            "worker %s starting (will drain all grids in dependency order)", worker_id
        )
        runner.run_forever()

        # ── 6. Result ───────────────────────────────────────────────────
        counts = manifest.status_counts()
        failed = counts.get("failed", 0)
        pending = counts.get("pending", 0)
        logger.info(
            "final: done=%d  failed=%d  pending=%d  in_progress=%d",
            counts.get("done", 0),
            failed,
            pending,
            counts.get("in_progress", 0),
        )
        if pending > 0:
            logger.warning(
                "%d jobs still pending. probably permanently-failed prerequisites. "
                "investigate the 'failed' jobs.",
                pending,
            )
        manifest.close()
        return 1 if (failed > 0 or pending > 0) else 0

    @staticmethod
    def _reaper_loop(manifest: JobManifest, stale_timeout: int) -> None:
        while True:
            try:
                n = manifest.requeue_stale(stale_timeout)
                if n > 0:
                    logger.warning("reaper: requeued %d stale jobs", n)
            except Exception as exc:  # noqa: BLE001
                logger.error("reaper error (will retry): %s", exc)
            time.sleep(60)




