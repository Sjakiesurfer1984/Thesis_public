"""SweepResultWriter: writes Grid C and Grid B results to Postgres.

Single responsibility: record the validation MAE of a sweep job so that
downstream Grid A and Grid B jobs can query the winning hyperparameters.
Only writes for hyperparam_sweep and threshold_sweep job types. Non-fatal.
"""

from __future__ import annotations

import logging

from src.common.training.manifest import JobManifest, JobRecord

logger = logging.getLogger(__name__)


class SweepResultWriter:
    """Persists Grid C and Grid B validation MAE to sweep_results table."""

    def __init__(self, db_dsn: str) -> None:
        self._db_dsn = db_dsn

    def record(self, job: JobRecord, val_mae: float) -> None:
        """Write sweep result. No-op for walkforward jobs. Non-fatal."""
        if job.job_type not in ("hyperparam_sweep", "threshold_sweep"):
            return

        try:
            manifest = JobManifest(self._db_dsn)
            try:
                manifest.record_sweep_result(
                    job_id=job.id,
                    tier=job.tier,
                    job_type=job.job_type,
                    seed=job.seed,
                    hyperparams=job.hyperparams,
                    val_mae=val_mae,
                )
            finally:
                manifest.close()
        except Exception as exc:
            logger.warning(
                "[tier%d] failed to record sweep result (non-fatal): %s",
                job.tier,
                exc,
            )










