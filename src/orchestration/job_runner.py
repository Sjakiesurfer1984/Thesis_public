"""The worker loop: claim jobs, train models, save results, repeat.

This is the core execution engine. One JobRunner instance runs inside each
worker container (or process). It loops until the manifest queue is empty:
  1. Claim the next pending job (any tier, unless pinned)
  2. Look up the right TierHandler from the dispatch table
  3. Start a background heartbeat thread (crash detection)
  4. Call the training function
  5. Mark the job done (or failed if an exception was raised)
  6. Stop the heartbeat thread
  7. Go to step 1

The dispatch table is what makes workers tier-agnostic. A single worker can
train Tier 1, Tier 2, Tier 3, and Tier 4 jobs in any order, without restarting
or switching configs. If Tier 1's jobs finish first, the worker immediately
picks up Tier 2's jobs. No GPU ever sits idle while another tier has work.

The dispatch table is built once at startup in run_experiment.py:
    dispatch = {
        1: TierHandler(storage=tier1_storage, train_fn=tier1_train),
        2: TierHandler(storage=tier2_storage, train_fn=tier2_train),
        3: TierHandler(storage=tier3_storage, train_fn=tier3_train),
        4: TierHandler(storage=tier4_storage, train_fn=tier4_train),
    }

Each TierHandler bundles:
  - storage: which bucket to save results to (tier1-local, tier2-local, etc.)
  - train_fn: which training function to call (real_train_tier1, etc.)

The train_fn is a (job, storage) -> None callable, created at startup via
functools.partial that bakes in the tier's frozen TierConfig. The JobRunner
never needs to know about configs, hyperparameters, or model architectures.
It just calls train_fn(job, handler.storage) and the right thing happens.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable, Optional

from src.common.training.manifest import JobManifest, JobRecord
from src.common.training.storage_repository import StorageRepository

logger = logging.getLogger(__name__)

# Type alias for training functions. Every tier's build_real_train_fn() returns
# a callable with this exact signature: (job, storage) -> None. The config is
# already baked in via functools.partial, so the runner doesn't need to pass it.
TrainFn = Callable[[JobRecord, StorageRepository], None]


@dataclass(frozen=True)
class TierHandler:
    """Everything a worker needs to run one tier's jobs.

    storage: the StorageRepository for this tier's bucket (e.g. tier1-local).
             Different tiers use different buckets so results never collide.
    train_fn: the training callable for this tier. Created at startup by
              functools.partial(real_train_tierN, config=tierN_config).
              The runner calls train_fn(job, storage) for each claimed job.
    """
    storage: StorageRepository
    train_fn: TrainFn


class JobRunner:
    """Claims and executes jobs from the manifest until the queue is empty.

    Arguments
    ---------
    manifest:
        The JobManifest instance (Postgres connection) for claiming/completing jobs.
    dispatch:
        The tier dispatch table: {tier_number: TierHandler}. Must have an entry
        for every tier that has jobs in the manifest, or those jobs will be
        marked as failed with "no TierHandler registered".
    worker_id:
        A unique string identifying this worker (hostname-pid). Used for
        heartbeat attribution and debugging. Two workers with the same id
        would confuse the heartbeat system, so it must be unique.
    tier_filter:
        Optional. If set, only claim jobs for this specific tier. Use this
        to pin a fast GPU machine to Tier 3 (the contribution) while slower
        machines handle Tiers 1 and 4. Default None = claim any tier.
        Note: job_type filtering was removed when prerequisite-based
        scheduling was introduced. Workers drain all grids in dependency
        order automatically via the manifest's claim_next query.
    heartbeat_interval_seconds:
        How often the background thread sends a heartbeat to Postgres. Must
        match the config's heartbeat_interval_seconds. Default 30.
    """

    def __init__(
        self,
        manifest: JobManifest,
        dispatch: dict[int, TierHandler],
        worker_id: str,
        tier_filter: Optional[int] = None,
        heartbeat_interval_seconds: int = 30,
    ) -> None:
        self._manifest = manifest
        self._dispatch = dispatch
        self._worker_id = worker_id
        self._tier_filter = tier_filter
        self._heartbeat_interval = heartbeat_interval_seconds

    def run_forever(self) -> None:
        """Main loop: claim -> train -> mark done -> repeat until empty.

        "Forever" is a misnomer inherited from the original design. It actually
        runs until claim_next() returns None (no claimable jobs), then exits.
        """
        jobs_done = 0
        while True:
            # Claim the next pending job whose prerequisites are satisfied.
            # The manifest does the dependency check; we just take what it gives us.
            job = self._manifest.claim_next(
                self._worker_id, tier=self._tier_filter,
            )
            if job is None:
                logger.info(
                    "[%s] no claimable jobs (tier_filter=%s), exiting after %d jobs",
                    self._worker_id, self._tier_filter, jobs_done,
                )
                return
            self._run_one(job)
            jobs_done += 1

    def _run_one(self, job: JobRecord) -> None:
        """Execute a single claimed job: look up handler, train, mark done/failed.

        The try/except around handler.train_fn is deliberately broad (catches
        all Exceptions). This is a job boundary: if training crashes for any
        reason (OOM, NaN loss, data error), the job is marked as failed and
        the worker moves on to the next job rather than crashing entirely.
        A crashed single job should not kill the worker.
        """
        # Look up the right training function and storage bucket for this tier
        handler = self._dispatch.get(job.tier)
        if handler is None:
            # This happens if the manifest has jobs for a tier that this worker
            # doesn't have a handler for. Shouldn't happen if all configs are
            # loaded, but fail gracefully rather than crashing.
            error = f"no TierHandler registered for tier {job.tier}, worker cannot run this job"
            logger.error("[%s] %s, job %s", self._worker_id, error, job)
            self._manifest.mark_failed(job.id, error)
            return

        logger.info("[%s] claimed job %s", self._worker_id, job)

        # Start the heartbeat thread BEFORE training begins. This thread sends
        # a heartbeat to Postgres every N seconds while training runs. If the
        # worker crashes (segfault, OOM), the thread dies with it, the heartbeat
        # stops, and the reaper eventually requeues the job.
        stop_heartbeat = threading.Event()
        heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, args=(job, stop_heartbeat), daemon=True
        )
        heartbeat_thread.start()

        try:
            # This is where the actual model training happens. train_fn is a
            # (job, storage) -> None callable that was created at startup via
            # functools.partial. It runs the full training loop for one
            # (tier, seed, checkpoint) combination, computes metrics, and saves
            # both the metrics JSON and the model checkpoint to storage.
            handler.train_fn(job, handler.storage)
        except Exception as exc:  # noqa: BLE001
            # Training failed. Log the full traceback, mark the job as failed
            # in the manifest (with the exception message), and continue to
            # the next job. The failed job stays in the manifest for debugging.
            logger.exception("[%s] job %s failed", self._worker_id, job)
            self._manifest.mark_failed(job.id, str(exc))
        else:
            # Training succeeded. Mark the job as done in the manifest.
            self._manifest.mark_complete(job.id)
            logger.info("[%s] completed job %s", self._worker_id, job)
        finally:
            # Stop the heartbeat thread regardless of success or failure.
            # set() signals the Event, which causes wait() in the heartbeat
            # loop to return True, breaking the loop. join() waits for the
            # thread to actually finish before claiming the next job.
            stop_heartbeat.set()
            heartbeat_thread.join()

    def _heartbeat_loop(self, job: JobRecord, stop_event: threading.Event) -> None:
        """Background thread: sends heartbeats to Postgres every N seconds.

        Runs alongside the training code. Uses Event.wait(timeout) which
        returns False after timeout seconds (sends a heartbeat) or returns
        True immediately if the event was set (training finished, time to stop).
        This is more responsive than time.sleep() because it stops the instant
        the training finishes, not after the next sleep interval.
        """
        while not stop_event.wait(self._heartbeat_interval):
            self._manifest.heartbeat(job.id, self._worker_id)




