"""The shared job queue (manifest) with prerequisite-based scheduling.

A single Postgres table that coordinates ALL training work across any number
of worker containers. Workers claim jobs whose prerequisites are satisfied,
train them, and mark them done. The manifest is the only coordination point.

KEY DESIGN: PREREQUISITE-BASED SCHEDULING
==========================================
Each job has two new columns:
  prerequisite_set         - identifier of the set of jobs this depends on
  prerequisite_set_provides - identifier of the set this job is part of

A job is claimable when:
  status = 'pending' AND
  (prerequisite_set IS NULL OR every job with
   prerequisite_set_provides = my.prerequisite_set is status='done')

This means seeding all three grids at once is safe. Grid C jobs have no
prerequisites and are immediately claimable. Grid B jobs wait for Grid C
to finish. Grid A jobs wait for the correct upstream set per tier.

Example dependency chain:
  Grid C tier 3 jobs   prerequisite_set=NULL,            provides='gridc:tier3'
  Grid A tier 3 jobs   prerequisite_set='gridc:tier3',   provides=NULL
  Grid C tier 2 jobs   prerequisite_set=NULL,            provides='gridc:tier2'
  Grid B tier 2 jobs   prerequisite_set='gridc:tier2',   provides='gridb:tier2'
  Grid A tier 2 jobs   prerequisite_set='gridb:tier2',   provides=NULL

Tier 3 Grid A jobs become claimable as soon as Tier 3 Grid C finishes,
even if Tier 2's Grid C is still running. Maximum parallelism.

FAILURE HANDLING WITH RETRIES
==============================
mark_failed() increments failure_attempts. If attempts < max_attempts (3),
the job is requeued to status='pending'. If attempts >= max_attempts, the
job becomes status='failed' permanently and downstream jobs stay pending
forever (until human investigation). Container exits with failed > 0.

THREAD SAFETY
==============
A threading.Lock serialises all connection access. The heartbeat background
thread and the main training thread both call methods on this class. Without
the lock, they can enter the same connection simultaneously, producing the
psycopg2 "connection cannot be re-entered recursively" error.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import psycopg2
import psycopg2.extras


MAX_FAILURE_ATTEMPTS = 3


@dataclass(frozen=True)
class JobSpec:
    """A job before insertion. No id yet."""

    job_type: str
    tier: int
    seed: int
    checkpoint_idx: Optional[int] = None
    hyperparams: dict = field(default_factory=dict)
    prerequisite_set: Optional[str] = None  # what must be done before this
    prerequisite_set_provides: Optional[str] = None  # what this contributes to


@dataclass(frozen=True)
class JobRecord:
    """A job after claiming. Has an id for heartbeat/complete/failed."""

    id: int
    job_type: str
    tier: int
    seed: int
    checkpoint_idx: Optional[int]
    hyperparams: dict


_SCHEMA = """
CREATE TABLE IF NOT EXISTS manifest (
    id                          SERIAL PRIMARY KEY,
    job_type                    TEXT NOT NULL,
    tier                        INTEGER NOT NULL,
    seed                        INTEGER NOT NULL,
    checkpoint_idx              INTEGER,
    hyperparams                 JSONB NOT NULL DEFAULT '{}',
    prerequisite_set            TEXT,
    prerequisite_set_provides   TEXT,
    status                      TEXT NOT NULL DEFAULT 'pending',
    worker_id                   TEXT,
    claimed_at                  TIMESTAMPTZ,
    last_heartbeat              TIMESTAMPTZ,
    completed_at                TIMESTAMPTZ,
    failure_attempts            INTEGER NOT NULL DEFAULT 0,
    error                       TEXT,
    dedupe_key                  TEXT GENERATED ALWAYS AS (
                                    job_type || ':' || tier || ':' || seed || ':' ||
                                    COALESCE(checkpoint_idx, -1) || ':' || hyperparams::text
                                ) STORED,
    UNIQUE (dedupe_key)
);
CREATE INDEX IF NOT EXISTS idx_manifest_status ON manifest (status);
CREATE INDEX IF NOT EXISTS idx_manifest_provides ON manifest (prerequisite_set_provides);
CREATE INDEX IF NOT EXISTS idx_manifest_prereq ON manifest (prerequisite_set);

-- Sweep results: queryable record of every finished Grid C and Grid B job
-- with its validation MAE. Grid A and Grid B train_units query this table
-- at start time to get the winning hyperparameters for their tier.
CREATE TABLE IF NOT EXISTS sweep_results (
    id          SERIAL PRIMARY KEY,
    job_id      INTEGER NOT NULL REFERENCES manifest(id) ON DELETE CASCADE,
    tier        INTEGER NOT NULL,
    job_type    TEXT NOT NULL,
    seed        INTEGER NOT NULL,
    hyperparams JSONB NOT NULL,
    val_mae     REAL NOT NULL,
    completed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (job_id)
);
CREATE INDEX IF NOT EXISTS idx_sweep_results_tier_type ON sweep_results (tier, job_type);
"""


class JobManifest:
    """Postgres-backed job queue with prerequisite-based scheduling."""

    def __init__(
        self, dsn: str, max_failure_attempts: int = MAX_FAILURE_ATTEMPTS
    ) -> None:
        """
        Initialise the manifest repository.

        Parameters
        ----------
        dsn
            PostgreSQL connection string.

        max_failure_attempts
            Maximum number of retries before a job is considered
            permanently failed.
        """
        self._conn = psycopg2.connect(dsn)
        self._conn.autocommit = False
        self._lock = threading.Lock()
        self._max_attempts = max_failure_attempts

    def create_schema(self) -> None:
        """
        Create the required database schema.

        The SQL uses CREATE TABLE IF NOT EXISTS and CREATE INDEX IF NOT
        EXISTS, making the operation idempotent. It is therefore safe to
        execute every time the application starts.

        Idempotent.
        """
        # Every database operation acquires the same mutex.
        #
        # Although PostgreSQL itself is thread-safe, a single psycopg2
        # connection object is not. The lock prevents simultaneous access by
        # the training thread and the heartbeat thread.
        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                cur.execute(_SCHEMA)

    def seed_jobs(self, jobs: list[JobSpec]) -> int:
        # Bulk insert is considerably faster than issuing one INSERT
        # statement per job, especially when thousands of jobs are seeded.
        """Insert jobs, skip duplicates. Returns count inserted."""
        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO manifest (
                        job_type, tier, seed, checkpoint_idx, hyperparams,
                        prerequisite_set, prerequisite_set_provides
                    )
                    VALUES %s
                    ON CONFLICT (dedupe_key) DO NOTHING
                    """,
                    [
                        (
                            j.job_type,
                            j.tier,
                            j.seed,
                            j.checkpoint_idx,
                            json.dumps(j.hyperparams),
                            j.prerequisite_set,
                            j.prerequisite_set_provides,
                        )
                        for j in jobs
                    ],
                    # Duplicate jobs are ignored using the generated dedupe_key,
                    # allowing the seeding process to be safely re-run.
                )
                return cur.rowcount

    def claim_next(
        self,
        worker_id: str,
        tier: Optional[int] = None,
    ) -> Optional[JobRecord]:
        """Claim the next claimable job (status=pending AND prereqs satisfied).

        Prerequisites are satisfied when prerequisite_set IS NULL, or no job
        in the prerequisite set is anything other than 'done'. A permanently
        'failed' prerequisite means downstream jobs stay pending forever.
        """
        filters = []
        params: list[Any] = []
        if tier is not None:
            filters.append("AND m.tier = %s")
            params.append(tier)
        filter_sql = " ".join(filters)

        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                cur.execute(
                    # Select exactly one claimable job.
                    #
                    # FOR UPDATE SKIP LOCKED allows multiple worker processes to execute
                    # this query concurrently without claiming the same row. Once a worker
                    # locks a row, all other workers simply skip it and continue searching.
                    f"""
                    SELECT id, job_type, tier, seed, checkpoint_idx, hyperparams
                    FROM manifest m
                    WHERE m.status = 'pending' {filter_sql}
                      AND (
                        m.prerequisite_set IS NULL
                        OR NOT EXISTS (
                          SELECT 1 FROM manifest p
                          WHERE p.prerequisite_set_provides = m.prerequisite_set
                            AND p.status != 'done'
                        )
                      )
                    ORDER BY m.id
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                    """,
                    params,
                )
                row = cur.fetchone()
                if row is None:
                    return None

                job_id = row[0]
                cur.execute(
                    # Immediately transition the job to "in_progress" so that no other
                    # worker can claim it.
                    """
                    UPDATE manifest
                    SET status = 'in_progress',
                        worker_id = %s,
                        claimed_at = now(),
                        last_heartbeat = now()
                    WHERE id = %s
                    """,
                    (worker_id, job_id),
                )
                return JobRecord(
                    id=job_id,
                    job_type=row[1],
                    tier=row[2],
                    seed=row[3],
                    checkpoint_idx=row[4],
                    hyperparams=row[5],
                )

    def heartbeat(self, job_id: int, worker_id: str) -> None:
        """
        Refresh the heartbeat timestamp for an active job.

        Workers periodically call this method while training so that stalled
        or crashed workers can later be detected and their jobs requeued.
        """
        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE manifest
                    SET last_heartbeat = now()
                    WHERE id = %s AND worker_id = %s AND status = 'in_progress'
                    """,
                    (job_id, worker_id),
                )

    def mark_complete(self, job_id: int) -> None:
        """
        Mark a job as successfully completed.

        Completing prerequisite jobs may immediately make downstream jobs
        eligible for execution.
        """
        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                cur.execute(
                    "UPDATE manifest SET status='done', completed_at=now() WHERE id=%s",
                    (job_id,),
                )

    def mark_failed(self, job_id: int, error: str) -> None:
        """Mark a job as failed. Retries up to MAX_FAILURE_ATTEMPTS.

        If failure_attempts < max, requeue to 'pending' so another worker
        can try again (or the same worker after restart). If attempts
        reach the maximum, mark permanently 'failed' for investigation.
        """
        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE manifest
                    SET failure_attempts = failure_attempts + 1,
                        error = %s,
                        status = CASE
                          WHEN failure_attempts + 1 >= %s THEN 'failed'
                          ELSE 'pending'
                        END,
                        worker_id = CASE
                          WHEN failure_attempts + 1 >= %s THEN worker_id
                          ELSE NULL
                        END,
                        claimed_at = CASE
                          WHEN failure_attempts + 1 >= %s THEN claimed_at
                          ELSE NULL
                        END,
                        last_heartbeat = CASE
                          WHEN failure_attempts + 1 >= %s THEN last_heartbeat
                          ELSE NULL
                        END
                    WHERE id = %s
                    """,
                    (
                        error,
                        self._max_attempts,
                        self._max_attempts,
                        self._max_attempts,
                        self._max_attempts,
                        job_id,
                    ),
                )

    def record_sweep_result(
        self,
        job_id: int,
        tier: int,
        job_type: str,
        seed: int,
        hyperparams: dict,
        val_mae: float,
    ) -> None:
        """Insert a Grid C or Grid B result so Grid A/B can query the winner.

        Called by train_units after computing their validation MAE.
        Idempotent on job_id (UNIQUE constraint).
        """
        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                cur.execute(
                    # Persist every completed hyperparameter trial so later stages
                    # (Grid B and Grid A) can determine the winning configuration
                    # by querying this table.
                    """
                    INSERT INTO sweep_results (job_id, tier, job_type, seed, hyperparams, val_mae)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (job_id) DO NOTHING
                    """,
                    (
                        job_id,
                        tier,
                        job_type,
                        seed,
                        json.dumps(hyperparams),
                        float(val_mae),
                    ),
                )

    def requeue_stale(self, timeout_seconds: int) -> int:
        """
        Recover abandoned jobs.

        If a worker crashes or loses network connectivity, its heartbeat will
        stop updating. Jobs whose heartbeat exceeds the timeout are assumed to
        have been abandoned and are returned to the pending queue.
        Put stale in_progress jobs back to pending. Returns count.
        """
        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                cur.execute(
                    # Clearing worker ownership allows another container to claim
                    # and continue processing the job.
                    """
                    UPDATE manifest
                    SET status = 'pending', worker_id = NULL,
                        claimed_at = NULL, last_heartbeat = NULL
                    WHERE status = 'in_progress'
                      AND last_heartbeat < now() - (%s || ' seconds')::interval
                    """,
                    (timeout_seconds,),
                )
                return cur.rowcount

    def status_counts(self) -> dict[str, int]:
        """
        Return the number of jobs currently in each status.

        Useful for progress monitoring and orchestration dashboards.
        """
        with self._lock:
            with self._conn, self._conn.cursor() as cur:
                cur.execute("SELECT status, count(*) FROM manifest GROUP BY status")
                return dict(cur.fetchall())

    def close(self) -> None:
        """
        Close the PostgreSQL connection.

        Should be called during graceful application shutdown.
        """
        self._conn.close()










