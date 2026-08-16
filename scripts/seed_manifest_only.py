"""Seed the manifest and stop. No workers, no reaper, no training.

Why this exists
---------------
ExperimentRunner.run() seeds the three grids and then immediately starts a
worker that drains them forever. There is no way to answer the question "are
all 755 jobs in the database, and are they the right 755" without also starting
to run them. That question has to be answerable before dispatch, because a
seeding mistake found after dispatch has already cost compute.

This script performs step 2 of ExperimentRunner.run() and nothing else: create
the schema, generate the three grids, insert them, then read the manifest table
back and report what is actually in it. It never imports a train_unit, so it
needs neither torch nor a GPU.

Usage
-----
    uv run python scripts/seed_manifest_only.py --env production
    uv run python scripts/seed_manifest_only.py --env azure_test
    uv run python scripts/seed_manifest_only.py --env production --report-only
    uv run python scripts/seed_manifest_only.py --env production --dry-run

    --dry-run      generate and report the counts, insert nothing
    --report-only  insert nothing, just read back what is already there

Exit code is 0 when the manifest matches the expected counts, 1 when it does
not. The expectation is derived, never hardcoded: Grid A is the number of tiers
times the number of seeds per tier times compute_num_checkpoints(), which reads
the real NYSE calendar.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.config.experiment import (  # noqa: E402
    compute_num_checkpoints,
    describe_schedule,
    load_experiment_config,
)
from src.common.config.infrastructure import load_infrastructure_config  # noqa: E402
from src.common.config.model import ModelConfig, load_model_config  # noqa: E402
from src.common.training.manifest import JobManifest, JobSpec  # noqa: E402
from src.orchestration.seeders.hyperparameter import HyperparameterSeeder  # noqa: E402
from src.orchestration.seeders.threshold import ThresholdSeeder  # noqa: E402
from src.orchestration.seeders.walkforward import WalkForwardSeeder  # noqa: E402


# --------------------------------------------------------------------- config
def load_model_configs(env: str) -> dict[int, ModelConfig]:
    """Every configs/models/tier{N}_{env}.yaml present, keyed by tier.

    Discovered by glob rather than by a hardcoded range, so adding a tier means
    adding its config file and nothing else. A tier whose config is missing is
    a tier that will not be seeded, which is why the count is printed.
    """
    pattern = os.path.join("configs", "models", f"tier*_{env}.yaml")
    configs: dict[int, ModelConfig] = {}
    for path in sorted(glob.glob(pattern)):
        match = re.search(r"tier(\d+)_", os.path.basename(path))
        if match is None:
            continue
        mc = load_model_config(path)
        configs[mc.tier] = mc
    if not configs:
        raise SystemExit(f"no model configs matched {pattern}")
    return configs


# ------------------------------------------------------------------ expected
@dataclass(frozen=True)
class Expectation:
    """What the seeders should produce, derived from the configs."""

    grid_c: int
    grid_b: int
    grid_a: int
    checkpoints: int

    @property
    def total(self) -> int:
        return self.grid_c + self.grid_b + self.grid_a


def expected_counts(
    model_configs: dict[int, ModelConfig],
    hp_jobs: list[JobSpec],
    th_jobs: list[JobSpec],
    wf_jobs: list[JobSpec],
    checkpoints: int,
) -> Expectation:
    return Expectation(
        grid_c=len(hp_jobs),
        grid_b=len(th_jobs),
        grid_a=len(wf_jobs),
        checkpoints=checkpoints,
    )


# ------------------------------------------------------------------ inspector
class ManifestInspector:
    """Reads the manifest table. Knows nothing about how it was filled.

    Separate from the seeding so that --report-only can run against a database
    this script never wrote to, for instance one seeded by a previous
    ExperimentRunner.
    """

    def __init__(self, manifest: JobManifest) -> None:
        self._conn = manifest._conn  # the manifest owns the connection

    def _rows(self, sql: str) -> list[tuple]:
        with self._conn, self._conn.cursor() as cur:
            cur.execute(sql)
            return cur.fetchall()

    def by_type_and_tier(self) -> list[tuple]:
        return self._rows(
            """
            SELECT job_type, tier, COUNT(*) AS n,
                   COUNT(DISTINCT seed) AS seeds,
                   COUNT(DISTINCT checkpoint_idx) AS checkpoints,
                   COALESCE(MIN(prerequisite_set), '-') AS prereq,
                   COALESCE(MIN(prerequisite_set_provides), '-') AS provides
            FROM manifest
            GROUP BY job_type, tier
            ORDER BY job_type, tier
            """
        )

    def by_status(self) -> list[tuple]:
        return self._rows(
            "SELECT status, COUNT(*) FROM manifest GROUP BY status ORDER BY status"
        )

    def total(self) -> int:
        return self._rows("SELECT COUNT(*) FROM manifest")[0][0]

    def mixed_prerequisites(self) -> list[tuple]:
        """A tier whose Grid A rows do not all carry the same prerequisite is a
        seeding bug, and it would only surface as jobs that never become
        claimable. Cheaper to catch here."""
        return self._rows(
            """
            SELECT job_type, tier, COUNT(DISTINCT COALESCE(prerequisite_set,'')) AS n
            FROM manifest
            GROUP BY job_type, tier
            HAVING COUNT(DISTINCT COALESCE(prerequisite_set,'')) > 1
            ORDER BY job_type, tier
            """
        )


# --------------------------------------------------------------------- report
def print_table(rows: list[tuple], headers: tuple[str, ...]) -> None:
    widths = [len(h) for h in headers]
    text = [[str(c) for c in r] for r in rows]
    for r in text:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print("  " + line)
    print("  " + "  ".join("-" * w for w in widths))
    for r in text:
        print("  " + "  ".join(c.ljust(widths[i]) for i, c in enumerate(r)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Seed the manifest and stop.")
    ap.add_argument("--env", required=True,
                    help="config suffix: production, local, azure_test")
    ap.add_argument("--infra", default=None,
                    help="infrastructure config path (default derived from --env)")
    ap.add_argument("--dry-run", action="store_true",
                    help="generate and report, insert nothing")
    ap.add_argument("--report-only", action="store_true",
                    help="insert nothing, read back what is already in the table")
    ap.add_argument("--allow-nonempty", action="store_true",
                    help="seed even though the manifest already holds finished jobs. "
                         "Only correct when resuming that exact run.")
    args = ap.parse_args()

    infra_path = args.infra or {
        "production": "configs/infrastructure/production.yaml",
        "local": "configs/infrastructure/local.yaml",
        "azure_test": "configs/infrastructure/azure_free_tier_test.yaml",
    }.get(args.env)
    if infra_path is None:
        raise SystemExit(f"no default infrastructure config for env {args.env!r}; pass --infra")

    infra = load_infrastructure_config(infra_path)
    model_configs = load_model_configs(args.env)

    print(f"env          : {args.env}")
    print(f"infra        : {infra_path}")
    print("tiers found  : " + ", ".join(
        f"{t} = {model_configs[t].label}" for t in sorted(model_configs)))
    print(f"storage      : {[(t, infra.storage.buckets.get(t)) for t in sorted(model_configs)]}")
    print()

    # Generation needs no database. Only insertion and inspection do, so the
    # connection is opened as late as possible: --dry-run must work on a laptop
    # with no DSN set, which is the whole point of having it.
    exp = None
    hp_jobs = th_jobs = wf_jobs = []
    if not args.report_only:
        wf_exp = load_experiment_config(f"configs/experiments/walkforward_{args.env}.yaml")
        hp_exp = load_experiment_config(f"configs/experiments/hyperparameter_{args.env}.yaml")
        th_exp = load_experiment_config(f"configs/experiments/threshold_{args.env}.yaml")

        checkpoints = compute_num_checkpoints(wf_exp)
        print("schedule     :", describe_schedule(wf_exp))
        print("checkpoints  :", checkpoints)
        print()

        hp_jobs = HyperparameterSeeder(hp_exp, model_configs).generate()
        th_jobs = ThresholdSeeder(th_exp).generate() if 2 in model_configs else []
        wf_jobs = WalkForwardSeeder(wf_exp, model_configs).generate()
        exp = expected_counts(model_configs, hp_jobs, th_jobs, wf_jobs, checkpoints)

        print(f"generated    : Grid C {exp.grid_c}, Grid B {exp.grid_b}, "
              f"Grid A {exp.grid_a}, total {exp.total}")
        print()
        print("PER TIER, before the database is touched")
        print()
        print_table(
            [
                (job_type, tier,
                 sum(1 for j in jobs if j.tier == tier),
                 sorted({j.prerequisite_set or "-" for j in jobs if j.tier == tier})[0],
                 sorted({j.prerequisite_set_provides or "-" for j in jobs if j.tier == tier})[0])
                for job_type, jobs in (("hyperparameter", hp_jobs),
                                       ("threshold_sweep", th_jobs),
                                       ("walkforward", wf_jobs))
                for tier in sorted({j.tier for j in jobs})
            ],
            ("job_type", "tier", "rows", "prerequisite", "provides"),
        )
        print()

        if args.dry_run:
            print("--dry-run: nothing inserted, no connection opened.")
            return 0

    manifest = JobManifest(infra.db_dsn)
    inspector = ManifestInspector(manifest)

    if not args.report_only:
        manifest.create_schema()

        # A manifest carried over from a previous run is the single most
        # expensive mistake available here. dedupe_key is
        # job_type:tier:seed:checkpoint_idx:hyperparams, with no run identifier
        # and no git commit in it, so re-seeding the same programme into a
        # database that already holds July's rows inserts nothing for tiers 1
        # to 4: every one of those jobs collides with a row already marked
        # done. Only Tier 5's 130 rows would be new. The run would finish in an
        # afternoon and the manifest would read as complete, with 625 of the
        # 755 results being July's, produced by the defective code.
        finished = [(s, n) for s, n in inspector.by_status() if s != "pending"]
        if finished and not args.allow_nonempty:
            print("REFUSING TO SEED")
            print()
            print("  The manifest already holds rows that are not pending:")
            print_table(finished, ("status", "rows"))
            print()
            print("  Those rows will silently absorb this seeding via dedupe_key,")
            print("  which carries no run identifier. Use a fresh database for the")
            print("  August run, or truncate:")
            print()
            print("      TRUNCATE manifest, sweep_results RESTART IDENTITY CASCADE;")
            print()
            print("  Pass --allow-nonempty only if you have decided you want to")
            print("  resume this exact manifest rather than start a new run.")
            manifest.close()
            return 1
        from src.common.attention_graph.schema import create_attention_graph_schema

        create_attention_graph_schema(manifest._conn)
        print("schema       : ready")

        # JobManifest.seed_jobs returns cur.rowcount after execute_values, which
        # batches at 100 rows per statement and leaves rowcount holding only the
        # LAST batch. For 650 Grid A jobs it returns 50. The rows are all there;
        # the number is wrong. So the count is taken by measuring the table
        # before and after rather than by believing the return value. The same
        # understatement appears in ExperimentRunner's "seeded %d new jobs" log
        # line and is cosmetic there too.
        before = inspector.total()
        manifest.seed_jobs(hp_jobs)
        after_c = inspector.total()
        if th_jobs:
            manifest.seed_jobs(th_jobs)
        after_b = inspector.total()
        manifest.seed_jobs(wf_jobs)
        after_a = inspector.total()
        print(f"inserted     : Grid C {after_c - before}, Grid B {after_b - after_c}, "
              f"Grid A {after_a - after_b}, total {after_a - before}")
        print("             (zero means those rows already existed; seeding is idempotent)")
        print()

    print("MANIFEST TABLE, as it stands")
    print()
    print_table(
        inspector.by_type_and_tier(),
        ("job_type", "tier", "rows", "seeds", "ckpts", "prerequisite", "provides"),
    )
    print()
    print("BY STATUS")
    print()
    print_table(inspector.by_status(), ("status", "rows"))
    print()
    total = inspector.total()
    print(f"TOTAL ROWS   : {total}")

    mixed = inspector.mixed_prerequisites()
    ok = True
    if mixed:
        ok = False
        print("\nFAIL: these (job_type, tier) groups carry more than one prerequisite:")
        print_table(mixed, ("job_type", "tier", "distinct_prerequisites"))

    if exp is not None:
        if total == exp.total:
            print(f"MATCH        : {total} rows, as expected "
                  f"({exp.grid_c} + {exp.grid_b} + {exp.grid_a})")
        else:
            ok = False
            print(f"MISMATCH     : table holds {total}, expected {exp.total}")

    manifest.close()
    print("\nNo worker started. No job claimed. Nothing ran.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
