"""Export every table in the manifest database to CSV.

Run this BEFORE deleting a Postgres server. Once the server is gone the
manifest is gone, and with it the job accounting, the timing behind the compute
budget table, and the attention capture metadata.

CONNECTION
----------
Nothing is passed on the command line and nothing is hardcoded. The connection
string is built exactly as `scripts/provision/database.ps1:117` builds it:

    postgresql://{admin.db_user}:{AZURE_DB_ADMIN_PASSWORD}
                 @{db_server}{AZURE_RESOURCE_SUFFIX}.postgres.database.azure.com
                 :5432/{database}

with the user and server base read from `configs/deployment.yaml` and the
password and suffix read from `.env.azure`, which is gitignored and never
committed. So this script connects to whichever environment the deploy scripts
would target, and a secret never reaches a shell history or a chat window.

OUTPUT PATH, AND WHY IT CARRIES THE RUN'S COMMIT
------------------------------------------------
The original hardcoded `db_export`, which is where the JULY export lives.
Running it against the August database would have silently overwritten seven
verified files.

The default is now `db_export_{suffix}_{commit}`, e.g. `db_export_aug26_76ae398`,
where the commit is the short hash of the code that PRODUCED the data. It is
deliberately NOT taken from `git rev-parse HEAD`: the working repository moves on after a run, so HEAD
today is two commits past the code that ran, and stamping it would make the
folder name a lie. Instead it is read from a downloaded `metadata.json`, where
every job recorded the hash baked into its container image at build time. That
is the run's own testimony about itself.

If no downloaded artefacts are present the commit is omitted rather than
guessed, and the folder is just `db_export_{suffix}`.

Whatever the folder ends up called, `_export_manifest.json` is written inside
it with the environment, server, suffix, run commit, export timestamp and every
table's row count and file size. A folder name can be changed by anyone; that
file is the record.

Usage:
    python dump_all_progress.py
    python dump_all_progress.py --environment azure_smoke
    python dump_all_progress.py --dsn "postgresql://..."     # explicit override

Size note: `attention_graph_edges` is the big one. July's 254 million rows came
to 9.5 GB of CSV; August's 98 million will be roughly 3.5 to 4 GB.
"""
import argparse
import datetime
import json
import os
import sys
import time

import subprocess

import yaml

# This file lives at <container>/thesis-training-pipeline/tools/.
# `Thesis` is a container holding three separate projects, not a project
# itself, so nothing executable belongs at its root: a script there has no
# virtual environment and no repository, which is how this one ended up
# reaching for a driver that was not installed.
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.dirname(TOOLS_DIR)                 # thesis-training-pipeline
CONTAINER_DIR = os.path.dirname(DEFAULT_REPO)             # Thesis
DEFAULT_RESULTS = os.path.join(CONTAINER_DIR, "aug1_download")
DEFAULT_OUT_PARENT = CONTAINER_DIR                        # beside db_export (July)


def say(s: str) -> None:
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:,.1f} {u}"
        n /= 1024
    return f"{n:,.1f} TB"


def hms(s: float) -> str:
    if s != s or s == float("inf"):
        return "--:--"
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def read_env_file(path: str) -> dict[str, str]:
    """Parse .env.azure. Same format Read-EnvFile in common.ps1 expects:
    KEY=value per line, # comments, blank lines ignored."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Copy .env.azure.example to .env.azure and fill it in."
        )
    out = {}
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def build_dsn(repo: str, environment: str, database: str) -> tuple[str, str]:
    """Return (dsn, suffix), derived the same way the deploy scripts derive it."""
    deployment = yaml.safe_load(
        open(os.path.join(repo, "configs", "deployment.yaml"), encoding="utf-8").read()
    )
    env = deployment["environments"][environment]
    user = deployment["admin"]["db_user"]

    secrets = read_env_file(os.path.join(repo, ".env.azure"))
    password = secrets.get("AZURE_DB_ADMIN_PASSWORD", "")
    if not password:
        raise ValueError("AZURE_DB_ADMIN_PASSWORD is missing from .env.azure")
    suffix = secrets.get("AZURE_RESOURCE_SUFFIX", "").strip().lower()

    server = f"{env['db_server']}{suffix}"
    dsn = (
        f"postgresql://{user}:{password}@{server}.postgres.database.azure.com"
        f":5432/{database}?sslmode=require"
    )
    return dsn, suffix


def run_commit_from_artefacts(results_dir: str) -> str | None:
    """Read `git_commit` from the first metadata.json under results_dir.

    This is the run's own record: the hash was compiled into the container
    image at build time, and the provisioner refuses to build a production
    image from a dirty tree, so a recorded hash cannot point at code that
    differs from what ran. Reading it here rather than from the local
    repository is the difference between provenance and a guess.

    Returns None if nothing is downloaded yet.
    """
    if not os.path.isdir(results_dir):
        return None
    for root, _dirs, files in os.walk(results_dir):
        if "metadata.json" in files:
            try:
                with open(os.path.join(root, "metadata.json"), encoding="utf-8") as f:
                    commit = json.load(f).get("git_commit", "")
                if commit and commit != "unknown":
                    return commit
            except Exception:
                continue
    return None


def tag_for_commit(repo: str, commit: str) -> str | None:
    """The tag pointing at the run's commit, e.g. `results-2026-08-16`.

Recorded in `_export_manifest.json` alongside the hash, but NOT used for
    the folder name: the hash is the identifier the artefacts themselves carry,
    so the folder matches what a job recorded about itself.

    Returns None when the commit carries no tag, which is worth noticing on its
    own: a production run should be tagged.
    """
    if not commit or not os.path.isdir(os.path.join(repo, ".git")):
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", repo, "tag", "--points-at", commit],
            stderr=subprocess.DEVNULL, timeout=10,
        ).decode().split()
    except Exception:
        return None
    # Deterministic if several tags point at one commit.
    return sorted(out)[0] if out else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", default="azure_production")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--database", default="manifest")
    parser.add_argument("--dsn", default=None, help="explicit override; normally unnecessary")
    parser.add_argument("--out", default=None, help="default: db_export_<suffix>_<short commit>")
    parser.add_argument(
        "--results-dir", default=DEFAULT_RESULTS,
        help="downloaded artefacts, read only to recover the run's git commit",
    )
    parser.add_argument("--run-commit", default=None, help="override the detected commit")
    parser.add_argument("--run-tag", default=None, help="override the detected tag")
    parser.add_argument("--force", action="store_true", help="overwrite an existing export")
    args = parser.parse_args()

    if args.dsn:
        dsn, suffix = args.dsn, "custom"
    else:
        dsn, suffix = build_dsn(args.repo, args.environment, args.database)

    commit = args.run_commit or run_commit_from_artefacts(args.results_dir)
    tag = args.run_tag or tag_for_commit(args.repo, commit or "")
    if args.out:
        out = args.out
    elif commit:
        out = os.path.join(DEFAULT_OUT_PARENT, f"db_export_{suffix or 'default'}_{commit[:7]}")
    else:
        out = os.path.join(DEFAULT_OUT_PARENT, f"db_export_{suffix or 'default'}")
    os.makedirs(out, exist_ok=True)

    existing = [f for f in os.listdir(out) if f.endswith(".csv")]
    if existing and not args.force:
        say(f"REFUSING: {out} already holds {len(existing)} CSV files:")
        for f in sorted(existing):
            say(f"  {f}")
        say("\nPass --out to write elsewhere, or --force to overwrite. This guard")
        say("exists because the original script would have overwritten the July export.")
        return 1

    # Never print the password.
    say(f"environment : {args.environment}")
    say(f"server      : {dsn.split('@', 1)[1].split(':', 1)[0]}")
    say(f"database    : {args.database}")
    say(f"run commit  : {commit or 'not determined (no downloaded metadata.json found)'}")
    say(f"run tag     : {tag or 'none (this commit carries no tag)'}")
    say(f"output      : {out}\n")

    import psycopg2  # late import: keeps the helpers importable without a driver

    with psycopg2.connect(dsn) as c, c.cursor() as cur:
        cur.execute(
            "select table_name from information_schema.tables "
            "where table_schema='public' order by table_name"
        )
        tables = [r[0] for r in cur.fetchall()]
        say(f"{len(tables)} tables: {', '.join(tables)}")
        counts = {}
        for t in tables:
            say(f"  counting {t} ... (slow on attention_graph_edges)")
            cur.execute(f'select count(*) from "{t}"')
            counts[t] = cur.fetchone()[0]
            say(f"  {t:<26} {counts[t]:>12,} rows")
    say("")

    for i, t in enumerate(tables, 1):
        p = os.path.join(out, t + ".csv")
        total = counts[t]
        say(f"[{i}/{len(tables)}] exporting {t} -> {t}.csv")
        start = time.time()

        # psycopg2's copy_expert streams into any object with .write(), so a
        # counting wrapper gives byte and row progress without buffering the
        # table in memory. attention_graph_edges is ~98 million rows; holding
        # it would not fit.
        class _Counter:
            def __init__(self, fh):
                self.fh = fh
                self.rows = 0
                self.bytes = 0
                self.last = 0.0

            def write(self, b):
                if isinstance(b, str):
                    b = b.encode("utf-8")
                self.fh.write(b)
                self.bytes += len(b)
                self.rows += b.count(b"\n")
                now = time.time()
                if now - self.last > 0.25:
                    self.last = now
                    el = now - start
                    r = self.rows / el if el else 0
                    pct = self.rows / total * 100 if total else 100
                    eta = (total - self.rows) / r if r else float("inf")
                    sys.stdout.write(
                        f"\r    {self.rows:>12,}/{total:,}  {pct:5.1f}%  "
                        f"{human(self.bytes):>10}  {r:,.0f} rows/s  ETA {hms(eta)}   "
                    )
                    sys.stdout.flush()
                return len(b)

        with psycopg2.connect(dsn) as c, c.cursor() as cur, open(p, "wb") as f:
            counter = _Counter(f)
            cur.copy_expert(f'COPY (SELECT * FROM "{t}") TO STDOUT WITH CSV HEADER', counter)
        w, nb = counter.rows, counter.bytes
        say(f"\r    {w:>12,} rows  {human(nb):>10}  in {hms(time.time() - start)}  DONE"
            + " " * 30)

    # The record. A folder name can be renamed; this cannot be renamed away.
    manifest = {
        "environment": args.environment,
        "server": dsn.split("@", 1)[1].split(":", 1)[0],
        "database": args.database,
        "resource_suffix": suffix,
        "run_git_commit": commit,
        "run_tag": tag,
        "exported_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "tables": {
            t: {
                "rows": counts[t],
                "bytes": os.path.getsize(os.path.join(out, t + ".csv"))
                if os.path.exists(os.path.join(out, t + ".csv")) else None,
            }
            for t in tables
        },
    }
    with open(os.path.join(out, "_export_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    say("\nfiles:")
    for t in tables:
        p = os.path.join(out, t + ".csv")
        if os.path.exists(p):
            say(f"  {t + '.csv':<30} {human(os.path.getsize(p)):>12}")
    say(f"  {'_export_manifest.json':<30} {'provenance':>12}")
    say(f"\nAll {len(tables)} tables exported to {out}")
    say("Check the row counts match, then the Postgres server can be deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
