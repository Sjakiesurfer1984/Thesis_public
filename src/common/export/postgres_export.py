"""Dump the Azure Postgres database so it can be queried locally.

The pipeline splits its output across two stores. Dense tensors and the six
per-checkpoint artifacts go to blob storage (pulled by
download_azure_results.py). The queryable instrumentation lives in Postgres:
the job manifest, the sweep results, and the attention-graph tables (per-day
metadata, sparse top-K edges, and the 38-column daily statistics).

Rather than flattening those tables to CSV (which loses the ability to run
SQL and does not scale to the production dataset), this dumps the WHOLE
database with pg_dump into a compressed custom-format archive. You restore
that archive into the local docker-compose Postgres and query it exactly as
it ran on Azure, locally and fast.

Design (Strategy pattern, matching the artifact-writer and provision layers):
  - DatabaseDumper is the strategy interface: given a source DSN, produce a
    local artifact.
  - PgDumpArchiver is the default concrete strategy: pg_dump in custom
    format (-Fc), compressed and restorable with pg_restore, including
    parallel restore. A plain-SQL strategy could be added later without
    touching callers.

pg_dump and pg_restore are external binaries (shipped with any Postgres
client install). They are not Python libraries, so this module shells out to
them and fails with a clear, actionable message if they are not on PATH.
"""
from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path


class DatabaseDumper(ABC):
    """Strategy: produce a local, restorable copy of a remote database."""

    @abstractmethod
    def dump(self, source_dsn: str, out_path: Path) -> Path:
        """Dump the database at source_dsn to out_path. Returns the file written."""
        raise NotImplementedError


class PgDumpArchiver(DatabaseDumper):
    """Default strategy: pg_dump custom-format archive (-Fc).

    Custom format is compressed, smaller than plain SQL, and restores with
    pg_restore including parallel workers. It is the right choice for the
    production-scale daily_statistics and attention_graph_edges tables.
    """

    def dump(self, source_dsn: str, out_path: Path) -> Path:
        if shutil.which("pg_dump") is None:
            raise RuntimeError(
                "pg_dump not found on PATH. Install the PostgreSQL client tools "
                "(e.g. 'winget install PostgreSQL.PostgreSQL' on Windows, or the "
                "postgresql-client package on Linux) and retry."
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)

        # -Fc custom format, -Z9 max compression, --no-owner/--no-privileges
        # so the dump restores cleanly into a local database with a different
        # role (local uses 'postgres', Azure uses 'pgadmin').
        cmd = [
            "pg_dump",
            "--format=custom",
            "--compress=9",
            "--no-owner",
            "--no-privileges",
            "--file", str(out_path),
            source_dsn,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"pg_dump failed (exit {result.returncode}):\n{result.stderr.strip()}"
            )

        return out_path


def restore_command(archive_path: Path, target_dsn: str) -> list[str]:
    """Build the pg_restore command to load an archive into a local database.

    Returned as a list (not run here) so the caller can print it for the user
    to run against their already-running local Postgres, or execute it. Uses
    --clean --if-exists so re-restoring over an existing local database is
    idempotent, and -j4 for parallel restore.
    """
    return [
        "pg_restore",
        "--clean",
        "--if-exists",
        "--no-owner",
        "--no-privileges",
        "--jobs", "4",
        "--dbname", target_dsn,
        str(archive_path),
    ]
