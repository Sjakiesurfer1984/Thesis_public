#!/usr/bin/env python
"""Restore an Azure dump into the local PostgreSQL, in one command.

Pairs with dump_azure_db.py. It:
  1. finds the local PostgreSQL client tools, pinned to the major version
     that matches the local server (so a newer-format archive is never fed
     to an older pg_restore, and vice versa),
  2. creates the target database if it is absent,
  3. restores the dump into it.

Port and version default sensibly but are overridable, so the common local
setup (a single native server) works with no flags, and a non-standard port
(e.g. 5433 when two servers were once installed) is one flag away.

Usage:
    python scripts/restore_local_db.py
    python scripts/restore_local_db.py --port 5433 --pg-version 16
    python scripts/restore_local_db.py --dump db_dumps/azure_production.dump
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.common.export.postgres_export import (  # noqa: E402
    DatabaseRestorer,
    PgToolLocator,
)


def detect_server_version(locator: PgToolLocator, host: str, port: int,
                          user: str, password: str) -> str | None:
    """Ask the running server its major version via psql, so the client
    tools can be pinned to match. Returns e.g. '16', or None if it cannot
    be determined (in which case the caller falls back to newest).
    """
    try:
        psql = locator.locate("psql")
    except RuntimeError:
        return None
    dsn = f"postgresql://{user}:{password}@{host}:{port}/postgres"
    result = subprocess.run(
        [psql, dsn, "-tAc", "SHOW server_version_num"],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not result.stdout.strip().isdigit():
        return None
    # server_version_num is like 160004 -> major 16
    return str(int(result.stdout.strip()) // 10000)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", default="db_dumps/azure_smoke.dump",
                        help="path to the dump archive to restore")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5432,
                        help="local Postgres port (5433 if a second server took 5432)")
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--password",
                        default=os.environ.get("LOCAL_PG_PASSWORD", "postgres"),
                        help="local Postgres password (or set LOCAL_PG_PASSWORD env var)")
    parser.add_argument("--dbname", default="manifest",
                        help="target database name to create and restore into")
    parser.add_argument("--pg-version", default=None,
                        help="pin client tools to this major version (e.g. 16); "
                             "auto-detected from the server if omitted")
    args = parser.parse_args()

    dump_path = (_REPO_ROOT / args.dump) if not Path(args.dump).is_absolute() else Path(args.dump)
    if not dump_path.exists():
        raise SystemExit(f"Dump not found: {dump_path}")

    # Pin client tools to the server's version so archive formats always match.
    probe_locator = PgToolLocator(preferred_version=args.pg_version)
    version = args.pg_version or detect_server_version(
        probe_locator, args.host, args.port, args.user, args.password
    )
    if version:
        print(f"Using PostgreSQL {version} client tools to match the local server.")
    else:
        print("Could not detect server version; using newest installed client tools.")
    locator = PgToolLocator(preferred_version=version)

    admin_dsn = f"postgresql://{args.user}:{args.password}@{args.host}:{args.port}/postgres"
    target_dsn = f"postgresql://{args.user}:{args.password}@{args.host}:{args.port}/{args.dbname}"

    restorer = DatabaseRestorer(locator=locator)

    print(f"Ensuring database '{args.dbname}' exists on {args.host}:{args.port} ...")
    restorer.ensure_database(admin_dsn, args.dbname)

    print(f"Restoring {dump_path.name} into '{args.dbname}' ...")
    restorer.restore(dump_path, target_dsn)

    print("\nDone. Connect a GUI (DBeaver, pgAdmin) with:")
    print(f"  host: {args.host}   port: {args.port}   database: {args.dbname}   user: {args.user}")
    print("Or query from the terminal, e.g.:")
    print(f"  psql \"{target_dsn}\" -c \"SELECT tier, COUNT(*) FROM manifest GROUP BY tier ORDER BY tier;\"")


if __name__ == "__main__":
    main()
