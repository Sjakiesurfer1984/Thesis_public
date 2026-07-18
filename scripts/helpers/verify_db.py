#!/usr/bin/env python
"""Verify that the Postgres database holds everything the pipeline must save.

Runs a suite of independent checks against a database (by default the local
restored copy) and prints a pass/fail report. This is the guard that would
have caught the silent tier-3 instrumentation drop: it asserts the real
contract (which tiers must have attention data, that edges link to meta,
that the 38-column statistics are populated) rather than just "are there
rows".

Usage (against the local restored database):
    python scripts/verify_db.py --port 5432 --password thesis123

Usage (directly against Azure, read-only):
    python scripts/verify_db.py --dsn "postgresql://pgadmin:...@host:5432/manifest"

Exit code is 0 if every check passes, 1 otherwise, so it can gate a run.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import psycopg2  # noqa: E402

from src.common.export.db_verification import (  # noqa: E402
    DatabaseVerifier,
    default_checks,
)


class Psycopg2QueryAdapter:
    """Adapts a live psycopg2 connection to the QueryPort the checks expect.

    This is the one place that knows about psycopg2; the checks depend only
    on the narrow scalar()/rows() interface (dependency inversion).
    """

    def __init__(self, conn) -> None:
        self._conn = conn

    def scalar(self, sql: str, params: tuple = ()):
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
            return row[0] if row else None

    def rows(self, sql: str, params: tuple = ()):
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()


# ANSI colours; degrade gracefully if not a tty.
def _c(code: str, s: str) -> str:
    return s if not sys.stdout.isatty() else f"\033[{code}m{s}\033[0m"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsn", default=None,
                        help="full DSN to verify; overrides host/port/... below")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5432)
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--password",
                        default=os.environ.get("LOCAL_PG_PASSWORD", "postgres"))
    parser.add_argument("--dbname", default="manifest")
    args = parser.parse_args()

    dsn = args.dsn or (
        f"postgresql://{args.user}:{args.password}@{args.host}:{args.port}/{args.dbname}"
    )

    try:
        conn = psycopg2.connect(dsn)
    except Exception as exc:  # noqa: BLE001
        print(_c("31", f"Could not connect: {exc}"))
        raise SystemExit(2)

    try:
        db = Psycopg2QueryAdapter(conn)
        results = DatabaseVerifier(default_checks()).verify(db)
    finally:
        conn.close()

    print()
    print(_c("1", "Database save-contract verification"))
    print("=" * 60)
    passed = 0
    for r in results:
        tag = _c("32", "PASS") if r.passed else _c("31", "FAIL")
        print(f"[{tag}] {r.name}")
        print(f"        {r.detail}")
        for f in r.findings:
            print(f"          - {f}")
        passed += 1 if r.passed else 0
    print("=" * 60)
    total = len(results)
    summary = f"{passed}/{total} checks passed"
    print(_c("32" if passed == total else "31", summary))

    raise SystemExit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
