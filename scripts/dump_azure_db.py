#!/usr/bin/env python
"""Dump the Azure experiment database to a local archive for offline querying.

Reads the DB server name from configs/deployment.yaml for the chosen
environment and the admin password from .env.azure, assembles the Azure DSN,
and dumps the whole database via pg_dump into a compressed archive. Then
prints the exact pg_restore command to load it into your local
docker-compose Postgres so you can run SQL against it locally.

Usage:
    python scripts/dump_azure_db.py --environment azure_smoke
    python scripts/dump_azure_db.py --environment azure_production --out ./db_dumps/prod.dump

Then (with the local stack running via docker compose):
    <the pg_restore command this script prints>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the repo root is on sys.path so `import src...` resolves whether this
# script is run directly (python scripts/dump_azure_db.py) or as a module. In
# the container PYTHONPATH=/app handles this; locally nothing does, so the
# script makes itself self-contained rather than depending on how it is invoked.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import yaml

from src.common.export.postgres_export import (
    AzureFirewallManager,
    PgDumpArchiver,
    restore_command,
)


def read_env_value(env_path: Path, key: str) -> str | None:
    if not env_path.exists():
        return None
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip()
    return None


def build_azure_connection(environment: str, repo_root: Path):
    """Assemble Azure Postgres connection details from deployment.yaml + .env.azure.

    Returns (dsn, resource_group, server). Mirrors how database.ps1 builds
    them: user, password, server host, db name. The optional
    AZURE_RESOURCE_SUFFIX is applied to the server name exactly as the
    provisioning does, so the host matches a suffixed deployment.
    """
    deployment = yaml.safe_load((repo_root / "configs" / "deployment.yaml").read_text())
    env = deployment["environments"][environment]

    suffix = read_env_value(repo_root / ".env.azure", "AZURE_RESOURCE_SUFFIX") or ""
    password = read_env_value(repo_root / ".env.azure", "AZURE_DB_ADMIN_PASSWORD")
    if not password:
        raise SystemExit("AZURE_DB_ADMIN_PASSWORD not set in .env.azure")

    db_user = deployment["admin"]["db_user"]
    resource_group = f"{env['resource_group']}{suffix}"
    server = f"{env['db_server']}{suffix}"
    host = f"{server}.postgres.database.azure.com"
    db_name = "manifest"

    dsn = f"postgresql://{db_user}:{password}@{host}:5432/{db_name}"
    return dsn, resource_group, server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", default="azure_smoke",
                        help="deployment.yaml environment whose database to dump")
    parser.add_argument("--out", default=None,
                        help="output archive path (default: ./db_dumps/<environment>.dump)")
    parser.add_argument("--local-dsn",
                        default="postgresql://postgres:postgres@localhost:5432/manifest",
                        help="local DSN to print in the restore command")
    parser.add_argument("--no-firewall", action="store_true",
                        help="skip auto-adding this machine's IP to the DB firewall")
    parser.add_argument("--pg-version", default=None,
                        help="pin pg_dump to this major version (e.g. 16) so the "
                             "archive matches the local server you will restore into")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_path = Path(args.out) if args.out else repo_root / "db_dumps" / f"{args.environment}.dump"

    source_dsn, resource_group, server = build_azure_connection(args.environment, repo_root)

    # Ensure this machine's IP can reach the server. The DB firewall only
    # admits IPs it has been told about; a new laptop or a changed IP would
    # otherwise time out. This adds the current IP (idempotent per machine)
    # so the dump works from anywhere with no manual firewall step. Skippable
    # with --no-firewall for locked-down setups where rules are managed
    # centrally.
    if not args.no_firewall:
        try:
            ip = AzureFirewallManager().ensure_rule(resource_group, server)
            print(f"Firewall: this machine ({ip}) can reach {server}.")
        except Exception as exc:  # noqa: BLE001
            print(f"Firewall step failed: {exc}")
            print("If you manage firewall rules yourself, rerun with --no-firewall.")
            raise SystemExit(1)

    print(f"Dumping {args.environment} database to {out_path} ...")
    from src.common.export.postgres_export import PgToolLocator
    locator = PgToolLocator(preferred_version=args.pg_version) if args.pg_version else None
    archive = PgDumpArchiver(locator=locator).dump(source_dsn, out_path)
    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"Done. Archive: {archive} ({size_mb:.1f} MB)")

    print("\nTo query it locally, start the local stack, then restore:")
    print("  docker compose -f docker/docker-compose.local.yml up -d postgres")
    print("  " + " ".join(restore_command(archive, args.local_dsn)))
    print("\nThen connect and run SQL, e.g.:")
    print(f"  psql \"{args.local_dsn}\" -c \"SELECT regime, COUNT(*) FROM attention_graph_meta GROUP BY regime;\"")


if __name__ == "__main__":
    main()
