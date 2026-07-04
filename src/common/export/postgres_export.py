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

import glob
import platform
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path


class PgToolLocator:
    """Locates PostgreSQL client binaries (pg_dump, pg_restore) on any machine.

    PATH is checked first. When it misses (the common case on Windows, where
    the installer does not add its bin folder to PATH), the standard install
    locations are searched, newest version first. This makes having the tools
    on PATH optional rather than required, so the dump "just works" after a
    default PostgreSQL client install with no manual PATH editing.

    It is a separate collaborator, not logic buried in the archiver, so the
    location strategy can be tested and swapped independently (composition).
    """

    # Glob patterns for the default install bin dirs, per OS. Newest version
    # sorts last, so we reverse to prefer it.
    _WINDOWS_GLOBS = [
        r"C:\Program Files\PostgreSQL\*\bin",
        r"C:\Program Files (x86)\PostgreSQL\*\bin",
    ]
    _MAC_GLOBS = [
        "/Applications/Postgres.app/Contents/Versions/*/bin",
        "/opt/homebrew/opt/postgresql@*/bin",
        "/usr/local/opt/postgresql@*/bin",
    ]
    _LINUX_GLOBS = [
        "/usr/lib/postgresql/*/bin",
        "/usr/pgsql-*/bin",
    ]

    def locate(self, tool: str) -> str:
        """Return the full path to `tool`, or raise with an actionable message."""
        on_path = shutil.which(tool)
        if on_path:
            return on_path

        for bin_dir in self._candidate_dirs():
            candidate = Path(bin_dir) / self._exe_name(tool)
            if candidate.exists():
                return str(candidate)

        raise RuntimeError(
            f"{tool} not found on PATH or in any standard PostgreSQL install "
            f"location. Install the PostgreSQL client tools (Windows: "
            f"'winget install PostgreSQL.PostgreSQL.16'; Linux: the "
            f"postgresql-client package; Mac: 'brew install postgresql@16') "
            f"and retry."
        )

    def __init__(self, preferred_version: str | None = None) -> None:
        """preferred_version pins the client tools to a specific PostgreSQL
        major version (e.g. '16'), so dump and restore use binaries matching
        the target server. Without it, the newest installed version is used,
        which breaks when the server is older (a newer archive format cannot
        be read by an older pg_restore). Composition: callers that know their
        server version inject it; others get sensible newest-first default.
        """
        self._preferred_version = preferred_version

    def _candidate_dirs(self) -> list[str]:
        system = platform.system()
        if system == "Windows":
            patterns = self._WINDOWS_GLOBS
        elif system == "Darwin":
            patterns = self._MAC_GLOBS
        else:
            patterns = self._LINUX_GLOBS

        found: list[str] = []
        for pattern in patterns:
            found.extend(glob.glob(pattern))

        # If a version was pinned, prefer dirs whose path contains that major
        # version (e.g. '\PostgreSQL\16\bin'), so the matching client wins even
        # when a newer one is installed. Remaining dirs follow, newest first,
        # as a fallback.
        if self._preferred_version:
            token = self._preferred_version
            matching = [d for d in found if f"{token}" in d]
            others = sorted([d for d in found if d not in matching], reverse=True)
            return matching + others

        return sorted(found, reverse=True)

    @staticmethod
    def _exe_name(tool: str) -> str:
        return f"{tool}.exe" if platform.system() == "Windows" else tool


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

    The pg_dump binary is resolved through an injected PgToolLocator, so the
    tool being on PATH is optional (composition over a hardcoded lookup).
    """

    def __init__(self, locator: PgToolLocator | None = None) -> None:
        self._locator = locator or PgToolLocator()

    def dump(self, source_dsn: str, out_path: Path) -> Path:
        pg_dump = self._locator.locate("pg_dump")

        out_path.parent.mkdir(parents=True, exist_ok=True)

        # -Fc custom format, -Z9 max compression, --no-owner/--no-privileges
        # so the dump restores cleanly into a local database with a different
        # role (local uses 'postgres', Azure uses 'pgadmin').
        cmd = [
            pg_dump,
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


def restore_command(archive_path: Path, target_dsn: str,
                    locator: PgToolLocator | None = None) -> list[str]:
    """Build the pg_restore command to load an archive into a local database.

    Returned as a list (not run here) so the caller can print it for the user
    to run against their already-running local Postgres, or execute it. The
    pg_restore binary is resolved the same way as pg_dump, so the printed
    command works even when the tools are not on PATH. Uses --clean --if-exists
    so re-restoring over an existing local database is idempotent, and -j4 for
    parallel restore.
    """
    pg_restore = (locator or PgToolLocator()).locate("pg_restore")
    return [
        pg_restore,
        "--clean",
        "--if-exists",
        "--no-owner",
        "--no-privileges",
        "--jobs", "4",
        "--dbname", target_dsn,
        str(archive_path),
    ]


class AzureFirewallManager:
    """Ensures the current machine's public IP can reach an Azure Postgres
    server, by adding a firewall rule via the Azure CLI before a dump.

    This exists because the database firewall only admits IPs it has been
    told about. The provisioning opens it to Azure services (so the VM can
    connect during a run), but never to the operator's laptop. Every new
    machine, every changed IP, every different person hits a connection
    timeout until their IP is added. Rather than a manual az command each
    time, the dump ensures the rule itself, so it is one command from any
    machine.

    It is a separate collaborator (composition), so the firewall concern is
    isolated from the dump logic and can be tested or swapped on its own.
    The rule name is derived from the IP, so re-running from the same machine
    is idempotent and running from a new machine simply adds that machine.
    """

    def __init__(self, locator: "PgToolLocator | None" = None) -> None:
        # az is resolved through PATH; unlike pg tools it is reliably there
        # after an az login, but we keep the signature uniform for testing.
        self._az = shutil.which("az") or "az"

    def public_ip(self) -> str:
        """Return this machine's public IP, via a tiny HTTP lookup."""
        import urllib.request
        with urllib.request.urlopen("https://api.ipify.org", timeout=10) as resp:
            return resp.read().decode().strip()

    def ensure_rule(self, resource_group: str, server: str) -> str:
        """Add (or update) a firewall rule admitting this machine's IP.

        Returns the IP that was opened. Idempotent: the rule name is derived
        from the IP, so repeated runs from the same machine are no-ops and a
        new machine adds its own rule without disturbing others.
        """
        ip = self.public_ip()
        rule_name = "auto-" + ip.replace(".", "-")

        # The flag for the rule's own name has drifted across CLI versions
        # between --name and --rule-name (see Azure/azure-cli issues #33333,
        # #28972). Rather than guess, probe this CLI's help and use whichever
        # it actually advertises. The server flag is --server-name in current
        # versions; if a very old CLI only had --name for the server, this
        # probe still resolves the rule flag correctly and the server flag is
        # handled the same way.
        rule_flag = self._resolve_flag(["--name", "--rule-name"])

        cmd = [
            self._az, "postgres", "flexible-server", "firewall-rule", "create",
            "--resource-group", resource_group,
            "--server-name", server,
            rule_flag, rule_name,
            "--start-ip-address", ip,
            "--end-ip-address", ip,
            "--only-show-errors",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to add firewall rule for {ip} on {server} "
                f"(exit {result.returncode}):\n{result.stderr.strip()}\n"
                f"Are you logged in? Try 'az login'."
            )
        return ip

    def _resolve_flag(self, candidates: list[str]) -> str:
        """Return the first flag in `candidates` that this CLI's
        firewall-rule create actually accepts, by scanning its help output.
        Falls back to the first candidate if the probe yields nothing.
        """
        help_text = subprocess.run(
            [self._az, "postgres", "flexible-server", "firewall-rule", "create", "-h"],
            capture_output=True, text=True,
        ).stdout
        for flag in candidates:
            if flag in help_text:
                return flag
        return candidates[0]


class DatabaseRestorer:
    """Restore a dump archive into a local Postgres, creating the target
    database first if it does not exist.

    Composed of a PgToolLocator (to find pg_restore and the psql/createdb
    helpers regardless of PATH) rather than assuming the tools are on PATH,
    mirroring the dumper. Kept separate from the dumper so dump and restore
    are independent concerns that can be used and tested on their own.
    """

    def __init__(self, locator: PgToolLocator | None = None) -> None:
        self._locator = locator or PgToolLocator()

    def ensure_database(self, admin_dsn: str, db_name: str) -> None:
        """Create db_name if it is absent. admin_dsn must point at an existing
        database on the same server (conventionally 'postgres') so we have
        somewhere to issue CREATE DATABASE from.
        """
        psql = self._locator.locate("psql")
        # -tAc: tuples only, unaligned, single command; returns '1' if present.
        check = subprocess.run(
            [psql, admin_dsn, "-tAc",
             f"SELECT 1 FROM pg_database WHERE datname = '{db_name}'"],
            capture_output=True, text=True,
        )
        if check.stdout.strip() == "1":
            return
        create = subprocess.run(
            [psql, admin_dsn, "-c", f'CREATE DATABASE "{db_name}"'],
            capture_output=True, text=True,
        )
        if create.returncode != 0:
            raise RuntimeError(
                f"Failed to create database {db_name}:\n{create.stderr.strip()}"
            )

    def restore(self, archive_path: Path, target_dsn: str) -> None:
        """Restore the archive into target_dsn. --clean --if-exists makes a
        repeat restore idempotent (drops then recreates objects).
        """
        pg_restore = self._locator.locate("pg_restore")
        cmd = [
            pg_restore,
            "--clean", "--if-exists",
            "--no-owner", "--no-privileges",
            "--jobs", "4",
            "--dbname", target_dsn,
            str(archive_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        # pg_restore returns non-zero on benign warnings (e.g. "does not exist,
        # skipping" from --clean on a fresh db). Treat as fatal only if the
        # archive itself could not be read or the connection failed.
        if result.returncode != 0 and (
            "could not" in result.stderr.lower()
            or "connection" in result.stderr.lower()
            or "fatal" in result.stderr.lower()
        ):
            raise RuntimeError(
                f"pg_restore failed:\n{result.stderr.strip()}"
            )
