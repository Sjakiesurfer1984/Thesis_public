#!/usr/bin/env python3
"""Print the storage container names for one deployment environment.

WHY THIS EXISTS AS A SCRIPT
---------------------------
Two things need to know which container each tier writes to: the provisioner,
which creates them, and the download step, which reads them. Until now each
worked it out independently by deriving `container_prefix + tier +
container_suffix`, while the running job used the `buckets:` map in the
environment's infrastructure config. For tier 5 those disagree: the derivation
gives `thesis-tier5`, the map gives `thesis-tier2b`. The result was an empty
container provisioned, a different one auto-created and written to, and a
download step that would have silently missed an entire tier.

The mapping is now implemented once, in `download_azure_results.py`, and tested
in `tests/test_container_naming_agreement.py`. This script is the shell-facing
front door so `scripts/provision/deployment.ps1` can consume the same answer
rather than re-deriving it. PowerShell's minimal YAML reader only parses
`deployment.yaml`, and the buckets map lives three levels deep in a different
file with integer keys, so teaching it to read that is more fragile than
shelling out to the Python that already owns the question.

Usage:
    python scripts/helpers/container_names.py --environment azure_production
    python scripts/helpers/container_names.py --environment azure_production --with-tier

Exit code is non-zero and stdout is empty if the configs disagree, so a
provisioning run stops rather than creating the wrong containers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_azure_results import containers_for_environment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", required=True)
    parser.add_argument(
        "--with-tier", action="store_true",
        help="print 'tier<TAB>container' instead of bare names",
    )
    args = parser.parse_args()

    try:
        mapping = containers_for_environment(args.environment)
    except Exception as exc:
        print(f"container name resolution failed: {exc}", file=sys.stderr)
        return 1

    for tier, name in sorted(mapping.items()):
        print(f"{tier}\t{name}" if args.with_tier else name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
