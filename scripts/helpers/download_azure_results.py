# scripts/helpers/download_azure_results.py
"""Download every experiment artefact from Azure Blob Storage to a local tree.

WHERE CONTAINER NAMES COME FROM, AND WHY IT CHANGED
---------------------------------------------------
This script used to build container names as `prefix + tier + suffix` from
`configs/deployment.yaml`. That is a second, independent source of truth for a
name the running job already decides for itself, and the two drifted:

  configs/infrastructure/production.yaml   5 -> "thesis-tier2b"   (what the job writes)
  deployment.yaml prefix + tier + suffix   5 -> "thesis-tier5"    (what this derived)

The consequence was silent and total. The provisioner created an empty
`thesis-tier5`, the job auto-created and wrote to `thesis-tier2b`, and this
script would have downloaded the empty one, found nothing for Tier 2B, and
reported success. An entire tier of a four-day run would have gone missing at
the download step with no error anywhere.

So the `buckets:` map in the environment's infrastructure config is now the
single source of truth, because it is the map the running job actually uses to
write. Everything else reads it. `tests/test_container_naming_agreement.py`
asserts the invariant so the two cannot drift again.

FAILURE BEHAVIOUR
-----------------
The old fallback returned the smoke-test container names when the config could
not be read, which meant a misconfigured production download would quietly pull
the wrong containers. It now raises. A download that cannot determine what to
download must stop, not guess.

Usage:
    python scripts/helpers/download_azure_results.py \
        --account-name thesisartifactsaug26 \
        --account-key "..." \
        --environment azure_production \
        --output-dir ./thesis_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def containers_for_environment(
    environment: str, repo_root: Path | None = None
) -> dict[int, str]:
    """Return {tier: container name} for one deployment environment.

    Read from the environment's infrastructure config `storage.buckets`, which
    is the same map `src/common/config/infrastructure.py` hands to the running
    job. Deriving the name from the tier integer is precisely the mistake this
    function exists to stop, so it is not done here and must not be reintroduced.

    Raises rather than falling back. See the module docstring.
    """
    root = repo_root or REPO_ROOT
    deployment = _load(root / "configs" / "deployment.yaml")

    tiers = [int(t) for t in deployment["tiers"]]
    try:
        env = deployment["environments"][environment]
    except KeyError:
        known = sorted(deployment.get("environments", {}))
        raise KeyError(
            f"unknown environment {environment!r}. deployment.yaml defines: {known}"
        ) from None

    infra_path = root / env["infra_config"]
    buckets_raw = _load(infra_path)["storage"]["buckets"]
    buckets = {int(k): str(v) for k, v in buckets_raw.items()}

    missing = [t for t in tiers if t not in buckets]
    if missing:
        raise ValueError(
            f"{infra_path.name} has no bucket for tier(s) {missing}. "
            f"deployment.yaml declares tiers {tiers}. A tier without a bucket "
            f"writes nowhere and downloads as silently empty."
        )
    extra = [t for t in buckets if t not in tiers]
    if extra:
        raise ValueError(
            f"{infra_path.name} defines buckets for tier(s) {extra}, which are "
            f"not in deployment.yaml's tiers {tiers}. One of the two is stale."
        )
    return {t: buckets[t] for t in tiers}


def download_container(client, container_name: str, output_root: Path, quiet: bool = False) -> int:
    container = client.get_container_client(container_name)
    blobs = list(container.list_blobs())
    print(f"\n{container_name}: {len(blobs)} blobs")
    if not blobs:
        # An empty container at this point almost always means a naming
        # disagreement, which is the failure this script was rewritten to
        # prevent. Say so rather than printing a bare zero.
        print(f"  WARNING: {container_name} is empty. If a tier is expected here, "
              f"the buckets map and the actual write location disagree.")
    for blob in blobs:
        dest = output_root / container_name / blob.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(container.download_blob(blob.name).readall())
        if not quiet:
            print(f"  {blob.name}  ({blob.size:,} bytes)")
    return len(blobs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--account-name", required=True)
    parser.add_argument("--account-key", required=True)
    parser.add_argument(
        "--environment",
        default="azure_production",
        help="deployment.yaml environment whose containers to pull",
    )
    parser.add_argument(
        "--containers", nargs="+", default=None,
        help="explicit container names; overrides the config map. Use only to "
             "recover from a known disagreement, never routinely.",
    )
    parser.add_argument("--output-dir", default="./thesis_data")
    parser.add_argument("--quiet", action="store_true", help="one line per container")
    args = parser.parse_args()

    from azure.storage.blob import BlobServiceClient  # late import: optional dep

    if args.containers:
        containers = list(args.containers)
        print(f"Using {len(containers)} explicitly named containers (config map bypassed).")
    else:
        mapping = containers_for_environment(args.environment)
        containers = list(mapping.values())
        print(f"Containers for {args.environment}, from the buckets map:")
        for tier, name in sorted(mapping.items()):
            print(f"  tier {tier} -> {name}")

    client = BlobServiceClient(
        account_url=f"https://{args.account_name}.blob.core.windows.net",
        credential=args.account_key,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    total = sum(download_container(client, c, output, args.quiet) for c in containers)
    print(f"\nDone. {total} files in {output.resolve()}")


if __name__ == "__main__":
    main()
