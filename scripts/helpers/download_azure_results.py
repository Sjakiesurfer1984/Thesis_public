# scripts/download_azure_results.py
"""
Downloads all experiment artifacts from Azure Blob Storage to a local directory.

Container names are derived from configs/deployment.yaml for the chosen
environment (tiers x prefix x suffix), so nothing is hardcoded. Pass
--environment to pick which set of containers to pull.

Usage:
    python scripts/download_azure_results.py \
        --account-name thesisfreetiertest \
        --account-key "Q+Q5CIQ..." \
        --environment azure_smoke \
        --output-dir ./azure_results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from azure.storage.blob import BlobServiceClient


def derive_containers(environment: str) -> list[str]:
    """Build the container name list from deployment.yaml, tiers x prefix x suffix.

    Falls back to the azure_smoke test containers only if deployment.yaml
    cannot be read, so the script still runs in a stripped-down checkout.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    deployment_path = repo_root / "configs" / "deployment.yaml"
    try:
        cfg = yaml.safe_load(deployment_path.read_text())
        tiers = cfg["tiers"]
        env = cfg["environments"][environment]
        prefix = env["container_prefix"]
        suffix = env.get("container_suffix", "")
        return [f"{prefix}{t}{suffix}" for t in tiers]
    except Exception as exc:  # noqa: BLE001
        print(f"Could not derive containers from deployment.yaml ({exc}); using smoke defaults.")
        return ["thesis-tier1-test", "thesis-tier2-test",
                "thesis-tier3-test", "thesis-tier4-test"]


def download_container(
    client: BlobServiceClient,
    container_name: str,
    output_root: Path,
) -> int:
    container = client.get_container_client(container_name)
    blobs = list(container.list_blobs())
    print(f"\n{container_name}: {len(blobs)} blobs")

    for blob in blobs:
        dest = output_root / container_name / blob.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = container.download_blob(blob.name).readall()
        dest.write_bytes(data)
        print(f"  {blob.name}  ({len(data):,} bytes)")

    return len(blobs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--account-name", required=True)
    parser.add_argument("--account-key", required=True)
    parser.add_argument(
        "--environment",
        default="azure_smoke",
        help="deployment.yaml environment whose containers to pull (default: azure_smoke)",
    )
    parser.add_argument(
        "--containers",
        nargs="+",
        default=None,
        help="explicit container names; overrides --environment derivation",
    )
    parser.add_argument("--output-dir", default="./azure_results")
    args = parser.parse_args()

    containers = args.containers if args.containers else derive_containers(args.environment)

    client = BlobServiceClient(
        account_url=f"https://{args.account_name}.blob.core.windows.net",
        credential=args.account_key,
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    total = sum(download_container(client, c, output) for c in containers)

    print(f"\nDone. {total} files in {output.resolve()}")


if __name__ == "__main__":
    main()




