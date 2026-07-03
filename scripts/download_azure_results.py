# scripts/download_azure_results.py
"""
Downloads all experiment artifacts from Azure Blob Storage to a local directory.

Usage:
    python scripts/download_azure_results.py \
        --account-name thesisfreetiertest \
        --account-key "Q+Q5CIQ..." \
        --output-dir ./azure_results
"""

from __future__ import annotations

import argparse
from pathlib import Path

from azure.storage.blob import BlobServiceClient


DEFAULT_CONTAINERS = [
    "thesis-tier1-test",
    "thesis-tier2-test",
    "thesis-tier3-test",
    "thesis-tier4-test",
]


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
        "--containers",
        nargs="+",
        default=DEFAULT_CONTAINERS,
    )
    parser.add_argument("--output-dir", default="./azure_results")
    args = parser.parse_args()

    client = BlobServiceClient(
        account_url=f"https://{args.account_name}.blob.core.windows.net",
        credential=args.account_key,
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    total = sum(download_container(client, c, output) for c in args.containers)

    print(f"\nDone. {total} files in {output.resolve()}")


if __name__ == "__main__":
    main()




