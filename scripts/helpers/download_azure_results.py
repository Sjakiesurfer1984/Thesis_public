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

WHAT TO PULL, AND WHY THERE IS A FILTER
---------------------------------------
A full run is about 42 GB, and roughly 40 GB of that is `attention.npz` and
`memory.npz`. Those are the research archive: the dense per-day attention and
memory tensors kept for later work. Thesis B reports none of them directly.

Everything the analysis pipeline reads is in four small files per job, which
come to well under a gigabyte for the whole run. So the archive can stay in
blob storage, which is durable, and be pulled to external storage later,
while the results you actually analyse fit on a laptop.

`--profile results` is that light set. `--profile all` is everything.
`--include` takes explicit filenames when neither fits.

Downloads resume: a file already present with the right size is skipped, so a
run interrupted for space can be restarted without recopying.

Usage:
    # the set the analysis needs, under 1 GB
    python scripts/helpers/download_azure_results.py \
        --account-name thesisartifactsaug26 --account-key "..." \
        --environment azure_production --profile results \
        --output-dir ./thesis_data

    # the full research archive, ~42 GB, point it at a drive that can hold it
    python scripts/helpers/download_azure_results.py \
        --account-name thesisartifactsaug26 --account-key "..." \
        --environment azure_production --profile all \
        --output-dir E:/thesis_archive
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

#: What each profile pulls. `results` is everything the analysis pipeline
#: reads: predictions.npz for every metric and test, metadata.json for the
#: information-set audit and ticker order, metrics.json for the per-job
#: summary, training_curve.json for convergence and early stopping, and
#: graph.npz because it is small and carries the P0.2 evidence.
PROFILES: dict[str, tuple[str, ...] | None] = {
    "results": (
        "predictions.npz",
        "metadata.json",
        "metrics.json",
        "training_curve.json",
        "graph.npz",
    ),
    "all": None,  # no filter
}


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


def wanted(blob_name: str, include: tuple[str, ...] | None) -> bool:
    """Is this blob in the requested set? None means everything."""
    return include is None or blob_name.rsplit("/", 1)[-1] in include


def download_container(
    client,
    container_name: str,
    output_root: Path,
    include: tuple[str, ...] | None = None,
    quiet: bool = False,
    workers: int = 16,
    dry_run: bool = False,
) -> tuple[int, int, int]:
    """Copy one container. Returns (written, skipped, bytes_written).

    Downloads run on a thread pool. The cost here is per-blob HTTPS round trips,
    not bandwidth: a results-profile pull is roughly 3,300 files averaging under
    a megabyte, so sequential downloading spends almost all its time waiting on
    latency. Threads are the right tool because the work is IO-bound and the
    Azure SDK releases the GIL on network calls.
    """
    container = client.get_container_client(container_name)
    blobs = list(container.list_blobs())
    if not blobs:
        # An empty container almost always means a naming disagreement, which
        # is the failure this script was rewritten to prevent. Say so rather
        # than printing a bare zero.
        print(f"\n{container_name}: 0 blobs")
        print(f"  WARNING: {container_name} is empty. If a tier is expected here, "
              f"the buckets map and the actual write location disagree.")
        return 0, 0, 0

    selected = [b for b in blobs if wanted(b.name, include)]
    print(f"\n{container_name}: {len(blobs)} blobs, {len(selected)} selected "
          f"({sum(b.size for b in selected) / 1e9:.2f} GB)", flush=True)

    # Resume: a file already present at the right size is not recopied, so a
    # run stopped for disk space restarts where it left off. Done before the
    # pool so the skip count is exact and no thread is spawned for a no-op.
    todo, skipped = [], 0
    for blob in selected:
        dest = output_root / container_name / blob.name
        if dest.exists() and dest.stat().st_size == blob.size:
            skipped += 1
        else:
            todo.append((blob, dest))

    if dry_run:
        # Report the gap and stop. Same resume logic as a real run, so the
        # numbers below are exactly what a real run would transfer.
        print(f"  would download {len(todo)} files "
              f"({sum(b.size for b, _ in todo) / 1e9:.2f} GB), "
              f"{skipped} already present")
        return 0, skipped, 0

    def fetch(item) -> int:
        blob, dest = item
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(container.download_blob(blob.name).readall())
        if not quiet:
            print(f"  {blob.name}  ({blob.size:,} bytes)")
        return blob.size

    written = written_bytes = 0
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch, item) for item in todo]
            for i, future in enumerate(as_completed(futures), 1):
                written_bytes += future.result()
                written += 1
                if quiet and (i % 100 == 0 or i == len(todo)):
                    print(f"  {i}/{len(todo)}  ({written_bytes / 1e9:.2f} GB)", flush=True)
    print(f"  {written} written, {skipped} already present", flush=True)
    return written, skipped, written_bytes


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
    parser.add_argument(
        "--profile", choices=sorted(PROFILES), default="results",
        help="'results' pulls the ~1 GB set the analysis reads (default); "
             "'all' pulls the full ~42 GB research archive",
    )
    parser.add_argument(
        "--include", nargs="+", default=None,
        help="explicit filenames to pull; overrides --profile",
    )
    parser.add_argument(
        "--workers", type=int, default=16,
        help="parallel downloads (default 16). The work is latency-bound, so "
             "this is the difference between minutes and an hour.",
    )
    parser.add_argument("--quiet", action="store_true", help="progress every 100 files")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="report what would be pulled against what is already on disk, "
             "then stop. Nothing is written.",
    )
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

    include = tuple(args.include) if args.include else PROFILES[args.profile]
    print(f"Profile: {args.profile}"
          + (f"  files: {sorted(include)}" if include else "  files: everything"))

    client = BlobServiceClient(
        account_url=f"https://{args.account_name}.blob.core.windows.net",
        credential=args.account_key,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    written = skipped = nbytes = 0
    for c in containers:
        w, s_, b = download_container(client, c, output, include, args.quiet,
                                      args.workers, args.dry_run)
        written += w; skipped += s_; nbytes += b

    print(f"\nDone. {written} written ({nbytes / 1e9:.2f} GB), "
          f"{skipped} already present, in {output.resolve()}")


if __name__ == "__main__":
    main()
