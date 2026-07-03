# scripts/compare_runs.py
"""
Compares two experiment runs (e.g. Azure vs local) for structural identity
and numerical agreement within tolerance.

Bit-identical comparison is impossible across different hardware: floating
point op ordering differs between an Azure Intel VM and a local machine, so
weights and metrics differ at the ~1e-6 level even with identical seeds and
code. This script therefore checks two things:

  1. Structural identity (MUST be exactly equal):
       tickers, column order, prediction shapes, dates, resolved
       hyperparameters, which artifacts exist.
     Any mismatch here is a real bug: stale image, wrong config, wrong data.

  2. Numerical agreement (within tolerance):
       metric values (MAE, RMSE, etc). Expected to agree to ~1e-3.
     Large divergence signals a genuine difference, not hardware noise.

Usage:
    python scripts/compare_runs.py \
        --run-a ./azure_results \
        --run-b ./local_results \
        --tolerance 1e-3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def find_checkpoints(root: Path) -> dict[str, Path]:
    """Map 'tierN/seedS/checkpointC' -> directory, for every checkpoint found."""
    result: dict[str, Path] = {}
    for d in root.rglob("checkpoint*"):
        if not d.is_dir():
            continue
        # key is the last three path components: tierN/seedS/checkpointC
        key = "/".join(d.parts[-3:])
        result[key] = d
    return result


def compare_checkpoint(
    key: str,
    dir_a: Path,
    dir_b: Path,
    tolerance: float,
) -> list[str]:
    """Return list of differences. Empty means the two agree."""
    diffs: list[str] = []

    # --- metadata: structural fields must be exactly equal ---
    meta_a = json.loads((dir_a / "metadata.json").read_text())
    meta_b = json.loads((dir_b / "metadata.json").read_text())

    for field in [
        "tier",
        "seed",
        "checkpoint_idx",
        "tickers",
        "train_start",
        "train_end",
        "val_start",
        "val_end",
        "num_tickers",
    ]:
        if meta_a.get(field) != meta_b.get(field):
            diffs.append(
                f"metadata.{field}: A={meta_a.get(field)!r} B={meta_b.get(field)!r}"
            )

    # resolved hyperparameters must be identical
    if meta_a.get("hyperparams") != meta_b.get("hyperparams"):
        diffs.append(
            f"hyperparams differ:\n      A={meta_a.get('hyperparams')}\n      B={meta_b.get('hyperparams')}"
        )

    # --- predictions: shapes and dates exact, values within tolerance ---
    pa = np.load(dir_a / "predictions.npz")
    pb = np.load(dir_b / "predictions.npz")

    if pa["predictions"].shape != pb["predictions"].shape:
        diffs.append(
            f"prediction shape: A={pa['predictions'].shape} B={pb['predictions'].shape}"
        )
    if not np.array_equal(pa["dates"], pb["dates"]):
        diffs.append("prediction dates differ")
    if not np.array_equal(pa["tickers"], pb["tickers"]):
        diffs.append("prediction tickers differ")

    # numerical agreement on predictions (only if shapes match)
    if pa["predictions"].shape == pb["predictions"].shape:
        max_diff = float(
            np.max(
                np.abs(
                    pa["predictions"].astype(np.float64)
                    - pb["predictions"].astype(np.float64)
                )
            )
        )
        if max_diff > tolerance:
            diffs.append(
                f"predictions diverge: max abs diff {max_diff:.6f} > tolerance {tolerance}"
            )

    # --- metrics: within tolerance ---
    ma = json.loads((dir_a / "metrics.json").read_text())
    mb = json.loads((dir_b / "metrics.json").read_text())
    for metric in ["mae", "rmse", "r_squared", "mape_pct"]:
        if metric in ma and metric in mb:
            d = abs(float(ma[metric]) - float(mb[metric]))
            if d > tolerance:
                diffs.append(
                    f"metric {metric}: A={ma[metric]:.6f} B={mb[metric]:.6f} "
                    f"(diff {d:.6f} > tolerance {tolerance})"
                )

    # --- same set of artifact files present ---
    files_a = {f.name for f in dir_a.iterdir() if f.is_file()}
    files_b = {f.name for f in dir_b.iterdir() if f.is_file()}
    only_a = files_a - files_b
    only_b = files_b - files_a
    if only_a:
        diffs.append(f"files only in A: {sorted(only_a)}")
    if only_b:
        diffs.append(f"files only in B: {sorted(only_b)}")

    return diffs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-a", required=True, help="first run directory (e.g. Azure)"
    )
    parser.add_argument(
        "--run-b", required=True, help="second run directory (e.g. local)"
    )
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()

    root_a = Path(args.run_a)
    root_b = Path(args.run_b)

    cps_a = find_checkpoints(root_a)
    cps_b = find_checkpoints(root_b)

    keys_a = set(cps_a)
    keys_b = set(cps_b)

    print(f"Run A: {len(keys_a)} checkpoints in {root_a}")
    print(f"Run B: {len(keys_b)} checkpoints in {root_b}")

    only_a = keys_a - keys_b
    only_b = keys_b - keys_a
    if only_a:
        print(f"\nCheckpoints only in A: {sorted(only_a)}")
    if only_b:
        print(f"Checkpoints only in B: {sorted(only_b)}")

    shared = sorted(keys_a & keys_b)
    print(
        f"\nComparing {len(shared)} shared checkpoints (tolerance {args.tolerance})\n"
    )

    total_diffs = 0
    for key in shared:
        diffs = compare_checkpoint(key, cps_a[key], cps_b[key], args.tolerance)
        if diffs:
            total_diffs += len(diffs)
            print(f"  {key}: {len(diffs)} difference(s)")
            for d in diffs:
                print(f"    - {d}")
        else:
            print(f"  {key}: OK")

    print()
    if total_diffs == 0 and not only_a and not only_b:
        print("RUNS AGREE. Structural identity confirmed, metrics within tolerance.")
        sys.exit(0)
    else:
        print(f"RUNS DIFFER. {total_diffs} difference(s) across shared checkpoints.")
        sys.exit(1)




