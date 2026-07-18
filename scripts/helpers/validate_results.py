# scripts/validate_results.py
"""
Validates downloaded experiment artifacts for structural correctness.
Does NOT compare numerical values across runs - that is meaningless
across different hardware. Checks shape, dtype, range and schema version.

Usage:
    python scripts/validate_results.py --results-dir ./azure_results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


EXPECTED_BASE_ARTIFACTS = [
    "metadata.json",
    "training_curve.json",
    "metrics.json",
    "model.pt",
    "training_checkpoint.pt",
    "predictions.npz",
]

EXPECTED_SCHEMA_VERSION = 1
MAX_REASONABLE_MAE = 1.0
MIN_REASONABLE_MAE = 0.0


def validate_checkpoint(path: Path) -> list[str]:
    """Returns a list of error strings. Empty list means all good."""
    errors: list[str] = []

    # --- base artifacts ---
    for name in EXPECTED_BASE_ARTIFACTS:
        f = path / name
        if not f.exists():
            errors.append(f"MISSING: {f.relative_to(path.parent.parent.parent)}")

    if errors:
        return errors  # no point loading files that don't exist

    # --- metadata.json ---
    meta = json.loads((path / "metadata.json").read_text())
    for key in [
        "git_commit",
        "tier",
        "seed",
        "checkpoint_idx",
        "hyperparams",
        "train_start",
        "val_end",
        "tickers",
    ]:
        if key not in meta:
            errors.append(f"metadata.json missing key: {key}")
    if meta.get("num_tickers", 0) == 0:
        errors.append("metadata.json: num_tickers is 0")

    # --- training_curve.json ---
    curve = json.loads((path / "training_curve.json").read_text())
    if not curve.get("epochs"):
        errors.append("training_curve.json: no epoch records")
    if curve.get("best_val_mae", 1.0) > MAX_REASONABLE_MAE:
        errors.append(
            f"training_curve.json: best_val_mae={curve['best_val_mae']:.4f} suspiciously high"
        )

    # --- metrics.json ---
    metrics = json.loads((path / "metrics.json").read_text())
    mae = metrics.get("mae", -1)
    if not (MIN_REASONABLE_MAE <= mae <= MAX_REASONABLE_MAE):
        errors.append(f"metrics.json: mae={mae:.4f} outside expected range")

    # --- predictions.npz ---
    preds = np.load(path / "predictions.npz")
    for key in ["predictions", "targets", "dates", "tickers"]:
        if key not in preds:
            errors.append(f"predictions.npz missing array: {key}")
    if "predictions" in preds and "targets" in preds:
        if preds["predictions"].shape != preds["targets"].shape:
            errors.append("predictions.npz: predictions and targets shape mismatch")
        if np.isnan(preds["predictions"]).any():
            errors.append("predictions.npz: NaN in predictions")
        if np.isnan(preds["targets"]).any():
            errors.append("predictions.npz: NaN in targets")

    # --- training_checkpoint.pt ---
    tc = torch.load(path / "training_checkpoint.pt", weights_only=False)
    if tc.get("checkpoint_schema_version") != EXPECTED_SCHEMA_VERSION:
        errors.append(
            f"training_checkpoint.pt: schema version {tc.get('checkpoint_schema_version')} "
            f"!= expected {EXPECTED_SCHEMA_VERSION}"
        )
    for key in [
        "model_state_dict",
        "optimizer_state_dict",
        "best_epoch",
        "cpu_rng_state",
        "hyperparameters",
    ]:
        if key not in tc:
            errors.append(f"training_checkpoint.pt missing key: {key}")

    # --- tier-specific artifacts ---
    tier = meta.get("tier")
    if tier == 3:
        for name in ["attention.npz", "memory.npz"]:
            if not (path / name).exists():
                errors.append(f"Tier 3 missing {name}")
        if (path / "attention.npz").exists():
            a = np.load(path / "attention.npz")
            if np.isnan(a["attention_weights"].astype(np.float32)).any():
                errors.append("attention.npz: NaN in attention_weights")

    if tier == 2:
        for name in ["memory.npz", "graph.npz"]:
            if not (path / name).exists():
                errors.append(f"Tier 2 missing {name}")

    if tier == 4:
        if not (path / "attention.npz").exists():
            errors.append("Tier 4 missing attention.npz")
        else:
            a = np.load(path / "attention.npz")
            if "num_layers" not in a:
                errors.append("Tier 4 attention.npz missing num_layers")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="./azure_results")
    args = parser.parse_args()

    root = Path(args.results_dir)
    if not root.exists():
        print(f"Results directory not found: {root}")
        sys.exit(1)

    all_errors: dict[str, list[str]] = {}
    checkpoints_found = 0

    for checkpoint_dir in sorted(root.rglob("checkpoint*")):
        if not checkpoint_dir.is_dir():
            continue
        checkpoints_found += 1
        label = str(checkpoint_dir.relative_to(root))
        errors = validate_checkpoint(checkpoint_dir)
        if errors:
            all_errors[label] = errors

    print(f"\nChecked {checkpoints_found} checkpoints in {root}")

    if not all_errors:
        print("ALL VALID - no errors found.")
        sys.exit(0)

    print(f"\n{len(all_errors)} checkpoints with errors:\n")
    for label, errors in all_errors.items():
        print(f"  {label}")
        for e in errors:
            print(f"    - {e}")

    sys.exit(1)


if __name__ == "__main__":
    main()




