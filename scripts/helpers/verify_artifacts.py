#!/usr/bin/env python
"""Verify that downloaded blob artifacts are complete and meaningful.

Companion to verify_db.py (which checks the Postgres side). This walks a
local folder produced by download_azure_results.py and asserts the blob-side
save contract:

  1. Every job directory has the six base artifacts
     (metadata.json, training_curve.json, metrics.json, model.pt,
      training_checkpoint.pt, predictions.npz).
  2. Tier 2 and tier 3 walk-forward jobs additionally have attention.npz
     and memory.npz (the instrumented capture).
  3. attention.npz contains NON-ZERO attention weights. Files can exist and
     parse yet hold a zeros placeholder, which is exactly the tier 2 bug the
     review found: 0 of 122,452 non-zero values. This check fails on that.
  4. predictions.npz parses and predictions/targets are the same length.

Usage:
    python scripts/verify_artifacts.py --results-dir ./azure_results

Exit code 0 if every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

BASE_ARTIFACTS = [
    "metadata.json",
    "training_curve.json",
    "metrics.json",
    "model.pt",
    "training_checkpoint.pt",
    "predictions.npz",
]
INSTRUMENTED_TIERS = (2, 3)
INSTRUMENTED_EXTRAS = ["attention.npz", "memory.npz"]


@dataclass
class JobDirResult:
    path: str
    tier: int
    passed: bool
    problems: list[str] = field(default_factory=list)


def find_job_dirs(root: Path) -> list[Path]:
    """A job dir is any directory that contains metadata.json. This is
    layout-agnostic: it works for tier{N}/seed{S}/checkpoint{C}/{job}/ and
    survives future layout changes, because the marker is the artifact, not
    the path shape.
    """
    return sorted(p.parent for p in root.rglob("metadata.json"))


def check_job_dir(d: Path) -> JobDirResult:
    problems: list[str] = []

    # tier from metadata (authoritative), falling back to the path
    tier = 0
    try:
        meta = json.loads((d / "metadata.json").read_text())
        tier = int(meta.get("tier", 0))
        job_type = str(meta.get("job_type", "unknown"))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"metadata.json unreadable: {exc}")
        job_type = "unknown"

    # 1. base artifacts present and non-empty
    for name in BASE_ARTIFACTS:
        f = d / name
        if not f.exists():
            problems.append(f"missing {name}")
        elif f.stat().st_size == 0:
            problems.append(f"{name} is empty (0 bytes)")

    # 2. instrumented extras for tier 2/3 walkforward jobs
    if tier in INSTRUMENTED_TIERS and job_type == "walkforward":
        for name in INSTRUMENTED_EXTRAS:
            if not (d / name).exists():
                problems.append(f"missing {name} (instrumented tier)")

    # 3. attention.npz must hold real non-zero weights
    att = d / "attention.npz"
    if att.exists():
        try:
            with np.load(att, allow_pickle=False) as z:
                key = "attn_weights" if "attn_weights" in z.files else (
                    z.files[0] if z.files else None)
                if key is None:
                    problems.append("attention.npz has no arrays")
                else:
                    w = z[key]
                    nz = int(np.count_nonzero(w))
                    if nz == 0:
                        problems.append(
                            f"attention.npz '{key}' is ALL ZEROS "
                            f"(0/{w.size} non-zero): weights were never captured"
                        )
        except Exception as exc:  # noqa: BLE001
            problems.append(f"attention.npz unreadable: {exc}")

    # 4. predictions parse and align
    pred = d / "predictions.npz"
    if pred.exists():
        try:
            with np.load(pred, allow_pickle=False) as z:
                if "predictions" in z.files and "targets" in z.files:
                    if z["predictions"].shape != z["targets"].shape:
                        problems.append(
                            f"predictions/targets shape mismatch: "
                            f"{z['predictions'].shape} vs {z['targets'].shape}"
                        )
                    elif z["predictions"].size == 0:
                        problems.append("predictions.npz is empty")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"predictions.npz unreadable: {exc}")

    return JobDirResult(path=str(d), tier=tier, passed=not problems, problems=problems)


def _c(code: str, s: str) -> str:
    return s if not sys.stdout.isatty() else f"\033[{code}m{s}\033[0m"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="./azure_results",
                        help="folder produced by download_azure_results.py")
    args = parser.parse_args()

    root = Path(args.results_dir)
    if not root.exists():
        print(_c("31", f"results dir not found: {root}"))
        raise SystemExit(2)

    job_dirs = find_job_dirs(root)
    if not job_dirs:
        print(_c("31", f"no job directories (metadata.json) found under {root}"))
        raise SystemExit(1)

    print()
    print(_c("1", "Blob artifact verification"))
    print("=" * 60)
    results = [check_job_dir(d) for d in job_dirs]
    passed = 0
    for r in results:
        tag = _c("32", "PASS") if r.passed else _c("31", "FAIL")
        rel = str(Path(r.path).relative_to(root))
        print(f"[{tag}] {rel}")
        for p in r.problems:
            print(f"          - {p}")
        passed += 1 if r.passed else 0
    print("=" * 60)
    total = len(results)
    print(_c("32" if passed == total else "31", f"{passed}/{total} job directories passed"))
    raise SystemExit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
