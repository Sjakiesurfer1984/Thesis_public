"""Prove the pre-materialised day_tensor cube is numerically identical to the
old per-day pandas construction.

The performance fix in TrainValData replaced a per-day pandas .loc extraction
with a single pre-stacked (num_days, num_tickers, num_features) tensor that
day_tensor() indexes into. This script reconstructs the OLD path by hand and
asserts, day by day, that the new path returns byte-for-byte identical values.

Run inside the container (it needs the data + deps):

    docker exec thesis-worker python scripts/helpers/verify_daytensor_equivalence.py

Exit code 0 and "EQUIVALENT" means the optimisation changed nothing numerically.
Any mismatch prints the offending day and aborts non-zero.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from src.common.config.data_source import load_data_source_config
from src.common.config.experiment import load_walkforward_config
from src.common.data.features import FEATURE_NAMES
from src.common.training.train_data import DataModule


def old_day_tensor(data, day):
    """The pre-optimisation construction, reproduced verbatim for comparison."""
    x = torch.tensor(
        np.stack(
            [data.per_ticker[t].loc[day, FEATURE_NAMES].to_numpy() for t in data.tickers]
        ),
        dtype=torch.float32,
    )
    y = torch.tensor(
        np.stack([data.per_ticker[t].loc[day, "target"] for t in data.tickers]),
        dtype=torch.float32,
    )
    return x, y


def main() -> int:
    # Use whatever data source + schedule the production config points at.
    # Adjust these two paths if your config layout differs.
    ds = load_data_source_config("configs/data_sources/sp500_full.yaml")
    schedule = load_walkforward_config("configs/experiments/walkforward_production.yaml")

    data = DataModule(ds, seed=0).load(
        job_type="hyperparam_sweep", checkpoint_idx=0, schedule=schedule
    )
    data.device = "cpu"  # compare on CPU so torch.equal is exact

    days = list(data.train_days) + list(data.val_days)
    print(f"checking {len(days)} days x {len(data.tickers)} tickers ...")

    for i, day in enumerate(days):
        x_new, y_new = data.day_tensor(day)
        x_old, y_old = old_day_tensor(data, day)
        if not torch.equal(x_new, x_old) or not torch.equal(y_new, y_old):
            print(f"MISMATCH on day {day} (index {i})")
            print("max feature abs diff:", (x_new - x_old).abs().max().item())
            print("max target  abs diff:", (y_new - y_old).abs().max().item())
            return 1
        if i % 100 == 0:
            print(f"  ok through day {i}")

    print("EQUIVALENT: new day_tensor matches the old pandas path exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
