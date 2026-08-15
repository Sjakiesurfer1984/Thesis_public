"""TrainValData and DataModule: date-aware data loading and splitting.

Single responsibility: given a data source config, a seed, and a job's
(job_type, checkpoint_idx) against the locked WalkForwardConfig schedule,
produce a TrainValData object that every tier trainer can consume. No
model logic, no graph logic, no metrics. Just data.

THIS REPLACES THE PREVIOUS 80/20 SPLIT. The previous DataModule ignored
job_type and checkpoint_idx entirely and applied a blind 80/20 split on
whatever data was loaded, which meant every checkpoint of a walk-forward
run trained and evaluated on identical data -- the walk-forward retraining
schedule was not actually happening. This version implements the thesis's
two distinct splitting regimes (Section 3.6.1):

  Grid C / Grid B (job_type in {"hyperparam_sweep", "threshold_sweep"}):
      Train on [train_start, train_end]. Evaluate on [val_start, val_end].
      Same split for every job regardless of checkpoint_idx (always 0).

  Grid A (job_type == "walkforward"):
      Expanding window. Checkpoint i trains on everything from train_start
      up to the start of test chunk i, and is evaluated on that one
      walkforward_period_days-sized chunk of the test period only.

TrainValData also carries `initial_train_days`: the LOCKED, checkpoint-
independent [train_start, train_end] window with the 5-trading-day look-
ahead buffer applied (thesis Section 3.7.2). This is used only by Tier 1
to build its frozen correlation graph, which must be computed once from
the original training period and never recomputed at any checkpoint --
unlike `train_days`, which legitimately expands at every checkpoint for
weight retraining.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from src.common.config.data_source import DataSourceConfig
from src.common.config.experiment import WalkForwardConfig
from src.common.data import load_universe
from src.common.data.features import compute_features_and_target, FEATURE_NAMES
from src.common.training.information_set import last_admissible_train_pos

# Thesis Section 3.7.2: any correlation window must end at least one full
# target-window length (5 trading days) before the start of the target
# window it could otherwise leak into.
LOOKAHEAD_BUFFER_DAYS = 5


@dataclass
class TrainValData:
    """Immutable bundle of everything a trainer needs to access data."""

    tickers: list[str]
    train_days: pd.Index  # weight-training window (expands per checkpoint for Grid A)
    val_days: (
        pd.Index
    )  # evaluation window (val period for Grid C/B; one test chunk for Grid A)
    per_ticker: dict[str, pd.DataFrame]  # columns: FEATURE_NAMES + "target"
    total_days: int  # len(train_days) + len(val_days)
    initial_train_days: (
        pd.Index
    )  # locked train_start..train_end window minus buffer; Tier 1 graph only
    device: str = "cpu"  # set by the orchestrator; batches live on this device
    #                      so every tier trains on the GPU without any per-trainer
    #                      .to() calls. Defaults to cpu so local runs, tests, and
    #                      anything constructing this directly keep working.

    # Pre-materialised feature/target cache. Built lazily on first access and
    # kept on `device`. This is the performance fix: the previous day_tensor()
    # rebuilt a tensor from ~537 pandas .loc lookups on EVERY call, i.e. once
    # per day per epoch (tens of thousands of times per job), which starved the
    # GPU (2% utilisation, pandas-bound). Now the whole panel is stacked into a
    # single (num_days, num_tickers, num_features) tensor ONCE, and day_tensor()
    # is a pure index into it. The values are byte-for-byte identical -- same
    # tickers in the same sorted order, same FEATURE_NAMES order, same rows --
    # so nothing about the walk-forward schedule, memory ordering, seeds, or
    # results changes. Only the fetch path changes: pandas re-extraction -> index.
    _feature_cube: torch.Tensor | None = None   # (num_days, num_tickers, num_features)
    _target_cube: torch.Tensor | None = None     # (num_days, num_tickers)
    _day_to_pos: dict | None = None              # maps a day key -> row index

    def _ensure_cube(self) -> None:
        """Build the panel tensors once, on self.device. Idempotent."""
        if self._feature_cube is not None:
            return
        # Union of every day that appears in train or val, in sorted order.
        all_days = self.train_days.union(self.val_days).sort_values()
        self._day_to_pos = {day: i for i, day in enumerate(all_days)}

        # Stack features into (num_days, num_tickers, num_features) and targets
        # into (num_days, num_tickers). Ticker order is the sorted `tickers`
        # list, identical to the old per-ticker stacking order, so the model
        # sees exactly the same columns in the same positions as before.
        feats = np.empty(
            (len(all_days), len(self.tickers), len(FEATURE_NAMES)), dtype=np.float32
        )
        targs = np.empty((len(all_days), len(self.tickers)), dtype=np.float32)
        for ti, t in enumerate(self.tickers):
            df = self.per_ticker[t]
            feat_block = df.loc[all_days, FEATURE_NAMES].to_numpy(dtype=np.float32)
            targ_block = df.loc[all_days, "target"].to_numpy(dtype=np.float32)
            feats[:, ti, :] = feat_block
            targs[:, ti] = targ_block

        self._feature_cube = torch.from_numpy(feats).to(self.device)
        self._target_cube = torch.from_numpy(targs).to(self.device)

    def day_tensor(self, day) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (features, targets) for one trading day.

        Returns
        -------
        x : (num_tickers, num_features)
        y : (num_tickers,)

        This is now a pure index into the pre-materialised, on-device panel
        tensors (built once by _ensure_cube). Numerically identical to the
        previous per-day pandas construction; just far faster, so the GPU is
        no longer starved waiting on pandas.
        """
        self._ensure_cube()
        pos = self._day_to_pos[day]
        return self._feature_cube[pos], self._target_cube[pos]


class DataModule:
    """Loads the universe and builds the date-bounded train/val split."""

    def __init__(self, data_source: DataSourceConfig, seed: int) -> None:
        self._data_source = data_source
        self._seed = seed

    def load(
        self,
        job_type: str,
        checkpoint_idx: int,
        schedule: WalkForwardConfig,
    ) -> TrainValData:
        universe = load_universe(self._data_source, self._seed)
        per_ticker = {t: compute_features_and_target(df) for t, df in universe.items()}
        tickers = sorted(per_ticker.keys())

        common_index = per_ticker[tickers[0]].index
        for t in tickers[1:]:
            common_index = common_index.intersection(per_ticker[t].index)
        common_index = common_index.sort_values()

        train_start = pd.Timestamp(schedule.train_start)
        train_end = pd.Timestamp(schedule.train_end)
        val_start = pd.Timestamp(schedule.val_start)
        val_end = pd.Timestamp(schedule.val_end)
        test_start = pd.Timestamp(schedule.test_start)
        test_end = pd.Timestamp(schedule.test_end)

        # The locked, checkpoint-independent window for Tier 1's frozen graph.
        # Buffered so the correlation window ends >= 5 trading days before
        # train_end, which is itself before val_start -- so the buffer is
        # conservative with respect to the actual first target window.
        initial_window = common_index[
            (common_index >= train_start) & (common_index <= train_end)
        ]
        if len(initial_window) > LOOKAHEAD_BUFFER_DAYS:
            initial_train_days = initial_window[:-LOOKAHEAD_BUFFER_DAYS]
        else:
            initial_train_days = (
                initial_window  # too little data to buffer; use what exists
            )

        if job_type in ("hyperparam_sweep", "threshold_sweep"):
            # Grid C / Grid B: tune on the locked train -> val split.
            # P0.1 at the tuning boundary as well. The last training origin
            # before val_start carries a target reaching into the validation
            # period, so the sweeps leak in exactly the same way the
            # walk-forward blocks did. The review asks for the rule "at every
            # checkpoint and to tuning boundaries".
            val_days = common_index[
                (common_index >= val_start) & (common_index <= val_end)
            ]
            _train_window = common_index[
                (common_index >= train_start) & (common_index <= train_end)
            ]
            if len(val_days) > 0:
                cutoff_pos = int(common_index.get_loc(val_days[0]))
                last_pos = last_admissible_train_pos(cutoff_pos)
                train_days = common_index[: max(0, last_pos + 1)]
                train_days = train_days[train_days >= train_start]
            else:
                train_days = _train_window
            if len(train_days) == 0 or len(val_days) == 0:
                raise ValueError(
                    f"tuning split produced an empty window: "
                    f"train_days={len(train_days)}, val_days={len(val_days)}. "
                    f"the loaded data must cover {schedule.train_start} .. {schedule.val_end}; "
                    f"check the data source date range."
                )

        elif job_type == "walkforward":
            # Grid A: expanding window. Checkpoint i trains on everything
            # from train_start up to the start of test chunk i, and is
            # evaluated on that chunk only.
            test_days = common_index[
                (common_index >= test_start) & (common_index <= test_end)
            ]
            if len(test_days) == 0:
                raise ValueError(
                    f"no trading days found in the locked test window "
                    f"{schedule.test_start} .. {schedule.test_end}. "
                    f"check the data source date range."
                )
            chunk_start_pos = checkpoint_idx * schedule.walkforward_period_days
            chunk_end_pos = min(
                chunk_start_pos + schedule.walkforward_period_days, len(test_days)
            )
            if chunk_start_pos >= len(test_days):
                raise ValueError(
                    f"checkpoint_idx={checkpoint_idx} starts beyond the test period "
                    f"({len(test_days)} test trading days at period="
                    f"{schedule.walkforward_period_days}). this means the seeded "
                    f"checkpoint count does not match what the loaded data actually "
                    f"covers -- check that the data source spans the full locked "
                    f"test window {schedule.test_start} .. {schedule.test_end}."
                )
            val_days = test_days[chunk_start_pos:chunk_end_pos]
            chunk_start_date = val_days[0]
            # P0.1. Admissible forecast origins only. Taking every day before
            # the chunk admits the final H origins, whose targets are built
            # partly from returns realised inside the chunk: leakage through
            # the label. See src/common/training/information_set.py.
            cutoff_pos = int(common_index.get_loc(chunk_start_date))
            last_pos = last_admissible_train_pos(cutoff_pos)
            train_days = common_index[: max(0, last_pos + 1)]
            if len(train_days) == 0:
                raise ValueError(
                    "expanding training window is empty before the first test "
                    "chunk. check that the data source covers the full locked "
                    f"training window starting at {schedule.train_start}."
                )

        else:
            raise ValueError(f"unknown job_type: {job_type!r}")

        return TrainValData(
            tickers=tickers,
            train_days=train_days,
            val_days=val_days,
            per_ticker=per_ticker,
            total_days=len(train_days) + len(val_days),
            initial_train_days=initial_train_days,
        )










