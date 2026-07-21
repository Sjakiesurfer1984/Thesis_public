"""Tier1GCNTrainer: static GCN baseline trainer.

Single responsibility: implement the TierTrainer protocol for the
two-layer GCN with a frozen Pearson correlation graph. No orchestration,
no metrics, no persistence. Just the tier-specific ML logic.

THE GRAPH IS FROZEN. Per thesis Section 3.4.1: "Only the GCN weights are
retrained at each checkpoint; the graph itself is never recomputed." This
trainer instance is constructed once by ExperimentRunner and reused for
every job (every checkpoint, every seed) this worker processes for Tier 1
(see experiment_runner.py step 4). build() is called once per job, but
the edge_index is computed only on the FIRST call and cached thereafter --
every subsequent checkpoint reuses the same frozen graph while still
getting a freshly initialised model and optimizer, since the WEIGHTS do
retrain at each checkpoint even though the graph does not.

The graph is built from data.initial_train_days, NOT data.train_days.
initial_train_days is the locked [train_start, train_end] window with the
5-trading-day look-ahead buffer applied (thesis Section 3.7.2), and is
identical across every checkpoint by construction (see DataModule). This
is deliberately distinct from data.train_days, which legitimately expands
at every checkpoint for weight retraining.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, Optimizer

from src.common.config.context import TrainContext
from src.common.data.features import FEATURE_NAMES
from src.common.graph_strategies.static_correlation import StaticCorrelationStrategy
from src.common.training.manifest import JobRecord
from src.common.training.storage_repository import StorageRepository
from src.common.training.train_data import TrainValData
from src.models.tier1.model import Tier1GCN

logger = logging.getLogger(__name__)


class Tier1GCNTrainer:
    """TierTrainer for the static GCN baseline (Tier 1)."""

    def __init__(self) -> None:
        self._edge_index: torch.Tensor | None = None

    def build(self, hp: dict, data: TrainValData) -> tuple[nn.Module, Optimizer]:
        if self._edge_index is None:
            train_returns = {
                t: data.per_ticker[t].loc[data.initial_train_days, "log_return"]
                for t in data.tickers
            }
            strategy = StaticCorrelationStrategy(
                threshold=float(hp["correlation_threshold"])
            )
            self._edge_index = strategy.build(train_returns)
            logger.info(
                "[tier1] static graph built ONCE from locked initial training "
                "window (%d days, 5-day buffer applied), %d edges (including "
                "self-loops). frozen for all subsequent checkpoints.",
                len(data.initial_train_days),
                self._edge_index.shape[1],
            )
        else:
            logger.debug(
                "[tier1] reusing frozen graph (%d edges) for this checkpoint",
                self._edge_index.shape[1],
            )

        model = Tier1GCN(
            in_dim=len(FEATURE_NAMES),
            hidden_dim=64,
            dropout=float(hp["dropout"]),
        )
        optimizer = Adam(model.parameters(), lr=float(hp["learning_rate"]))
        # The frozen graph is built from pandas/numpy and therefore lands on
        # CPU. Move it to the training device so it matches the model and the
        # per-day batches (which day_tensor now creates on data.device). Kept
        # as a plain attribute move rather than rebuilding, so the graph stays
        # frozen and identical across checkpoints.
        self._edge_index = self._edge_index.to(data.device)
        return model, optimizer

    def train_epoch(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        data: TrainValData,
        epoch: int,
    ) -> float:
        model.train()
        epoch_loss = 0.0

        # --- TIMING INSTRUMENTATION (measurement only; training logic below is
        # --- unchanged). Accumulates wall-clock seconds spent in each phase of
        # --- the per-day loop so we can see where the epoch time actually goes.
        # --- cuda.synchronize() before each timestamp forces the async GPU work
        # --- to finish so the numbers reflect real compute, not just kernel
        # --- launch latency. The syncs add overhead, so absolute epoch time
        # --- rises while instrumented -- we care about the RELATIVE split.
        import time as _time
        _cuda = torch.cuda.is_available()
        def _sync():
            if _cuda:
                torch.cuda.synchronize()
        _t = {"fetch": 0.0, "forward": 0.0, "loss": 0.0, "backward": 0.0,
              "step": 0.0, "item": 0.0}
        _n = 0

        for day in data.train_days:
            _sync(); _a = _time.perf_counter()
            x, y = data.day_tensor(day)
            _sync(); _b = _time.perf_counter()
            optimizer.zero_grad()
            pred = model(x, self._edge_index)
            _sync(); _c = _time.perf_counter()
            loss = F.l1_loss(pred, y)
            _sync(); _d = _time.perf_counter()
            loss.backward()
            _sync(); _e = _time.perf_counter()
            optimizer.step()
            _sync(); _f = _time.perf_counter()
            epoch_loss += loss.item()
            _g = _time.perf_counter()

            _t["fetch"]    += _b - _a
            _t["forward"]  += _c - _b
            _t["loss"]     += _d - _c
            _t["backward"] += _e - _d
            _t["step"]     += _f - _e
            _t["item"]     += _g - _f
            _n += 1

        _total = sum(_t.values())
        logger.info(
            "[tier1][TIMING] epoch=%d days=%d total=%.1fs | "
            "fetch=%.1fs forward=%.1fs loss=%.1fs backward=%.1fs step=%.1fs item=%.1fs "
            "| per_day_ms: fetch=%.1f forward=%.1f loss=%.1f backward=%.1f step=%.1f item=%.1f",
            epoch, _n, _total,
            _t["fetch"], _t["forward"], _t["loss"], _t["backward"], _t["step"], _t["item"],
            1000 * _t["fetch"] / _n, 1000 * _t["forward"] / _n, 1000 * _t["loss"] / _n,
            1000 * _t["backward"] / _n, 1000 * _t["step"] / _n, 1000 * _t["item"] / _n,
        )

        return epoch_loss / len(data.train_days)

    def validate(self, model: nn.Module, data: TrainValData) -> float:
        model.eval()
        val_errors = []
        with torch.no_grad():
            for day in data.val_days:
                x, y = data.day_tensor(day)
                pred = model(x, self._edge_index)
                val_errors.append((pred - y).abs())
        return torch.cat(val_errors).mean().item()

    def predict(
        self,
        model: nn.Module,
        data: TrainValData,
    ) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for day in data.val_days:
                x, y = data.day_tensor(day)
                pred = model(x, self._edge_index)
                all_preds.append(pred.cpu().numpy())
                all_targets.append(y.cpu().numpy())
        return np.concatenate(all_preds), np.concatenate(all_targets)

    def post_hook(
        self,
        model: nn.Module,
        data: TrainValData,
        job: JobRecord,
        storage: StorageRepository,
        context: TrainContext,
    ) -> None:
        pass  # Tier 1 has no instrumented capture










