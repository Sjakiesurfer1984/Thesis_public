"""Tier2TGNTrainer: rolling correlation graph TGN trainer.

Single responsibility: implement TierTrainer for the TGN with a heuristic
rolling correlation graph. Manages graph strategy state and GRU memory
lifecycle (reset, detach, replay). No orchestration, no metrics, no persistence.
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
from src.common.graph_strategies.rolling_correlation import RollingCorrelationStrategy
from src.common.training.manifest import JobRecord
from src.common.training.storage_repository import StorageRepository
from src.common.training.train_data import LOOKAHEAD_BUFFER_DAYS, TrainValData
from src.models.tier2.model import Tier2TGN

logger = logging.getLogger(__name__)


class Tier2TGNTrainer:
    """TierTrainer for the rolling heuristic graph TGN (Tier 2)."""

    def __init__(self) -> None:
        self._hp: dict | None = None
        self._graph_strategy: RollingCorrelationStrategy | None = None

    def build(self, hp: dict, data: TrainValData) -> tuple[nn.Module, Optimizer]:
        self._hp = hp
        self._graph_strategy = RollingCorrelationStrategy(
            threshold=float(hp["correlation_threshold"]),
            window_days=hp["rolling_window_days"],
            recompute_every=hp["graph_recompute_every_days"],
        )
        model = Tier2TGN(
            num_stocks=len(data.tickers),
            in_dim=len(FEATURE_NAMES),
            memory_dim=64, num_heads=4, time_dim=16,
            dropout=float(hp["dropout"]),
        )
        optimizer = Adam(model.parameters(), lr=float(hp["learning_rate"]))
        return model, optimizer

    def _returns_up_to(self, data: TrainValData, day_idx: int) -> dict:
        """Returns up to and including trading day (day_idx - 5).

        Thesis Section 3.7.2: "the correlation window for any prediction
        made at time t ends at trading day t - 5" to prevent contemporaneous
        leakage with the 5-day-forward target window. Applying the buffer
        here means RollingCorrelationStrategy's own trailing window slice
        (the most recent window_days of whatever it is given) naturally
        ends 5 trading days before day_idx, with no other change needed.
        """
        buffered_idx = max(0, day_idx - LOOKAHEAD_BUFFER_DAYS)
        days = data.train_days[:buffered_idx + 1]
        return {t: data.per_ticker[t].loc[days, "log_return"] for t in data.tickers}

    def _recompute_edges(self, returns_provider, data: TrainValData):
        """Recompute the rolling-correlation edge_index and move it to the
        training device so it matches the model and batch tensors. The
        strategy builds edges from pandas/numpy (CPU); this is the single
        place that device move happens, so all call sites stay identical.
        """
        return self._graph_strategy.maybe_recompute(returns_provider).to(data.device)

    def _replay_training(self, model: nn.Module, data: TrainValData) -> None:
        """Reset memory and replay all training days to rebuild memory state."""
        model.reset_memory()
        self._graph_strategy.reset()
        with torch.no_grad():
            for i, day in enumerate(data.train_days):
                edge_index = self._recompute_edges(lambda: self._returns_up_to(data, i), data)
                x, _ = data.day_tensor(day)
                model(x, edge_index, time_step=float(i) / data.total_days)

    def train_epoch(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        data: TrainValData,
        epoch: int,
    ) -> float:
        model.train()
        model.reset_memory()
        self._graph_strategy.reset()
        epoch_loss = 0.0
        for i, day in enumerate(data.train_days):
            edge_index = self._recompute_edges(lambda: self._returns_up_to(data, i), data)
            x, y = data.day_tensor(day)
            optimizer.zero_grad()
            pred = model(x, edge_index, time_step=float(i) / data.total_days)
            loss = F.l1_loss(pred, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            model.detach_memory()
        return epoch_loss / len(data.train_days)

    def validate(self, model: nn.Module, data: TrainValData) -> float:
        model.eval()
        self._replay_training(model, data)
        last_returns = self._returns_up_to(data, len(data.train_days) - 1)
        val_errors = []
        with torch.no_grad():
            for j, day in enumerate(data.val_days):
                edge_index = self._recompute_edges(lambda: last_returns, data)
                x, y = data.day_tensor(day)
                t = float(len(data.train_days) + j) / data.total_days
                pred = model(x, edge_index, time_step=t)
                val_errors.append((pred - y).abs())
        return torch.cat(val_errors).mean().item()

    def predict(
        self,
        model: nn.Module,
        data: TrainValData,
    ) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        self._replay_training(model, data)
        last_returns = self._returns_up_to(data, len(data.train_days) - 1)
        all_preds, all_targets = [], []
        with torch.no_grad():
            for j, day in enumerate(data.val_days):
                edge_index = self._recompute_edges(lambda: last_returns, data)
                x, y = data.day_tensor(day)
                t = float(len(data.train_days) + j) / data.total_days
                pred = model(x, edge_index, time_step=t)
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
        try:
            import psycopg2
            from src.common.attention_graph.writer import InstrumentedWriter, DayCapture

            conn = psycopg2.connect(context.db_dsn)
            conn.autocommit = False
            from src.common.training.artifact_persister import checkpoint_prefix as _cp
            writer = InstrumentedWriter(
                storage=storage, db_conn=conn, tickers=data.tickers,
                tier=job.tier, seed=job.seed, checkpoint_idx=job.checkpoint_idx, job_type=job.job_type,
                prefix=_cp(job.tier, job.seed, job.checkpoint_idx, job.job_type, job.hyperparams),
                top_k=10, batch_size=50,
            )

            model.eval()
            self._replay_training(model, data)
            last_returns = self._returns_up_to(data, len(data.train_days) - 1)
            N = len(data.tickers)

            logger.info("[tier2] starting instrumented capture for %d val days", len(data.val_days))
            with torch.no_grad():
                for j, day in enumerate(data.val_days):
                    edge_index = self._recompute_edges(lambda: last_returns, data)
                    x, y = data.day_tensor(day)
                    t = float(len(data.train_days) + j) / data.total_days
                    out = model.forward_instrumented(x, edge_index, time_step=t)
                    _aw = np.ascontiguousarray(
                        out["attention_weights"].cpu().numpy(), dtype=np.float16
                    ).copy()
                    writer.record(DayCapture(
                        trading_day=day.date(), day_index=j,
                        vix_close=None, regime=None,
                        attention_weights=_aw,
                        attention_logits=np.zeros((4, N, N), dtype=np.float16),
                        attention_output=out["attention_output"].cpu().numpy().astype(np.float16),
                        memory_before=out["memory_before"].cpu().numpy().astype(np.float16),
                        memory_after=out["memory_after"].cpu().numpy().astype(np.float16),
                        update_gate=out["update_gate"].cpu().numpy().astype(np.float16),
                        reset_gate=out["reset_gate"].cpu().numpy().astype(np.float16),
                        input_features=out["input_features"].cpu().numpy().astype(np.float32),
                        predictions=out["predictions"].cpu().numpy().astype(np.float32),
                        targets=y.cpu().numpy().astype(np.float32),
                    ))

            writer.flush()
            conn.close()
            logger.info("[tier2] instrumented capture complete")
        except Exception as exc:
            import traceback
            logger.warning("[tier2] instrumented capture failed (non-fatal): %s", exc)
            logger.warning("[tier2] full traceback:\n%s", traceback.format_exc())












