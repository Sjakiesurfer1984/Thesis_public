"""Tier3LatentTGNTrainer: latent attention graph TGN trainer.

Single responsibility: implement TierTrainer for the thesis contribution.
No explicit graph input - the attention mechanism infers the latent graph
from the current six-dimensional engineered feature representation at every
timestep, not from raw OHLCV. Manages GRU memory lifecycle.
Full instrumented capture in post_hook.
"""
from __future__ import annotations

import logging
from datetime import date

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, Optimizer

from src.common.config.context import TrainContext
from src.common.data.features import FEATURE_NAMES
from src.common.training.manifest import JobRecord
from src.common.training.storage_repository import StorageRepository
from src.common.training.train_data import TrainValData
from src.models.tier3.model import Tier3LatentTGN

logger = logging.getLogger(__name__)


class Tier3LatentTGNTrainer:
    """TierTrainer for the latent graph inference TGN (Tier 3, thesis contribution)."""

    def build(self, hp: dict, data: TrainValData) -> tuple[nn.Module, Optimizer]:
        model = Tier3LatentTGN(
            num_stocks=len(data.tickers),
            in_dim=len(FEATURE_NAMES),
            d_model=64, num_heads=4, time_dim=16,
            dropout=float(hp["dropout"]),
        )
        optimizer = Adam(model.parameters(), lr=float(hp["learning_rate"]))
        return model, optimizer

    def _replay_training(self, model: nn.Module, data: TrainValData) -> None:
        """Reset memory and replay training days to rebuild memory state."""
        model.reset_memory()
        with torch.no_grad():
            for i, day in enumerate(data.train_days):
                x, _ = data.day_tensor(day)
                model(x, time_step=float(i) / data.total_days)

    def train_epoch(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        data: TrainValData,
        epoch: int,
    ) -> float:
        model.train()
        model.reset_memory()
        epoch_loss = 0.0

        # --- TIMING INSTRUMENTATION (measurement only; training logic below is
        # --- unchanged). See tier1 for rationale. Tier 3 is the contribution
        # --- and is sequential by design (per-day memory), so this tells us how
        # --- much of the epoch is genuine per-step compute vs overhead.
        import time as _time
        _cuda = torch.cuda.is_available()
        def _sync():
            if _cuda:
                torch.cuda.synchronize()
        _t = {"fetch": 0.0, "forward": 0.0, "loss": 0.0, "backward": 0.0,
              "step": 0.0, "item": 0.0, "detach": 0.0}
        _n = 0

        for i, day in enumerate(data.train_days):
            _sync(); _a = _time.perf_counter()
            x, y = data.day_tensor(day)
            _sync(); _b = _time.perf_counter()
            optimizer.zero_grad()
            pred = model(x, time_step=float(i) / data.total_days)
            _sync(); _c = _time.perf_counter()
            loss = F.l1_loss(pred, y)
            _sync(); _d = _time.perf_counter()
            loss.backward()
            _sync(); _e = _time.perf_counter()
            optimizer.step()
            _sync(); _f = _time.perf_counter()
            epoch_loss += loss.item()
            _g = _time.perf_counter()
            model.detach_memory()
            _sync(); _h = _time.perf_counter()

            _t["fetch"]    += _b - _a
            _t["forward"]  += _c - _b
            _t["loss"]     += _d - _c
            _t["backward"] += _e - _d
            _t["step"]     += _f - _e
            _t["item"]     += _g - _f
            _t["detach"]   += _h - _g
            _n += 1

        _total = sum(_t.values())
        logger.info(
            "[tier3][TIMING] epoch=%d days=%d total=%.1fs | "
            "fetch=%.1fs forward=%.1fs loss=%.1fs backward=%.1fs step=%.1fs item=%.1fs detach=%.1fs "
            "| per_day_ms: fetch=%.1f forward=%.1f loss=%.1f backward=%.1f step=%.1f item=%.1f detach=%.1f",
            epoch, _n, _total,
            _t["fetch"], _t["forward"], _t["loss"], _t["backward"], _t["step"], _t["item"], _t["detach"],
            1000 * _t["fetch"] / _n, 1000 * _t["forward"] / _n, 1000 * _t["loss"] / _n,
            1000 * _t["backward"] / _n, 1000 * _t["step"] / _n, 1000 * _t["item"] / _n,
            1000 * _t["detach"] / _n,
        )

        return epoch_loss / len(data.train_days)

    def validate(self, model: nn.Module, data: TrainValData) -> float:
        model.eval()
        self._replay_training(model, data)
        val_errors = []
        with torch.no_grad():
            for j, day in enumerate(data.val_days):
                x, y = data.day_tensor(day)
                pred = model(x, time_step=float(len(data.train_days) + j) / data.total_days)
                val_errors.append((pred - y).abs())
        return torch.cat(val_errors).mean().item()

    def predict(
        self,
        model: nn.Module,
        data: TrainValData,
    ) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        self._replay_training(model, data)
        all_preds, all_targets = [], []
        with torch.no_grad():
            for j, day in enumerate(data.val_days):
                x, y = data.day_tensor(day)
                pred = model(x, time_step=float(len(data.train_days) + j) / data.total_days)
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
                edge_table_seeds=context.edge_table_seeds,
            )

            model.eval()
            self._replay_training(model, data)

            logger.info("[tier3] starting instrumented capture for %d val days", len(data.val_days))
            with torch.no_grad():
                for j, day in enumerate(data.val_days):
                    x, y = data.day_tensor(day)
                    out = model.forward_instrumented(
                        x, time_step=float(len(data.train_days) + j) / data.total_days,
                    )
                    writer.record(DayCapture(
                        trading_day=day.date(), day_index=j,
                        vix_close=None, regime=None,
                        attention_weights=out.attention_weights.cpu().numpy().astype(np.float16),
                        attention_logits=out.attention_logits.cpu().numpy().astype(np.float16),
                        attention_output=out.attention_output.cpu().numpy().astype(np.float16),
                        memory_before=out.memory_before.cpu().numpy().astype(np.float16),
                        memory_after=out.memory_after.cpu().numpy().astype(np.float16),
                        update_gate=out.update_gate.cpu().numpy().astype(np.float16),
                        reset_gate=out.reset_gate.cpu().numpy().astype(np.float16),
                        input_features=out.input_features.cpu().numpy().astype(np.float32),
                        predictions=out.predictions.cpu().numpy().astype(np.float32),
                        targets=y.cpu().numpy().astype(np.float32),
                    ))

            writer.flush()
            conn.close()
            logger.info("[tier3] instrumented capture complete")
        except Exception as exc:
            logger.warning("[tier3] instrumented capture failed (non-fatal): %s", exc)












