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
from src.common.training.information_set import graph_information_cutoff
from src.common.training.artifact_writers import GraphStructureWriter

logger = logging.getLogger(__name__)


def _rolling_correlation_from(hp: dict) -> RollingCorrelationStrategy:
    """Default graph factory: the thresholded rolling Pearson graph."""
    return RollingCorrelationStrategy(
        threshold=float(hp["correlation_threshold"]),
        window_days=hp["rolling_window_days"],
        recompute_every=hp["graph_recompute_every_days"],
    )


class Tier2TGNTrainer:
    """TierTrainer for the TGN that consumes an externally built graph.

    The model, the memory, the attention inputs and the pipeline order are
    fixed. The graph is injected, because the graph is the experimental
    variable. Tier 2 receives the rolling correlation strategy; Tier 5, the
    ablation, receives the complete-graph strategy and nothing else changes.

    Composition rather than a subclass: an ablation that differs by one
    collaborator should not be a new class hierarchy, because inheritance here
    would make it possible for the two to drift apart in some second respect
    without anyone noticing, which is exactly the confound being removed.
    """

    def __init__(self, graph_strategy_factory=_rolling_correlation_from) -> None:
        self._hp: dict | None = None
        self._graph_strategy = None
        self._graph_strategy_factory = graph_strategy_factory

    def build(self, hp: dict, data: TrainValData) -> tuple[nn.Module, Optimizer]:
        self._hp = hp
        self._graph_strategy = self._graph_strategy_factory(hp)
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

    def _returns_available_for_graph(self, data: TrainValData, val_idx: int) -> dict:
        """Returns observable for graph construction on evaluation day val_idx.

        The timeline is train_days followed by val_days. On evaluation day j the
        forecast origin sits at combined position len(train_days) + j, and the
        buffer requires the correlation window to end at t - 5. The admissible
        history is therefore every trading day up to and including combined
        position len(train_days) + j - 5, which begins to include already
        observed evaluation days once j exceeds the buffer.

        P0.2 of the critical review. The superseded implementation computed the
        history once at the end of training and handed that same series to every
        refresh, so the 20-day refresh fired on schedule but rebuilt an identical
        graph each time. Tier 2's evaluation graph therefore changed only at the
        60-day retraining cadence rather than the 20 days the design specifies.
        It used less recent information than intended, never more.
        """
        timeline = list(data.train_days) + list(data.val_days)
        cutoff_pos = graph_information_cutoff(len(data.train_days) + val_idx)
        days = timeline[: cutoff_pos + 1]
        return {t: data.per_ticker[t].loc[days, "log_return"] for t in data.tickers}

    def _evaluation_graphs(self, data: TrainValData):
        """Yield (j, day, edge_index) for every evaluation day.

        P0.3 of the critical review. validate(), predict() and post_hook() all
        iterate this one generator, so the graph saved in the instrumentation
        artefacts is by construction the graph used for the prediction.
        Previously each maintained its own loop and they could drift apart.

        The strategy is reset first because _replay_training advances its refresh
        counter over the whole training period; without the reset the first
        evaluation refresh would land on a day determined by how many training
        days happened to be replayed.
        """
        self._graph_strategy.reset()
        for j, day in enumerate(data.val_days):
            edge_index = self._recompute_edges(
                lambda j=j: self._returns_available_for_graph(data, j),
                data,
                day_label=day,
            )
            yield j, day, edge_index

    def _recompute_edges(self, returns_provider, data: TrainValData, day_label=None):
        """Recompute the rolling-correlation edge_index and move it to the
        training device so it matches the model and batch tensors. The
        strategy builds edges from pandas/numpy (CPU); this is the single
        place that device move happens, so all call sites stay identical.
        """
        return self._graph_strategy.maybe_recompute(
            returns_provider, day_label=day_label
        ).to(data.device)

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
        val_errors = []
        with torch.no_grad():
            for j, day, edge_index in self._evaluation_graphs(data):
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
        all_preds, all_targets = [], []
        with torch.no_grad():
            for j, day, edge_index in self._evaluation_graphs(data):
                x, y = data.day_tensor(day)
                t = float(len(data.train_days) + j) / data.total_days
                pred = model(x, edge_index, time_step=t)
                all_preds.append(pred.cpu().numpy())
                all_targets.append(y.cpu().numpy())
        return np.concatenate(all_preds), np.concatenate(all_targets)

    def _write_graph_structure(
        self, data: TrainValData, job: JobRecord, storage: StorageRepository
    ) -> None:
        """Archive the external correlation topology used on each evaluation day.

        Tier 2 carries two different relational objects and the analysis has to
        be able to tell them apart: the thresholded Pearson graph the model was
        handed, and the attention weights the model then learnt over it.
        ``GraphStructureWriter`` existed in the codebase and was never
        instantiated, so the July run archived the second and not the first, and
        which correlation graph was in force on which day is not recoverable
        from its artefacts.

        This runs independently of the instrumented capture, which needs a
        database connection. A missing or unreachable Postgres must not cost us
        the topology as well.
        """
        from src.common.training.artifact_persister import checkpoint_prefix as _cp

        edge_indices: list[np.ndarray] = []
        edge_weights: list[np.ndarray] = []
        dates: list[str] = []
        build_labels: list[str] = []

        for _j, day, edge_index in self._evaluation_graphs(data):
            edge_indices.append(edge_index.cpu().numpy().astype(np.int32))
            w = self._graph_strategy.current_edge_weights
            edge_weights.append(
                np.asarray(w, dtype=np.float32) if w is not None
                else np.zeros(edge_index.shape[1], dtype=np.float32)
            )
            dates.append(str(day.date()))
            label = self._graph_strategy.last_build_label
            build_labels.append(str(label.date()) if hasattr(label, "date") else str(label))

        GraphStructureWriter(
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            dates=dates,
            tickers=list(data.tickers),
            graph_build_dates=build_labels,
        ).write(
            _cp(job.tier, job.seed, job.checkpoint_idx, job.job_type, job.hyperparams),
            storage,
        )
        n_rebuilds = len(set(build_labels))
        logger.info(
            "[tier2] graph.npz written: %d evaluation days, %d distinct graphs, "
            "%d edges on the first day",
            len(edge_indices), n_rebuilds,
            edge_indices[0].shape[1] if edge_indices else 0,
        )

    def post_hook(
        self,
        model: nn.Module,
        data: TrainValData,
        job: JobRecord,
        storage: StorageRepository,
        context: TrainContext,
    ) -> None:
        try:
            self._write_graph_structure(data, job, storage)
        except Exception as exc:
            import traceback
            logger.warning("[tier2] graph.npz write failed (non-fatal): %s", exc)
            logger.warning("[tier2] full traceback:\n%s", traceback.format_exc())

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
            N = len(data.tickers)

            logger.info("[tier2] starting instrumented capture for %d evaluation days", len(data.val_days))
            with torch.no_grad():
                for j, day, edge_index in self._evaluation_graphs(data):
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












