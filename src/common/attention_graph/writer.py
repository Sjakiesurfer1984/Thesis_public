"""Writes Tier 3's full instrumentation data to storage.

Two storage layers, same pattern as before but expanded:

Dense layer (object storage): ALL tensors from forward_instrumented(), compressed.
  - attention_weights, attention_logits, attention_output
  - memory_before, memory_after, update_gate, reset_gate
  - input_features, predictions, targets, residuals

Sparse layer (Postgres): top-K attention edges + daily scalar statistics.
  - attention_graph_edges: queryable "who attends to whom"
  - daily_statistics: graph density, entropy, memory norms, drift, gate stats

Scalar statistics are computed INLINE during the evaluation pass (microsecond
numpy operations on 275x275 matrices). They are not computed offline because
storing them now means every future research question about graph dynamics
can be answered with a SQL query rather than loading 600MB of tensors.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import numpy as np
import psycopg2.extras
from scipy.stats import spearmanr

from src.common.attention_graph.schema import create_attention_graph_schema
from src.common.training.storage_repository import StorageRepository

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 10
DEFAULT_BATCH_SIZE = 50


@dataclass
class DayCapture:
    """One day's complete instrumented output, buffered before writing."""
    trading_day: date
    day_index: int
    vix_close: Optional[float]
    regime: Optional[str]
    # Tensors from InstrumentedOutput (all numpy, all detached)
    attention_weights: np.ndarray    # (H, N, N) float16
    attention_logits: np.ndarray     # (H, N, N) float16
    attention_output: np.ndarray     # (N, d) float16
    memory_before: np.ndarray        # (N, d) float16
    memory_after: np.ndarray         # (N, d) float16
    update_gate: np.ndarray          # (N, d) float16
    reset_gate: np.ndarray           # (N, d) float16
    input_features: np.ndarray       # (N, f) float32
    predictions: np.ndarray          # (N,) float32
    targets: np.ndarray              # (N,) float32


class InstrumentedWriter:
    """Captures and persists full instrumented output from Tier 3.

    Composes StorageRepository (dense tensors) and Postgres connection
    (sparse edges + scalar statistics). Replaces the simpler AttentionGraphWriter
    with full PhD-platform instrumentation.

    Arguments
    ---------
    storage: object storage for dense tensor archive
    db_conn: Postgres connection (same DB as manifest)
    tickers: ordered ticker list for index-to-name mapping
    seed, checkpoint_idx: identify this training run
    top_k: how many top attention targets per stock to store in Postgres
    batch_size: how many days to buffer before committing to Postgres
    """

    def __init__(
        self,
        storage: StorageRepository,
        db_conn,
        tickers: list[str],
        tier: int,
        seed: int,
        checkpoint_idx: int,
        prefix: str,
        job_type: str = "walkforward",
        top_k: int = DEFAULT_TOP_K,
        batch_size: int = DEFAULT_BATCH_SIZE,
        edge_table_seeds: "tuple[int, ...] | list[int] | None" = None,
    ) -> None:
        self._storage = storage
        self._conn = db_conn
        self._tickers = tickers
        self._tier = tier
        self._seed = seed
        self._checkpoint_idx = checkpoint_idx
        self._job_type = job_type
        self._prefix = prefix
        self._top_k = top_k
        self._batch_size = batch_size
        # E1b. The sparse edge table is a per-day, per-company, per-head top-K
        # extract of the dense archive. In July it reached 254,345,200 rows,
        # about 60 GB inside Azure Postgres, and every row was inserted while
        # the run was live. It contains nothing original: every row is
        # recomputable from attention.npz, which is kept for ALL seeds. So the
        # edge rows are written only for the seeds named here, fixed in
        # advance so the choice is blind rather than made after seeing the
        # results. Two seeds is the minimum that lets a "who attends to whom"
        # observation be checked for stability with a SQL join; anything that
        # needs more seeds than that has graduated to the dense archives.
        # None means every seed, preserving the old behaviour for callers
        # that do not pass the parameter.
        #
        # Meta rows and daily_statistics are NOT gated: they are tiny, and
        # they are what Chapter 6 reads, so they stay on every seed.
        self._edge_table_seeds = (
            None if edge_table_seeds is None else tuple(int(x) for x in edge_table_seeds)
        )
        self._buffer: list[DayCapture] = []
        self._prev_memory: Optional[np.ndarray] = None  # for memory drift computation

        # Dense archive accumulators
        self._all_attn_weights: list[np.ndarray] = []
        self._all_attn_logits: list[np.ndarray] = []
        self._all_attn_output: list[np.ndarray] = []
        self._all_memory_before: list[np.ndarray] = []
        self._all_memory_after: list[np.ndarray] = []
        self._all_update_gate: list[np.ndarray] = []
        self._all_reset_gate: list[np.ndarray] = []
        self._all_features: list[np.ndarray] = []
        self._all_predictions: list[np.ndarray] = []
        self._all_targets: list[np.ndarray] = []
        self._all_dates: list[str] = []

        create_attention_graph_schema(self._conn)

    def record(self, capture: DayCapture) -> None:
        """Buffer one day's instrumented output."""
        self._buffer.append(capture)

        # Accumulate for dense archive
        self._all_attn_weights.append(capture.attention_weights)
        self._all_attn_logits.append(capture.attention_logits)
        self._all_attn_output.append(capture.attention_output)
        self._all_memory_before.append(capture.memory_before)
        self._all_memory_after.append(capture.memory_after)
        self._all_update_gate.append(capture.update_gate)
        self._all_reset_gate.append(capture.reset_gate)
        self._all_features.append(capture.input_features)
        self._all_predictions.append(capture.predictions)
        self._all_targets.append(capture.targets)
        self._all_dates.append(str(capture.trading_day))

        if len(self._buffer) >= self._batch_size:
            self._write_batch()

    def flush(self) -> None:
        """Write remaining buffer and the dense archive. MUST be called after the last record()."""
        if self._buffer:
            self._write_batch()
        self._write_dense_archive()
        logger.info(
            "[instrumented] %s: %d days archived",
            self._prefix, len(self._all_dates),
        )

    def _write_batch(self) -> None:
        """Commit buffered days to Postgres: meta rows, sparse edges, scalar stats."""
        if not self._buffer:
            return

        # The dense_key stored in Postgres points to the attention.npz file
        # that _write_dense_archive will produce, so analysis queries can
        # join directly from the sparse edge rows to the full tensor archive.
        dense_key = f"{self._prefix}/attention.npz"

        with self._conn, self._conn.cursor() as cur:
            for capture in self._buffer:
                # Insert meta row
                cur.execute(
                    """INSERT INTO attention_graph_meta
                       (tier, job_type, seed, checkpoint_idx, trading_day, day_index, vix_close, regime, dense_key)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (tier, job_type, seed, checkpoint_idx, trading_day) DO NOTHING
                       RETURNING id""",
                    (self._tier, self._job_type, self._seed, self._checkpoint_idx, capture.trading_day,
                     capture.day_index, capture.vix_close, capture.regime, dense_key),
                )
                row = cur.fetchone()
                if row is None:
                    continue  # idempotent: already exists
                meta_id = row[0]

                # Sparse top-K edges, only for the seeds elected into the
                # table (E1b). All other artefacts for this day are unaffected.
                write_edges = (
                    self._edge_table_seeds is None
                    or self._seed in self._edge_table_seeds
                )
                edge_rows = (
                    self._extract_top_k(meta_id, capture.attention_weights)
                    if write_edges else []
                )
                if edge_rows:
                    psycopg2.extras.execute_values(
                        cur,
                        """INSERT INTO attention_graph_edges
                           (meta_id, head_idx, source_idx, target_idx, weight, rank)
                           VALUES %s ON CONFLICT (meta_id, head_idx, source_idx, rank) DO NOTHING""",
                        edge_rows,
                    )

                # Scalar statistics
                stats = self._compute_statistics(capture)
                cols = ", ".join(stats.keys())
                placeholders = ", ".join(["%s"] * len(stats))
                cur.execute(
                    f"""INSERT INTO daily_statistics (meta_id, {cols})
                        VALUES (%s, {placeholders})
                        ON CONFLICT (meta_id) DO NOTHING""",
                    [meta_id] + list(stats.values()),
                )

                # Track previous memory for drift computation
                self._prev_memory = capture.memory_after.copy()

        self._buffer.clear()

    def _compute_statistics(self, capture: DayCapture) -> dict[str, Optional[float]]:
        """Compute all scalar statistics for one day. Microsecond numpy operations."""
        attn = capture.attention_weights  # (H, N, N)
        H, N, _ = attn.shape
        uniform_threshold = 1.0 / N  # baseline: uniform attention

        stats: dict[str, Optional[float]] = {}

        # --- per-head graph statistics ---
        for h in range(H):
            a = attn[h].astype(np.float64)  # upcast for numerical stability

            # Density: fraction of edges above uniform baseline
            dense = float(np.mean(a > uniform_threshold))
            stats[f"density_head{h}"] = dense

            # Mean degree: average number of strong connections per stock
            stats[f"mean_degree_head{h}"] = float(np.sum(a > uniform_threshold) / N)

            # Max weight: most confident edge
            stats[f"max_weight_head{h}"] = float(np.max(a))

            # Entropy: H = -sum(a * log(a)), averaged across source stocks
            # Clamp to avoid log(0)
            a_safe = np.clip(a, 1e-10, 1.0)
            entropy = -np.sum(a_safe * np.log(a_safe), axis=-1).mean()
            stats[f"entropy_head{h}"] = float(entropy)

            # Self-attention: mean of the diagonal
            stats[f"self_attn_head{h}"] = float(np.mean(np.diag(a)))

        # --- cross-head agreement (Spearman correlation of flattened matrices) ---
        flat = [attn[h].flatten() for h in range(H)]
        pairs = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
        for i, j in pairs:
            rho, _ = spearmanr(flat[i], flat[j])
            stats[f"cross_head_{i}{j}"] = float(rho) if not np.isnan(rho) else None

        # --- memory statistics ---
        mem = capture.memory_after  # (N, d)
        norms = np.linalg.norm(mem, axis=1)  # (N,)
        stats["memory_norm_mean"] = float(np.mean(norms))
        stats["memory_norm_std"] = float(np.std(norms))
        stats["memory_norm_min"] = float(np.min(norms))
        stats["memory_norm_max"] = float(np.max(norms))

        # Memory drift: how much each stock's memory changed from yesterday
        if self._prev_memory is not None:
            drift = np.linalg.norm(mem - self._prev_memory, axis=1)  # (N,)
            stats["memory_drift_mean"] = float(np.mean(drift))
            stats["memory_drift_std"] = float(np.std(drift))
        else:
            stats["memory_drift_mean"] = None
            stats["memory_drift_std"] = None

        # --- GRU update gate statistics ---
        gate = capture.update_gate  # (N, d)
        gate_means = np.mean(gate, axis=1)  # per-stock mean gate activation
        stats["update_gate_mean"] = float(np.mean(gate_means))
        stats["update_gate_std"] = float(np.std(gate_means))

        # --- prediction statistics ---
        residuals = capture.predictions - capture.targets
        stats["pred_mae"] = float(np.mean(np.abs(residuals)))
        stats["pred_rmse"] = float(np.sqrt(np.mean(residuals ** 2)))
        stats["pred_mean_residual"] = float(np.mean(residuals))
        stats["pred_std_residual"] = float(np.std(residuals))

        return stats

    def _extract_top_k(self, meta_id: int, attn_weights: np.ndarray) -> list[tuple]:
        """Extract top-K strongest attention targets per source per head.

        np.argpartition requires kth to be a valid index into the axis,
        i.e. strictly less than n. When top_k >= n (small universes like
        the 10-ticker synthetic smoke test), clamp to n - 1 so the call
        never goes out of bounds. This bug silently killed Tier 3 capture
        on the synthetic universe because capture failure is non-fatal.
        """
        num_heads, n, _ = attn_weights.shape

        # kth index must be < n. For n=1 there is nothing to rank; skip.
        if n < 2:
            return []
        k = min(self._top_k, n - 1)

        rows = []
        for h in range(num_heads):
            hw = attn_weights[h]
            top_k_idx = np.argpartition(-hw, k, axis=1)[:, :k]
            for src in range(n):
                targets = top_k_idx[src]
                weights = hw[src, targets]
                order = np.argsort(-weights)
                for rank_zero, idx in enumerate(order):
                    rows.append((
                        meta_id, int(h), int(src), int(targets[idx]),
                        float(weights[idx]), rank_zero + 1,
                    ))
        return rows

    def _write_dense_archive(self) -> None:
        """Write per-day tensors as two focused .npz files under the checkpoint prefix.

        attention.npz: attention weights, logits and output (Tier 3 only).
        memory.npz: GRU memory states and gate activations (Tiers 2 and 3).

        Both files land at tier{N}/seed{S}/checkpoint{C}/ alongside the
        five base artifacts written by ArtifactPersister, so the entire
        checkpoint is self-contained in one directory.
        """
        if not self._all_dates:
            return

        from src.common.training.artifact_writers import (
            AttentionTensorWriter,
            MemoryTensorWriter,
        )

        prefix = self._prefix

        AttentionTensorWriter(
            attn_weights=self._all_attn_weights,
            attn_logits=self._all_attn_logits,
            attn_output=self._all_attn_output,
            dates=self._all_dates,
            tickers=self._tickers,
        ).write(prefix, self._storage)

        MemoryTensorWriter(
            memory_before=self._all_memory_before,
            memory_after=self._all_memory_after,
            update_gate=self._all_update_gate,
            reset_gate=self._all_reset_gate,
            dates=self._all_dates,
            tickers=self._tickers,
        ).write(prefix, self._storage)












