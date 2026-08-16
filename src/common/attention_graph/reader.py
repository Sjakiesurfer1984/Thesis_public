"""Reads Tier 3's inferred attention graphs back from storage for visualization.

Two access patterns:

1. Sparse queries via Postgres (fast, filtered):
   "Show me AAPL's top attention targets on 2022-03-15, head 0"
   "Show me all regime-transition days for seed 0"
   "Which stocks received the most incoming attention during high-vol regimes?"

2. Dense reconstruction from object storage (complete, bulk):
   "Give me the full (4, 275, 275) attention matrix for every day in checkpoint 5"
   Used for heatmap animations, full-graph visualizations, PCA on attention patterns.

Usage:
    reader = AttentionGraphReader(storage, db_conn, tickers, tier=3)

    # Sparse: fast targeted queries
    edges = reader.top_edges_for_stock(seed=0, checkpoint_idx=5,
                                        trading_day=date(2022, 3, 15),
                                        source_ticker='AAPL', head_idx=0)

    # Sparse: all transition-regime days
    transition_days = reader.days_by_regime(seed=0, regime='transition')

    # Dense: full matrix reconstruction
    dense = reader.load_dense(seed=0, checkpoint_idx=5)
    # dense['attention_weights'] is (num_days, 4, N, N) float16
    # dense['dates'] is array of date strings
    # dense['tickers'] is array of ticker symbols
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date
from typing import Optional

import numpy as np

from src.common.training.storage_repository import StorageRepository


@dataclass(frozen=True)
class AttentionEdge:
    """One sparse attention edge, returned by query methods."""
    trading_day: date
    head_idx: int
    source_ticker: str
    target_ticker: str
    weight: float
    rank: int
    regime: Optional[str]
    vix_close: Optional[float]


@dataclass(frozen=True)
class AttentionDayMeta:
    """Metadata for one trading day's attention capture."""
    trading_day: date
    day_index: int
    regime: Optional[str]
    vix_close: Optional[float]


class AttentionGraphReader:
    """Reads attention graph data from Postgres (sparse) and object storage (dense).

    Composes a StorageRepository and a Postgres connection. Uses the same
    connection as the manifest (same database, different tables).

    Arguments
    ---------
    storage:
        The object storage repository for Tier 3's bucket. Used to load the
        compressed .npz dense archives.
    db_conn:
        A psycopg2 connection to the database containing the attention_graph_meta
        and attention_graph_edges tables.
    tickers:
        The ordered list of ticker symbols, used to map integer indices in the
        sparse table back to human-readable names. Must be the same list (same
        order) as was passed to the writer.
    """

    def __init__(self, storage: StorageRepository, db_conn, tickers: list[str], tier: int) -> None:
        self._storage = storage
        self._conn = db_conn
        self._tickers = tickers
        self._tier = tier
        self._ticker_to_idx = {t: i for i, t in enumerate(tickers)}

    # ── sparse queries (Postgres) ────────────────────────────────────────

    def top_edges_for_stock(
        self,
        seed: int,
        checkpoint_idx: int,
        trading_day: date,
        source_ticker: str,
        head_idx: Optional[int] = None,
    ) -> list[AttentionEdge]:
        """Return the top-K attention targets for a specific stock on a specific day.

        If head_idx is None, returns edges from all heads. Results are ordered
        by rank (strongest first).
        """
        source_idx = self._ticker_to_idx[source_ticker]
        head_filter = "AND e.head_idx = %s" if head_idx is not None else ""

        params = [seed, checkpoint_idx, trading_day, source_idx]
        if head_idx is not None:
            params.append(head_idx)

        with self._conn, self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT m.trading_day, e.head_idx, e.source_idx, e.target_idx,
                       e.weight, e.rank, m.regime, m.vix_close
                FROM attention_graph_edges e
                JOIN attention_graph_meta m ON e.meta_id = m.id
                WHERE m.seed = %s
                  AND m.checkpoint_idx = %s
                  AND m.trading_day = %s
                  AND e.source_idx = %s
                  {head_filter}
                ORDER BY e.head_idx, e.rank
                """,
                params,
            )
            return [
                AttentionEdge(
                    trading_day=row[0],
                    head_idx=row[1],
                    source_ticker=self._tickers[row[2]],
                    target_ticker=self._tickers[row[3]],
                    weight=row[4],
                    rank=row[5],
                    regime=row[6],
                    vix_close=row[7],
                )
                for row in cur.fetchall()
            ]

    def top_incoming_attention(
        self,
        seed: int,
        checkpoint_idx: int,
        trading_day: date,
        target_ticker: str,
        head_idx: Optional[int] = None,
    ) -> list[AttentionEdge]:
        """Return stocks that attend most strongly TO a given target stock.

        The reverse view of top_edges_for_stock: who is paying attention to
        this stock, rather than who this stock is paying attention to.
        """
        target_idx = self._ticker_to_idx[target_ticker]
        head_filter = "AND e.head_idx = %s" if head_idx is not None else ""

        params = [seed, checkpoint_idx, trading_day, target_idx]
        if head_idx is not None:
            params.append(head_idx)

        with self._conn, self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT m.trading_day, e.head_idx, e.source_idx, e.target_idx,
                       e.weight, e.rank, m.regime, m.vix_close
                FROM attention_graph_edges e
                JOIN attention_graph_meta m ON e.meta_id = m.id
                WHERE m.seed = %s
                  AND m.checkpoint_idx = %s
                  AND m.trading_day = %s
                  AND e.target_idx = %s
                  {head_filter}
                ORDER BY e.weight DESC
                """,
                params,
            )
            return [
                AttentionEdge(
                    trading_day=row[0],
                    head_idx=row[1],
                    source_ticker=self._tickers[row[2]],
                    target_ticker=self._tickers[row[3]],
                    weight=row[4],
                    rank=row[5],
                    regime=row[6],
                    vix_close=row[7],
                )
                for row in cur.fetchall()
            ]

    def days_by_regime(
        self,
        seed: int,
        regime: str,
        checkpoint_idx: Optional[int] = None,
    ) -> list[AttentionDayMeta]:
        """Return all captured days that fall in a given regime.

        Useful for filtering: "show me all high-volatility days" or "show me
        the 20-day transition windows around regime boundaries."
        """
        ckpt_filter = "AND checkpoint_idx = %s" if checkpoint_idx is not None else ""
        params: list = [seed, regime]
        if checkpoint_idx is not None:
            params.append(checkpoint_idx)

        with self._conn, self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT trading_day, day_index, regime, vix_close
                FROM attention_graph_meta
                WHERE seed = %s AND regime = %s {ckpt_filter}
                ORDER BY trading_day
                """,
                params,
            )
            return [
                AttentionDayMeta(
                    trading_day=row[0], day_index=row[1],
                    regime=row[2], vix_close=row[3],
                )
                for row in cur.fetchall()
            ]

    def edge_time_series(
        self,
        seed: int,
        source_ticker: str,
        target_ticker: str,
        head_idx: int,
        checkpoint_idx: Optional[int] = None,
    ) -> list[tuple[date, float]]:
        """Return the attention weight from source to target over time.

        Produces a (date, weight) time series for one specific directed edge
        on one specific head. Useful for plotting how the relationship between
        two stocks evolves across the test period, especially around regime
        changes.

        Note: only days where the target was in the source's top-K are returned.
        If the target drops out of the top-K on some days, those days will have
        gaps. Use the dense archive for gap-free reconstruction.
        """
        source_idx = self._ticker_to_idx[source_ticker]
        target_idx = self._ticker_to_idx[target_ticker]
        ckpt_filter = "AND m.checkpoint_idx = %s" if checkpoint_idx is not None else ""
        params: list = [seed, head_idx, source_idx, target_idx]
        if checkpoint_idx is not None:
            params.append(checkpoint_idx)

        with self._conn, self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT m.trading_day, e.weight
                FROM attention_graph_edges e
                JOIN attention_graph_meta m ON e.meta_id = m.id
                WHERE m.seed = %s
                  AND e.head_idx = %s
                  AND e.source_idx = %s
                  AND e.target_idx = %s
                  {ckpt_filter}
                ORDER BY m.trading_day
                """,
                params,
            )
            return [(row[0], row[1]) for row in cur.fetchall()]

    # ── dense reconstruction (object storage) ────────────────────────────

    def load_dense(self, seed: int, checkpoint_idx: int) -> dict[str, np.ndarray]:
        """Load the full dense instrumentation archive for one (seed, checkpoint).

        Returns a dict with keys:
            'attention_weights': (D, H, N, N) float16 - softmax attention (the inferred graph)
            'attention_logits': (D, H, N, N) float16 - pre-softmax pairwise compatibility
                                scores. NOT probabilities and NOT calibrated
                                confidence: softmax is invariant to adding a
                                constant across a row, so absolute magnitude
                                carries no confidence interpretation
            'attention_output': (D, N, d_model) float16 - what the graph told each stock
            'memory_before': (D, N, d_model) float16 - memory state before GRU update
            'memory_after': (D, N, d_model) float16 - memory state after GRU update
            'update_gate': (D, N, d_model) float16 - GRU update gate (forgetting rate)
            'reset_gate': (D, N, d_model) float16 - GRU reset gate
            'input_features': (D, N, 6) float32 - the six-dimensional engineered feature
                              representation per stock per day. Not raw OHLCV:
                              each is a 60-day rolling per-equity z-score
            'predictions': (D, N) float32 - model output
            'targets': (D, N) float32 - actual 5-day realised volatility
            'residuals': (D, N) float32 - predictions minus targets
            'dates': (D,) string array
            'tickers': (N,) string array
        """
        from src.common.training.artifact_persister import checkpoint_prefix

        # analysis reads the main walkforward run's instrumentation
        key = f"{checkpoint_prefix(self._tier, seed, checkpoint_idx, 'walkforward')}/attention.npz"
        raw = self._storage.load(key)
        buf = io.BytesIO(raw)
        return dict(np.load(buf, allow_pickle=False))












