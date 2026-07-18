"""Postgres schema for Tier 3's instrumentation data.

Three tables:
  - attention_graph_meta: one row per (seed, checkpoint, day). Index into the
    dense tensor archive and the regime labels.
  - attention_graph_edges: sparse top-K attention targets per stock per head
    per day. The queryable layer for "who does AAPL attend to?"
  - daily_statistics: scalar graph and memory statistics per day. The queryable
    layer for "how did graph density evolve over time?" and "when did memory
    drift spike?"

All tables use CREATE TABLE IF NOT EXISTS and are safe to call repeatedly.
"""
from __future__ import annotations

_ATTENTION_GRAPH_SCHEMA = """
-- Metadata: one row per (seed, checkpoint, day).
CREATE TABLE IF NOT EXISTS attention_graph_meta (
    id              SERIAL PRIMARY KEY,
    tier            INTEGER NOT NULL,
    job_type        TEXT NOT NULL DEFAULT 'walkforward',
    seed            INTEGER NOT NULL,
    checkpoint_idx  INTEGER NOT NULL,
    trading_day     DATE NOT NULL,
    day_index       INTEGER NOT NULL,
    vix_close       REAL,
    regime          TEXT,
    dense_key       TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tier, job_type, seed, checkpoint_idx, trading_day)
);
CREATE INDEX IF NOT EXISTS idx_attn_meta_regime
    ON attention_graph_meta (regime);
CREATE INDEX IF NOT EXISTS idx_attn_meta_seed_day
    ON attention_graph_meta (seed, trading_day);

-- Sparse top-K edges per source stock per head per day.
CREATE TABLE IF NOT EXISTS attention_graph_edges (
    id              SERIAL PRIMARY KEY,
    meta_id         INTEGER NOT NULL REFERENCES attention_graph_meta(id) ON DELETE CASCADE,
    head_idx        SMALLINT NOT NULL,
    source_idx      SMALLINT NOT NULL,
    target_idx      SMALLINT NOT NULL,
    weight          REAL NOT NULL,
    rank            SMALLINT NOT NULL,
    UNIQUE (meta_id, head_idx, source_idx, rank)
);
CREATE INDEX IF NOT EXISTS idx_attn_edges_source
    ON attention_graph_edges (meta_id, source_idx);
CREATE INDEX IF NOT EXISTS idx_attn_edges_target
    ON attention_graph_edges (meta_id, target_idx);

-- Daily scalar statistics: graph metrics, memory metrics, prediction metrics.
-- One row per (seed, checkpoint, day). Queryable for time series analysis.
-- All columns are nullable because not all statistics may be available
-- for every day (e.g. memory_drift is undefined on the first day).
CREATE TABLE IF NOT EXISTS daily_statistics (
    id                  SERIAL PRIMARY KEY,
    meta_id             INTEGER NOT NULL REFERENCES attention_graph_meta(id) ON DELETE CASCADE,

    -- Graph density per head: fraction of attention weights above 1/N threshold
    density_head0       REAL,
    density_head1       REAL,
    density_head2       REAL,
    density_head3       REAL,

    -- Mean degree per head: average number of strong connections per stock
    mean_degree_head0   REAL,
    mean_degree_head1   REAL,
    mean_degree_head2   REAL,
    mean_degree_head3   REAL,

    -- Max attention weight per head: how peaked is the most confident edge
    max_weight_head0    REAL,
    max_weight_head1    REAL,
    max_weight_head2    REAL,
    max_weight_head3    REAL,

    -- Attention entropy per head: H = -sum(a * log(a)), uniformity measure
    entropy_head0       REAL,
    entropy_head1       REAL,
    entropy_head2       REAL,
    entropy_head3       REAL,

    -- Self-attention per head: mean of attention diagonal (how much stocks attend to themselves)
    self_attn_head0     REAL,
    self_attn_head1     REAL,
    self_attn_head2     REAL,
    self_attn_head3     REAL,

    -- Cross-head agreement: Spearman correlation between heads' flattened attention matrices
    -- 6 pairs: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3)
    cross_head_01       REAL,
    cross_head_02       REAL,
    cross_head_03       REAL,
    cross_head_12       REAL,
    cross_head_13       REAL,
    cross_head_23       REAL,

    -- Memory statistics (across all stocks)
    memory_norm_mean    REAL,
    memory_norm_std     REAL,
    memory_norm_min     REAL,
    memory_norm_max     REAL,

    -- Memory drift: mean ||memory_i(t) - memory_i(t-1)|| across stocks
    -- NULL on the first day (no previous memory to compare to)
    memory_drift_mean   REAL,
    memory_drift_std    REAL,

    -- GRU update gate statistics (how much old memory is retained)
    -- Mean update gate near 1.0 = mostly keeping old memory (stable)
    -- Mean update gate near 0.0 = mostly overwriting (volatile/learning)
    update_gate_mean    REAL,
    update_gate_std     REAL,

    -- Prediction statistics
    pred_mae            REAL,
    pred_rmse           REAL,
    pred_mean_residual  REAL,
    pred_std_residual   REAL,

    UNIQUE (meta_id)
);
CREATE INDEX IF NOT EXISTS idx_daily_stats_meta
    ON daily_statistics (meta_id);
"""


def create_attention_graph_schema(conn) -> None:
    """Create all instrumentation tables. Idempotent."""
    with conn, conn.cursor() as cur:
        cur.execute(_ATTENTION_GRAPH_SCHEMA)












