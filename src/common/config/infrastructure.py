"""Infrastructure configuration: postgres, storage, worker settings.

Contains only deployment-level settings. Never contains model parameters
or experiment parameters. The same infrastructure config works for any
experiment type (hyperparameter sweep, threshold sweep, walkforward).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import yaml


@dataclass(frozen=True)
class StorageConfig:
    """Object storage settings."""

    endpoint_url: Optional[str]  # None = real S3/Azure, set = MinIO
    access_key: Optional[str]
    secret_key: Optional[str]
    buckets: dict[int, str]  # {tier: bucket_name}


@dataclass(frozen=True)
class InfrastructureConfig:
    """All deployment-level settings. Never contains model or experiment params."""

    db_dsn: str
    storage: StorageConfig
    device: str  # "cpu" or "cuda"
    heartbeat_interval_seconds: int
    stale_timeout_seconds: int

    # E1b. Which seeds write rows into the attention_graph_edges table.
    # The table is a top-K convenience extract of the dense attention.npz
    # archives, which are kept for every seed regardless; in July, writing
    # it for all ten seeds produced 254,345,200 rows, about 60 GB inside
    # Azure Postgres, inserted while the run was live. Two seeds, fixed in
    # advance, is the minimum that lets an attention pattern be checked for
    # replication with a SQL join. Meta rows and daily_statistics are not
    # affected by this setting and are written for every seed. An empty
    # tuple disables the edge table entirely; the per-environment YAML may
    # override under instrumentation: edge_table_seeds.
    edge_table_seeds: tuple = (0, 1)


def _r(v: Optional[str]) -> Optional[str]:
    """Expand ${ENV_VAR} references."""
    return None if v is None else os.path.expandvars(v)


def load_infrastructure_config(path: str) -> InfrastructureConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    pg = raw["postgres"]
    st = raw["storage"]
    w = raw.get("worker", {})

    buckets = {int(k): v for k, v in st["buckets"].items()}

    inst = raw.get("instrumentation", {}) or {}
    edge_seeds = tuple(int(x) for x in inst.get("edge_table_seeds", (0, 1)))

    return InfrastructureConfig(
        db_dsn=_r(pg["dsn"]),
        storage=StorageConfig(
            endpoint_url=_r(st.get("endpoint_url")),
            access_key=_r(st.get("access_key")),
            secret_key=_r(st.get("secret_key")),
            buckets=buckets,
        ),
        device=w.get("device", "cpu"),
        heartbeat_interval_seconds=int(w.get("heartbeat_interval_seconds", 30)),
        stale_timeout_seconds=int(w.get("stale_timeout_seconds", 300)),
        edge_table_seeds=edge_seeds,
    )




