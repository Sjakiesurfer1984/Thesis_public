"""GraphStructureWriter regression tests.

The 16 August local smoke run found every Tier 2 graph.npz write failing with
"could not broadcast input array from shape (2,90) into shape (2,)". The
writer had passed review, passed import, and failed only when handed what the
rolling graph actually produces: per-day edge lists of different lengths.
These tests feed the writer exactly that, plus the equal-shape case that
silently produced the wrong layout, and read the archive back.
"""
from __future__ import annotations

import io

import numpy as np
import pytest


class _MemoryStorage:
    """Just enough StorageRepository to catch the bytes."""

    def __init__(self) -> None:
        self.saved: dict[str, bytes] = {}

    def save(self, key: str, data: bytes) -> None:
        self.saved[key] = data

    def load(self, key: str) -> bytes:
        return self.saved[key]

    def exists(self, key: str) -> bool:
        return key in self.saved


def _roundtrip(edge_indices, edge_weights, dates, build_dates, tickers):
    pytest.importorskip("torch")  # artifact_writers imports torch at module level
    from src.common.training.artifact_writers import GraphStructureWriter

    storage = _MemoryStorage()
    GraphStructureWriter(
        edge_indices=edge_indices,
        edge_weights=edge_weights,
        dates=dates,
        tickers=tickers,
        graph_build_dates=build_dates,
    ).write("tier2/seed0/checkpoint0/walkforward", storage)
    raw = storage.saved["tier2/seed0/checkpoint0/walkforward/graph.npz"]
    return np.load(io.BytesIO(raw), allow_pickle=True)


def test_ragged_edge_lists_write_and_read_back():
    """The failing case from the smoke run: edge counts differ across days."""
    edges = [
        np.zeros((2, 90), dtype=np.int32),
        np.zeros((2, 74), dtype=np.int32),
        np.zeros((2, 102), dtype=np.int32),
    ]
    weights = [np.ones(90, np.float32), np.ones(74, np.float32), np.ones(102, np.float32)]
    z = _roundtrip(edges, weights, ["2021-01-04", "2021-01-05", "2021-01-06"],
                   ["2021-01-04"] * 3, [f"T{i}" for i in range(12)])

    e = z["correlation_graph_edges"]
    assert e.shape == (3,), "one entry per day, whatever each day's edge count"
    assert e[0].shape == (2, 90) and e[1].shape == (2, 74) and e[2].shape == (2, 102)
    w = z["correlation_values"]
    assert w[1].shape == (74,), "weights stay aligned with their day's edges"


def test_equal_shape_days_get_the_same_layout():
    """The complete-graph case. Before the fix this silently produced a
    stacked (days, 2, E) block, a different file layout from the rolling
    graph's, so a reader written against one would break on the other."""
    edges = [np.zeros((2, 144), dtype=np.int32)] * 4
    weights = [np.ones(144, np.float32)] * 4
    z = _roundtrip(edges, weights, [f"2021-01-0{d}" for d in range(4, 8)],
                   ["2021-01-04"] * 4, [f"T{i}" for i in range(12)])

    e = z["correlation_graph_edges"]
    assert e.shape == (4,), "must match the ragged layout, not stack to (4, 2, 144)"
    assert e[0].shape == (2, 144)


def test_build_dates_ride_along():
    edges = [np.zeros((2, 10), dtype=np.int32)] * 2
    weights = [np.ones(10, np.float32)] * 2
    z = _roundtrip(edges, weights, ["2021-02-01", "2021-02-02"],
                   ["2021-01-15", "2021-01-15"], ["A", "B", "C"])
    assert list(z["graph_build_dates"]) == ["2021-01-15", "2021-01-15"]
    assert list(z["dates"]) == ["2021-02-01", "2021-02-02"]
