"""Unit tests for the database save-contract checks.

These run with no real database. A FakeQueryPort returns canned answers, so
each check can be driven into both its passing and its failing state. The
key test is that InstrumentedTiersHaveMetaCheck FAILS on exactly the
scenario that slipped through last time: tier 2 has meta rows, tier 3 has
none.

Run:  python -m pytest tests/test_db_verification.py -v
      (or plain: python tests/test_db_verification.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.export.db_verification import (
    AllTiersRanCheck,
    AttentionStatisticsNonZeroCheck,
    DailyStatisticsPopulatedCheck,
    DailyStatisticsSchemaCheck,
    DenseKeyPresentCheck,
    EdgesLinkToMetaCheck,
    InstrumentedTiersHaveMetaCheck,
    ManifestCompletedCheck,
    SweepResultsRecordedCheck,
)


class FakeQueryPort:
    """Returns canned results keyed by a distinctive fragment of the SQL.

    Checks depend on the QueryPort interface, so this fake substitutes for a
    real connection with zero infrastructure (dependency inversion paying off).
    """
    def __init__(self, scalars: dict, row_sets: dict) -> None:
        self._scalars = scalars
        self._row_sets = row_sets

    def _match(self, sql: str, table: dict):
        # match the most specific (longest) fragment that appears, so a query
        # containing several table names resolves to its intended answer
        best = None
        for fragment, value in table.items():
            if fragment in sql and (best is None or len(fragment) > len(best[0])):
                best = (fragment, value)
        if best is None:
            raise AssertionError(f"no fake answer for SQL: {sql[:80]}")
        return best[1]

    def scalar(self, sql: str, params: tuple = ()):
        return self._match(sql, self._scalars)

    def rows(self, sql: str, params: tuple = ()):
        return self._match(sql, self._row_sets)


def _healthy_port() -> FakeQueryPort:
    """A database where everything was saved correctly."""
    return FakeQueryPort(
        scalars={
            "LEFT JOIN attention_graph_meta": 0,          # no orphan edges
            "COUNT(*) FROM attention_graph_meta": 506,     # meta rows
            "COUNT(*) FROM daily_statistics WHERE": 0,     # no all-NULL rows
            "COUNT(*) FROM daily_statistics": 506,         # stats == meta
            "information_schema.columns": 38,              # full schema
            "WHERE dense_key IS NULL OR dense_key": 0,                        # all pointers present
            "COUNT(*) FROM sweep_results": 15,
        },
        row_sets={
            "FROM manifest GROUP BY status": [("done", 9)],
            "FROM manifest GROUP BY tier": [(1, 2), (2, 3), (3, 2), (4, 2)],
            "FROM attention_graph_meta GROUP BY tier": [(2, 253), (3, 253)],
            "COUNT(DISTINCT e.head_idx)": [(2, 4), (3, 4)],
            "AVG(d.density_head0)": [(2, 0.909, 2.30, 10.0), (3, 0.43, 2.35, 4.83)],
            "FROM sweep_results GROUP BY tier": [(1, 4), (2, 5), (3, 4), (4, 2)],
        },
    )


def _run(check, port):
    r = check.run(port)
    print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.name}: {r.detail}")
    return r


def test_all_pass_on_healthy_db():
    port = _healthy_port()
    for check in [ManifestCompletedCheck(), AllTiersRanCheck(),
                  SweepResultsRecordedCheck(), InstrumentedTiersHaveMetaCheck(),
                  EdgesLinkToMetaCheck(), DailyStatisticsSchemaCheck(),
                  DailyStatisticsPopulatedCheck(), DenseKeyPresentCheck(),
                  AttentionStatisticsNonZeroCheck()]:
        assert _run(check, port).passed, f"{check.name} should pass on healthy db"


def test_catches_missing_tier3_instrumentation():
    """THE regression test: tier 2 has meta rows, tier 3 has none.
    This is exactly what silently happened before the schema fix."""
    port = _healthy_port()
    port._row_sets["FROM attention_graph_meta GROUP BY tier"] = [(2, 381)]  # tier 3 absent
    result = _run(InstrumentedTiersHaveMetaCheck(), port)
    assert not result.passed, "must FAIL when tier 3 wrote no meta rows"
    assert "3" in result.detail


def test_catches_all_zero_attention_stats():
    """THE second regression test: tier 2 rows exist and are non-NULL but all
    ZERO, exactly what the attention-weights-not-returned bug produced."""
    port = _healthy_port()
    port._row_sets["AVG(d.density_head0)"] = [(2, 0.0, 0.0, 0.0), (3, 0.43, 2.35, 4.83)]
    result = _run(AttentionStatisticsNonZeroCheck(), port)
    assert not result.passed, "must FAIL when tier 2 attention stats are all zero"
    assert "2" in result.detail


def test_catches_orphan_edges():
    port = _healthy_port()
    port._scalars["LEFT JOIN attention_graph_meta"] = 42  # orphans exist
    result = _run(EdgesLinkToMetaCheck(), port)
    assert not result.passed


def test_catches_missing_head():
    port = _healthy_port()
    port._row_sets["COUNT(DISTINCT e.head_idx)"] = [(2, 4), (3, 3)]  # tier 3 short a head
    result = _run(EdgesLinkToMetaCheck(), port)
    assert not result.passed


def test_catches_stats_row_mismatch():
    port = _healthy_port()
    port._scalars["COUNT(*) FROM daily_statistics"] = 400  # fewer than 506 meta
    result = _run(DailyStatisticsPopulatedCheck(), port)
    assert not result.passed


def test_catches_all_null_stats():
    port = _healthy_port()
    port._scalars["COUNT(*) FROM daily_statistics WHERE"] = 12  # all-NULL rows
    result = _run(DailyStatisticsPopulatedCheck(), port)
    assert not result.passed


def test_catches_failed_jobs():
    port = _healthy_port()
    port._row_sets["FROM manifest GROUP BY status"] = [("done", 7), ("failed", 2)]
    result = _run(ManifestCompletedCheck(), port)
    assert not result.passed


def test_catches_missing_tier():
    port = _healthy_port()
    port._row_sets["FROM manifest GROUP BY tier"] = [(1, 2), (2, 3), (3, 2)]  # tier 4 gone
    result = _run(AllTiersRanCheck(), port)
    assert not result.passed


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        print(f"\n{t.__name__}:")
        try:
            t()
            print("  OK")
        except AssertionError as e:
            print(f"  ASSERTION FAILED: {e}")
            failed += 1
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
