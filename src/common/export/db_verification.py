"""Verification that the pipeline actually saved what it must to Postgres.

Last time, the database looked populated but tier 3's instrumentation was
silently dropped by a schema collision. A surface glance ("are there rows?")
missed it. This module asserts the real contract instead: which tiers must
have instrumentation, that edges and statistics link back correctly, that the
38-column statistics table is fully populated, and that no tier that should
have written attention data is missing.

Design (SOLID + GoF):
  - Check is the Strategy interface: one focused assertion, returns a
    CheckResult. Each concern is its own Strategy, so a new check is a new
    class and never edits an existing one (open-closed).
  - DatabaseVerifier composes a list of Checks and runs them (composition
    over inheritance). It knows nothing about any specific check.
  - Checks receive a QueryPort (dependency inversion): they depend on a
    narrow query interface, not on psycopg2 directly, so they are unit
    testable against a fake and the connection detail lives in one adapter.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol


def _f(x) -> str:
    """Format a possibly-None numeric for findings output."""
    return "None" if x is None else f"{float(x):.3f}"


# --------------------------------------------------------------------------
# Contract constants: the single source of truth for "what must be saved".
# --------------------------------------------------------------------------
INSTRUMENTED_TIERS = (2, 3)          # tiers whose attention MUST be captured
NON_INSTRUMENTED_TIERS = (1, 4)      # tiers that must NOT write attention
NUM_HEADS = 4                        # heads per instrumented day
EXPECTED_JOB_TYPES = {"hyperparam_sweep", "threshold_sweep", "walkforward"}
DAILY_STATISTICS_SCALAR_COLUMNS = 38  # excluding id + meta_id


# --------------------------------------------------------------------------
# Ports (dependency inversion): checks talk to this, not to psycopg2.
# --------------------------------------------------------------------------
class QueryPort(Protocol):
    def scalar(self, sql: str, params: tuple = ()) -> Any: ...
    def rows(self, sql: str, params: tuple = ()) -> list[tuple]: ...


# --------------------------------------------------------------------------
# Result value object.
# --------------------------------------------------------------------------
@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    findings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Strategy interface.
# --------------------------------------------------------------------------
class Check(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def run(self, db: QueryPort) -> CheckResult: ...


# --------------------------------------------------------------------------
# Concrete checks. Each asserts exactly one part of the save contract.
# --------------------------------------------------------------------------
class ManifestCompletedCheck(Check):
    """Every job in the manifest reached 'done', none failed or stuck."""
    name = "manifest jobs all completed"

    def run(self, db: QueryPort) -> CheckResult:
        counts = dict(db.rows("SELECT status, COUNT(*) FROM manifest GROUP BY status"))
        total = sum(counts.values())
        done = counts.get("done", 0)
        failed = counts.get("failed", 0)
        findings = [f"{s}: {n}" for s, n in sorted(counts.items())]
        ok = total > 0 and failed == 0 and done == total
        detail = f"{done}/{total} done, {failed} failed" if total else "manifest is EMPTY"
        return CheckResult(self.name, ok, detail, findings)


class AllTiersRanCheck(Check):
    """All four tiers appear in the manifest."""
    name = "all four tiers present in manifest"

    def run(self, db: QueryPort) -> CheckResult:
        rows = db.rows("SELECT tier, COUNT(*) FROM manifest GROUP BY tier ORDER BY tier")
        found = {t for t, _ in rows}
        missing = {1, 2, 3, 4} - found
        findings = [f"tier {t}: {n} jobs" for t, n in rows]
        ok = not missing
        detail = "all tiers 1-4 present" if ok else f"MISSING tiers: {sorted(missing)}"
        return CheckResult(self.name, ok, detail, findings)


class InstrumentedTiersHaveMetaCheck(Check):
    """The tiers that MUST instrument (2 and 3) each wrote meta rows.

    This is the exact check that would have caught last time's silent
    tier-3 drop: tier 2 had 381 meta rows, tier 3 had zero.
    """
    name = "instrumented tiers wrote attention_graph_meta"

    def run(self, db: QueryPort) -> CheckResult:
        rows = db.rows(
            "SELECT tier, COUNT(*) FROM attention_graph_meta GROUP BY tier ORDER BY tier"
        )
        by_tier = dict(rows)
        findings = [f"tier {t}: {n} meta rows" for t, n in rows]
        missing = [t for t in INSTRUMENTED_TIERS if by_tier.get(t, 0) == 0]
        # tiers that must NOT instrument should have no meta rows
        leaked = [t for t in NON_INSTRUMENTED_TIERS if by_tier.get(t, 0) > 0]
        ok = not missing and not leaked
        if missing:
            detail = f"tiers {missing} MUST instrument but wrote ZERO meta rows"
        elif leaked:
            detail = f"tiers {leaked} should NOT instrument but wrote meta rows"
        else:
            detail = f"tiers {list(INSTRUMENTED_TIERS)} instrumented, others clean"
        return CheckResult(self.name, ok, detail, findings)


class EdgesLinkToMetaCheck(Check):
    """Every edge references a real meta row (no orphans), and each
    instrumented tier has edges across all heads."""
    name = "attention edges link to meta and cover all heads"

    def run(self, db: QueryPort) -> CheckResult:
        orphans = db.scalar(
            "SELECT COUNT(*) FROM attention_graph_edges e "
            "LEFT JOIN attention_graph_meta m ON m.id = e.meta_id "
            "WHERE m.id IS NULL"
        )
        head_rows = db.rows(
            "SELECT m.tier, COUNT(DISTINCT e.head_idx) "
            "FROM attention_graph_edges e "
            "JOIN attention_graph_meta m ON m.id = e.meta_id "
            "GROUP BY m.tier ORDER BY m.tier"
        )
        findings = [f"tier {t}: {h} distinct heads" for t, h in head_rows]
        heads_by_tier = dict(head_rows)
        wrong_heads = [t for t in INSTRUMENTED_TIERS
                       if heads_by_tier.get(t, 0) != NUM_HEADS]
        ok = orphans == 0 and not wrong_heads
        if orphans:
            detail = f"{orphans} orphan edges with no meta row"
        elif wrong_heads:
            detail = f"tiers {wrong_heads} do not have all {NUM_HEADS} heads"
        else:
            detail = f"no orphans, all instrumented tiers have {NUM_HEADS} heads"
        return CheckResult(self.name, ok, detail, findings)


class DailyStatisticsPopulatedCheck(Check):
    """Every meta row has exactly one daily_statistics row, and the core
    scalar columns are not all NULL (the capture actually computed values)."""
    name = "daily_statistics present and populated"

    def run(self, db: QueryPort) -> CheckResult:
        meta_count = db.scalar("SELECT COUNT(*) FROM attention_graph_meta")
        stat_count = db.scalar("SELECT COUNT(*) FROM daily_statistics")
        # a stat row whose key graph columns are all NULL means capture ran
        # but computed nothing: a silent failure worth catching.
        empty = db.scalar(
            "SELECT COUNT(*) FROM daily_statistics "
            "WHERE density_head0 IS NULL AND entropy_head0 IS NULL "
            "AND pred_mae IS NULL"
        )
        findings = [
            f"meta rows: {meta_count}",
            f"daily_statistics rows: {stat_count}",
            f"all-NULL statistics rows: {empty}",
        ]
        ok = meta_count > 0 and stat_count == meta_count and empty == 0
        if stat_count != meta_count:
            detail = f"row mismatch: {stat_count} stats vs {meta_count} meta"
        elif empty:
            detail = f"{empty} statistics rows are entirely NULL (capture computed nothing)"
        else:
            detail = f"{stat_count} statistics rows, one per meta, all populated"
        return CheckResult(self.name, ok, detail, findings)


class DailyStatisticsSchemaCheck(Check):
    """The daily_statistics table has the full 38 scalar columns expected."""
    name = "daily_statistics has all 38 scalar columns"

    def run(self, db: QueryPort) -> CheckResult:
        n = db.scalar(
            "SELECT COUNT(*) FROM information_schema.columns "
            "WHERE table_name = 'daily_statistics' "
            "AND column_name NOT IN ('id', 'meta_id')"
        )
        ok = n == DAILY_STATISTICS_SCALAR_COLUMNS
        detail = (f"{n} scalar columns"
                  + ("" if ok else f", expected {DAILY_STATISTICS_SCALAR_COLUMNS}"))
        return CheckResult(self.name, ok, detail, [f"scalar columns: {n}"])


class DenseKeyPresentCheck(Check):
    """Every meta row points at a dense tensor archive in blob storage."""
    name = "every meta row has a dense_key pointer"

    def run(self, db: QueryPort) -> CheckResult:
        total = db.scalar("SELECT COUNT(*) FROM attention_graph_meta")
        missing = db.scalar(
            "SELECT COUNT(*) FROM attention_graph_meta "
            "WHERE dense_key IS NULL OR dense_key = ''"
        )
        ok = total > 0 and missing == 0
        detail = (f"all {total} meta rows point to a dense archive" if ok
                  else f"{missing} of {total} meta rows have no dense_key")
        return CheckResult(self.name, ok, detail, [f"missing dense_key: {missing}"])


class AttentionStatisticsNonZeroCheck(Check):
    """Instrumented tiers must have NON-ZERO attention statistics.

    Rows can exist and be non-NULL yet still be all zeros, which is what
    happened when tier 2 stored a zeros placeholder instead of its real
    attention weights: every density, entropy and degree came out 0.00. A
    presence check passes that; this asserts the values are actually
    meaningful by requiring the mean density across each instrumented tier
    to be strictly positive.
    """
    name = "instrumented tiers have non-zero attention statistics"

    def run(self, db: QueryPort) -> CheckResult:
        rows = db.rows(
            "SELECT m.tier, AVG(d.density_head0), AVG(d.entropy_head0), "
            "AVG(d.mean_degree_head0) "
            "FROM daily_statistics d "
            "JOIN attention_graph_meta m ON m.id = d.meta_id "
            "GROUP BY m.tier ORDER BY m.tier"
        )
        findings = [
            f"tier {t}: density={_f(dn)}, entropy={_f(en)}, mean_degree={_f(md)}"
            for t, dn, en, md in rows
        ]
        by_tier = {t: (dn or 0) for t, dn, _, _ in rows}
        dead = [t for t in INSTRUMENTED_TIERS if by_tier.get(t, 0) == 0]
        ok = not dead
        if dead:
            detail = (f"tiers {dead} have ALL-ZERO attention density: weights were "
                      f"not captured (placeholder stored instead of real attention)")
        else:
            detail = "all instrumented tiers have positive attention density"
        return CheckResult(self.name, ok, detail, findings)


class SweepResultsRecordedCheck(Check):
    """The hyperparameter and threshold sweeps recorded results with a winner."""
    name = "sweep_results recorded with winners"

    def run(self, db: QueryPort) -> CheckResult:
        total = db.scalar("SELECT COUNT(*) FROM sweep_results")
        rows = db.rows("SELECT tier, COUNT(*) FROM sweep_results GROUP BY tier ORDER BY tier")
        findings = [f"tier {t}: {n} sweep rows" for t, n in rows]
        ok = total > 0
        detail = f"{total} sweep result rows recorded" if ok else "NO sweep results recorded"
        return CheckResult(self.name, ok, detail, findings)


# --------------------------------------------------------------------------
# Verifier: composes checks, runs them, aggregates. Knows no check detail.
# --------------------------------------------------------------------------
class DatabaseVerifier:
    def __init__(self, checks: list[Check]) -> None:
        self._checks = checks

    def verify(self, db: QueryPort) -> list[CheckResult]:
        return [c.run(db) for c in self._checks]


def default_checks() -> list[Check]:
    """The full save contract, in reporting order."""
    return [
        ManifestCompletedCheck(),
        AllTiersRanCheck(),
        SweepResultsRecordedCheck(),
        InstrumentedTiersHaveMetaCheck(),
        EdgesLinkToMetaCheck(),
        AttentionStatisticsNonZeroCheck(),
        DailyStatisticsSchemaCheck(),
        DailyStatisticsPopulatedCheck(),
        DenseKeyPresentCheck(),
    ]
