"""Tier 2 speed fix: extract rolling-correlation returns only on the days the
graph actually rebuilds (every recompute_every=20 days), not every day.

Thesis-faithful: the graph cadence (thesis Section 3.2.4, recompute every 20
trading days) is UNCHANGED. Only the wasted daily pandas extraction on the ~19
of every 20 days that reuse the cached graph is removed. Graphs and results are
byte-for-byte identical.

Run from repo root:  python apply_tier2_speed.py
Line-ending safe, idempotent, writes nothing unless every edit matches.
"""
from __future__ import annotations
import sys

EDITS = {
    "src/common/graph_strategies/rolling_correlation.py": [
        # A: maybe_recompute takes a lazy provider instead of an eager dict
        ("    def maybe_recompute(\n"
         "        self, returns_by_ticker: dict[str, pd.Series]\n"
         "    ) -> torch.Tensor:",
         "    def maybe_recompute(self, returns_provider) -> torch.Tensor:", 1),
        # B: only call the provider (the expensive extraction) when rebuilding
        ("            return self.build(returns_by_ticker)",
         "            return self.build(returns_provider())", 1),
    ],
    "src/models/tier2/trainer.py": [
        # C: _recompute_edges accepts the provider
        ("    def _recompute_edges(self, returns, data: TrainValData):",
         "    def _recompute_edges(self, returns_provider, data: TrainValData):", 1),
        # D: pass the provider through
        ("        return self._graph_strategy.maybe_recompute(returns).to(data.device)",
         "        return self._graph_strategy.maybe_recompute(returns_provider).to(data.device)", 1),
        # E: the two per-day call sites -> defer the extraction with a lambda
        ("self._recompute_edges(self._returns_up_to(data, i), data)",
         "self._recompute_edges(lambda: self._returns_up_to(data, i), data)", 2),
        # F: the three eval call sites use a fixed dict -> wrap to match signature
        ("self._recompute_edges(last_returns, data)",
         "self._recompute_edges(lambda: last_returns, data)", 3),
    ],
}

def plan(path, edits):
    raw = open(path, "rb").read()
    ending = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    notes = []
    for old, new, n in edits:
        if new in text:
            notes.append("already applied"); continue
        c = text.count(old)
        if c != n:
            raise RuntimeError(f"{path}: expected {n} match(es), found {c} for: {old[:48]!r}. Nothing written.")
        text = text.replace(old, new)
        notes.append(f"applied ({n}x)")
    return ending, text, notes

def main():
    plans = {}
    for path, edits in EDITS.items():
        try:
            plans[path] = plan(path, edits)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"ABORT: {e}"); return 1
    for path, (ending, text, notes) in plans.items():
        open(path, "wb").write(text.replace("\n", ending).encode("utf-8"))
        print(f"  {path}: {', '.join(notes)}")
    print("DONE.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
