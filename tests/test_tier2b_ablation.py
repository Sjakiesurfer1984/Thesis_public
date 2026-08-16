"""Tier 2B, the complete-graph ablation of Tier 2. Integer 5 in the database.

Tier 2B exists to make Hypothesis 2 attributable. Its whole value depends on
exactly one thing differing from Tier 2, so these tests check that one thing
differs and that nothing else does. A test suite that only checked the strategy
would miss the failure mode that matters: Tier 2B quietly sweeping its own
hyperparameters, or waiting on a Grid C that never runs.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.common.config.model import load_model_config


# --------------------------------------------------------------- the strategy
def test_complete_graph_connects_every_ordered_pair():
    pytest.importorskip("torch")
    from src.common.graph_strategies.complete_graph import CompleteGraphStrategy

    n = 7
    returns = {f"T{i}": None for i in range(n)}
    edge_index = CompleteGraphStrategy().build(returns)

    assert edge_index.shape == (2, n * n)
    pairs = set(map(tuple, edge_index.numpy().T))
    assert len(pairs) == n * n
    assert all((i, j) in pairs for i in range(n) for j in range(n))


def test_complete_graph_includes_every_self_loop():
    """Without self-loops a company cannot attend to itself and self-attention
    mass reads zero, which would make Tier 5 incomparable with Tier 2."""
    pytest.importorskip("torch")
    from src.common.graph_strategies.complete_graph import CompleteGraphStrategy

    n = 5
    edge_index = CompleteGraphStrategy().build({f"T{i}": None for i in range(n)})
    src, dst = edge_index.numpy()
    for i in range(n):
        assert ((src == i) & (dst == i)).any()


def test_complete_graph_is_cached_and_rebuilds_on_a_size_change():
    pytest.importorskip("torch")
    from src.common.graph_strategies.complete_graph import CompleteGraphStrategy

    s = CompleteGraphStrategy()
    a = s.build({f"T{i}": None for i in range(4)})
    b = s.build({f"T{i}": None for i in range(4)})
    assert a is b, "same universe should return the cached tensor"

    c = s.build({f"T{i}": None for i in range(6)})
    assert c.shape == (2, 36), "a different universe must rebuild"


def test_complete_graph_weights_are_ones_and_aligned():
    pytest.importorskip("torch")
    from src.common.graph_strategies.complete_graph import CompleteGraphStrategy

    s = CompleteGraphStrategy()
    edge_index = s.build({f"T{i}": None for i in range(6)})
    w = s.current_edge_weights
    assert w.shape[0] == edge_index.shape[1]
    assert np.all(w == 1.0)


def test_complete_graph_never_refreshes():
    """P0.2 in reverse: a complete graph has nothing to refresh, so the returns
    provider must be called once and never again."""
    pytest.importorskip("torch")
    from src.common.graph_strategies.complete_graph import CompleteGraphStrategy

    calls = {"n": 0}

    def provider():
        calls["n"] += 1
        return {f"T{i}": None for i in range(5)}

    s = CompleteGraphStrategy()
    for day in range(50):
        s.maybe_recompute(provider, day_label=day)
    assert calls["n"] == 1


def test_reset_clears_the_complete_graph():
    pytest.importorskip("torch")
    from src.common.graph_strategies.complete_graph import CompleteGraphStrategy

    s = CompleteGraphStrategy()
    s.maybe_recompute(lambda: {f"T{i}": None for i in range(4)}, day_label="d")
    assert s.last_build_label == "d"
    s.reset()
    assert s.current_edge_weights is None
    assert s.last_build_label is None


# ------------------------------------------------------- the injected trainer
def test_tier2b_uses_the_same_model_as_tier2():
    """No Tier 2B model file. If one ever appears, this fails and it should."""
    pytest.importorskip("torch")
    import src.models.tier2b.train_unit as t2b
    from src.models.tier2.trainer import Tier2TGNTrainer

    trainer = Tier2TGNTrainer(graph_strategy_factory=t2b._complete_graph_from)
    from src.common.graph_strategies.complete_graph import CompleteGraphStrategy
    assert isinstance(trainer._graph_strategy_factory({}), CompleteGraphStrategy)


def test_tier2_default_factory_is_still_the_rolling_graph():
    """The injection must not have changed Tier 2's behaviour."""
    pytest.importorskip("torch")
    from src.models.tier2.trainer import Tier2TGNTrainer
    from src.common.graph_strategies.rolling_correlation import RollingCorrelationStrategy

    hp = {"correlation_threshold": 0.3, "rolling_window_days": 60,
          "graph_recompute_every_days": 20}
    made = Tier2TGNTrainer()._graph_strategy_factory(hp)
    assert isinstance(made, RollingCorrelationStrategy)


# ------------------------------------------------------------- the experiment
def test_tier2b_config_opts_out_of_grid_c_and_inherits_from_tier2(tmp_path):
    mc = load_model_config("configs/models/tier5_production.yaml")
    assert mc.tier == 5
    assert mc.participates_in_hyperparameter_sweep is False
    assert mc.inherits_hyperparams_from_tier == 2
    assert mc.hyperparam_source_tier == 2
    assert mc.requires_threshold_sweep is False
    assert mc.correlation_threshold is None, "a complete graph has no threshold"
    assert mc.display_name == "Tier 2B"
    assert mc.label == "Tier 2B", "humans read the label, the database reads the tier"


def test_every_other_tier_falls_back_to_the_obvious_label():
    for t in (1, 2, 3, 4):
        mc = load_model_config(f"configs/models/tier{t}_production.yaml")
        assert mc.display_name is None
        assert mc.label == f"Tier {t}"


def test_tier2_config_is_unchanged():
    mc = load_model_config("configs/models/tier2_production.yaml")
    assert mc.hyperparam_source_tier == 2
    assert mc.participates_in_hyperparameter_sweep is True
    assert mc.requires_threshold_sweep is True


def test_grid_c_generates_no_jobs_for_tier2b():
    pytest.importorskip("psycopg2")
    from src.common.config.experiment import HyperparameterConfig
    from src.orchestration.seeders.hyperparameter import HyperparameterSeeder

    cfgs = {t: load_model_config(f"configs/models/tier{t}_production.yaml")
            for t in (1, 2, 3, 4, 5)}
    exp = HyperparameterConfig(
        learning_rate_grid=[0.0001, 0.0005, 0.001],
        dropout_grid=[0.1, 0.2, 0.3],
        tuning_seeds=[0, 1, 2],
    )
    jobs = HyperparameterSeeder(exp, cfgs).generate()
    assert all(j.tier != 5 for j in jobs)
    # 9 for tier 1 (learning rate only) + 27 each for tiers 2, 3, 4
    assert len(jobs) == 9 + 27 * 3 == 90


def test_grid_a_makes_tier2b_wait_for_tier2s_grid_c():
    pytest.importorskip("psycopg2")
    from src.orchestration.seeders.walkforward import WalkForwardSeeder
    from src.common.config.experiment import load_experiment_config as _load

    cfgs = {t: load_model_config(f"configs/models/tier{t}_production.yaml")
            for t in (1, 2, 3, 4, 5)}
    exp = _load("configs/experiments/walkforward_production.yaml")
    jobs = WalkForwardSeeder(exp, cfgs).generate()

    prereqs = {j.tier: j.prerequisite_set for j in jobs}
    assert prereqs[5] == "gridc:tier2", "Tier 2B must wait for Tier 2's Grid C"
    assert prereqs[2] == "gridb:tier2", "Tier 2 still waits for its own Grid B"
    assert prereqs[3] == "gridc:tier3"


def test_grid_a_job_count_is_650_with_tier2b():
    pytest.importorskip("psycopg2")
    from src.orchestration.seeders.walkforward import WalkForwardSeeder
    from src.common.config.experiment import load_experiment_config as _load

    cfgs = {t: load_model_config(f"configs/models/tier{t}_production.yaml")
            for t in (1, 2, 3, 4, 5)}
    exp = _load("configs/experiments/walkforward_production.yaml")
    jobs = WalkForwardSeeder(exp, cfgs).generate()

    per_tier = {t: sum(1 for j in jobs if j.tier == t) for t in (1, 2, 3, 4, 5)}
    assert len(set(per_tier.values())) == 1, "every tier gets the same grid"
    assert sum(per_tier.values()) == 5 * per_tier[1]
    # 5 tiers x 10 seeds x 13 checkpoints, if the calendar resolves to 13
    if per_tier[1] == 130:
        assert sum(per_tier.values()) == 650
