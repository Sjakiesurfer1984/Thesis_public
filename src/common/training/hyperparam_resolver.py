"""Resolve the effective hyperparameters for a training job.

Single responsibility
---------------------
Determine which hyperparameter values should be used for a given
training job by applying the project's precedence rules.

Priority order
--------------
1. Per-job overrides stored in the manifest (job.hyperparams).
2. Winning hyperparameters from previous optimisation stages.
3. Default values defined in model_config.

This module is the only place where this resolution logic exists.
Training units simply request the effective hyperparameters and remain
agnostic to Grid A, Grid B, Grid C, or the sweep_results database.
"""

from __future__ import annotations

import logging

from src.common.config.context import TrainContext
from src.common.training.manifest import JobRecord
from src.common.training.sweep_winners import (
    get_grid_b_winner,
    get_grid_c_winner,
)

logger = logging.getLogger(__name__)


def resolve_hyperparams(
    job: JobRecord,
    context: TrainContext,
    db_conn,
) -> dict:
    """
    Determine the effective hyperparameters for a training job.

    The returned dictionary represents the final configuration that
    should be used for model training after applying all precedence
    rules.

    Resolution strategy
    -------------------

    Hyperparameter Sweep (Grid C)
        Uses the hyperparameters defined directly in the manifest row.
        These override the default configuration.

    Threshold Sweep (Grid B)
        Retrieves the best learning rate and dropout discovered during
        Grid C, then applies the threshold value being evaluated in the
        current Grid B job.

    Walk-forward Evaluation (Grid A)
        Retrieves the winning Grid C hyperparameters.
        Tier 2 additionally retrieves the winning correlation threshold
        from Grid B.
        Any explicit manifest overrides take final precedence.
    """

    # Convenience alias for the project's default model configuration.
    mc = context.model_config

    # -----------------------------------------------------------------
    # Begin with the default configuration.
    #
    # Every training job starts from these baseline values before any
    # optimisation results or manifest overrides are applied.
    # -----------------------------------------------------------------

    # The dictionary is progressively updated as higher-priority sources
    # are encountered. Later updates intentionally overwrite earlier ones,
    # implementing the precedence chain in a simple and deterministic manner.
    effective = {
        "learning_rate": mc.learning_rate,
        "dropout": mc.dropout,
        "max_epochs": mc.max_epochs,
        "early_stopping_patience": mc.early_stopping_patience,
        "correlation_threshold": mc.correlation_threshold,
        "rolling_window_days": mc.rolling_window_days,
        "graph_recompute_every_days": mc.graph_recompute_every_days,
    }

    # ================================================================
    # Grid C
    # ================================================================
    #
    # Grid C performs learning-rate and dropout optimisation.
    #
    # Since no previous optimisation stage exists, the values defined
    # directly in the manifest are considered authoritative.
    if job.job_type == "hyperparam_sweep":
        # Manifest values override defaults.
        effective.update(job.hyperparams)

        return effective

    # ================================================================
    # Grid B
    # ================================================================
    #
    # Grid B assumes that Grid C has already identified the optimal
    # learning rate and dropout.
    #
    # Each Grid B job then evaluates a different correlation threshold.
    if job.job_type == "threshold_sweep":
        # Retrieve the winning Grid C hyperparameters.
        gridc_winner = get_grid_c_winner(
            db_conn,
            tier=job.tier,
        )

        # Winning LR and dropout override defaults.
        effective.update(gridc_winner)

        # Apply the threshold being tested by this particular job.
        #
        # This overrides the default threshold contained in model_config.
        effective.update(job.hyperparams)

        return effective

    # ================================================================
    # Grid A
    # ================================================================
    #
    # Grid A performs the final walk-forward evaluation using the best
    # hyperparameters discovered by the earlier optimisation stages.
    if job.job_type == "walkforward":
        # Always inherit the best learning rate and dropout found during
        # Grid C.
        # Which tier's Grid C winner applies is declared in the config. It is
        # the tier's own by default, and another tier's for an ablation that
        # must hold hyperparameters fixed against its reference.
        gridc_winner = get_grid_c_winner(
            db_conn,
            tier=mc.hyperparam_source_tier,
        )

        effective.update(gridc_winner)

        # A tier that requires a threshold sweep also inherits the best
        # correlation threshold found during Grid B. Declared per-tier in the
        # config (requires_threshold_sweep), not a hardcoded tier check.
        if mc.requires_threshold_sweep:
            gridb_winner = get_grid_b_winner(db_conn)

            effective.update(gridb_winner)

        # Allow explicit per-job overrides for completeness.
        #
        # Although uncommon, this makes the resolution logic completely
        # deterministic and gives manifest entries the highest priority.
        effective.update(job.hyperparams)

        return effective

    # Any other job type indicates a programming error.
    raise ValueError(f"unknown job_type: {job.job_type}")










