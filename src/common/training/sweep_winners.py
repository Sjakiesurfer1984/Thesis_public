"""Query the winning hyperparameters from sweep_results.

After Grid C jobs finish for a tier, Grid A and Grid B train_units for that
tier query this module to find which (learning_rate, dropout) combination had
the lowest mean validation MAE across all tuning seeds.

Winner selection rule:
  Per tier, group all hyperparam_sweep jobs by their hyperparams, average the
  val_mae across the tuning seeds (typically 3), then pick the combination with
  the lowest mean val_mae.

Averaging across seeds matters because a single seed can win by lucky
initialisation. Averaging gives the robust winner, not the fortunate one.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def get_grid_c_winner(conn, tier: int) -> dict:
    """Return the winning {learning_rate, dropout} for a tier from Grid C.

    Raises ValueError if no Grid C results exist for this tier (which means
    the prerequisite check failed somewhere; Grid A jobs should not have
    become claimable).
    """
    with conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT hyperparams->>'learning_rate' AS lr,
                   hyperparams->>'dropout' AS dropout,
                   AVG(val_mae) AS mean_val_mae,
                   COUNT(*) AS n_seeds
            FROM sweep_results
            WHERE tier = %s AND job_type = 'hyperparam_sweep'
            GROUP BY hyperparams->>'learning_rate', hyperparams->>'dropout'
            ORDER BY mean_val_mae ASC
            LIMIT 1
            """,
            (tier,),
        )
        row = cur.fetchone()
        if row is None:
            raise ValueError(
                f"no Grid C results for tier {tier}. "
                "prerequisite scheduling should have prevented this."
            )
        lr, dropout, mean_mae, n_seeds = row
        logger.info(
            "[winners] tier %d Grid C winner: lr=%s, dropout=%s "
            "(mean_val_mae=%.5f over %d seeds)",
            tier, lr, dropout, mean_mae, n_seeds,
        )
        return {"learning_rate": float(lr), "dropout": float(dropout)}


def get_grid_b_winner(conn) -> dict:
    """Return the winning {correlation_threshold} from Grid B (Tier 2 only).

    Raises ValueError if no Grid B results exist.
    """
    with conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT hyperparams->>'correlation_threshold' AS threshold,
                   AVG(val_mae) AS mean_val_mae,
                   COUNT(*) AS n_seeds
            FROM sweep_results
            WHERE tier = 2 AND job_type = 'threshold_sweep'
            GROUP BY hyperparams->>'correlation_threshold'
            ORDER BY mean_val_mae ASC
            LIMIT 1
            """,
        )
        row = cur.fetchone()
        if row is None:
            raise ValueError(
                "no Grid B results for tier 2. "
                "prerequisite scheduling should have prevented this."
            )
        threshold, mean_mae, n_seeds = row
        logger.info(
            "[winners] tier 2 Grid B winner: correlation_threshold=%s "
            "(mean_val_mae=%.5f over %d seeds)",
            threshold, mean_mae, n_seeds,
        )
        return {"correlation_threshold": float(threshold)}












