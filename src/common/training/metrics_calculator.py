"""MetricsCalculator: pure function from predictions to metrics dict.

Single responsibility
---------------------
Compute per-job evaluation metrics from a completed run's validation
predictions and write them into the metrics record. This runs ONCE per
job (orchestrator step 8, after the epoch loop), never inside the
forward/backward pass, so it has no effect on training or GPU utilisation.

The metric set is split into two blocks that must NEVER be conflated:

  THESIS metric computed here  (Section 3.5):
      mae   - primary, matches the MAE training loss, and the value used
              for sweep-winner selection.
      The other thesis metrics, Directional Accuracy (primary) and RMSPE
      (supplementary), are evaluation metrics computed in the SEPARATE
      analysis project over the saved predictions, not in this repo.

  Internal diagnostics  (NOT thesis-reported; kept because compare_runs.py
                         and the W&B monitor read them). RMSE is a
                         diagnostic here, not a reported thesis metric:
      rmse, r_squared, mape_pct, max_abs_error

  FUTURE PhD bolt-ons  (NOT part of the master's thesis, NOT part of
                        H1/H2/H3; inert scaffolding for later volatility
                        research). Each is an independent, read-only
                        function of the same (pred, target) arrays. They do
                        not change mae/rmse, do not touch predictions, do
                        not affect training, and do not alter H1/H2/H3:
      medae, mae_trimmed_p999, qlike

QLIKE divides by the prediction and takes a log, so it requires strictly
positive predictions. That is guaranteed by the softplus output heads
(Workstream A). This is the only dependency between the two workstreams and
it is one-directional: softplus enables QLIKE; QLIKE does not affect
softplus or any thesis number.

The class performs no model training, file IO, database operations, or
other side effects.
"""

from __future__ import annotations

import numpy as np

from src.common.config.context import TrainContext
from src.common.training.early_stopping import EarlyStopping
from src.common.training.manifest import JobRecord
from src.common.training.train_data import TrainValData


class MetricsCalculator:
    """Computes the complete metrics dictionary for a training run."""

    def compute(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        job: JobRecord,
        context: TrainContext,
        data: TrainValData,
        stopper: EarlyStopping,
        epochs_run: int,
        hp: dict,
    ) -> dict:
        """Compute evaluation metrics for a completed training run.

        Returns a dict of experiment metadata plus the metric blocks
        described in the module docstring.
        """

        # -------------------------------------------------------------
        # Drop any non-finite pairs (NaN in either array). On clean
        # production data this is a no-op, so the thesis MAE/RMSE are
        # unchanged; it only guards against a stray NaN poisoning a
        # reduction. This is masking, NOT winsorisation: no real
        # magnitude is clipped, so the extreme 2020 target events are
        # retained in full.
        # -------------------------------------------------------------
        p = np.asarray(preds, dtype=np.float64).ravel()
        t = np.asarray(targets, dtype=np.float64).ravel()
        mask = ~np.isnan(p) & ~np.isnan(t)
        p, t = p[mask], t[mask]

        errors = p - t
        abs_errors = np.abs(errors)

        # =============================================================
        # THESIS METRIC computed in THIS repo  (Section 3.5)
        # =============================================================
        # MAE: primary thesis metric, matches the MAE training loss, and
        # the value used for sweep-winner selection.
        #
        # The other thesis metrics, Directional Accuracy (primary) and
        # RMSPE (supplementary), are EVALUATION metrics and are computed
        # in the SEPARATE analysis project over the saved predictions.npz,
        # not here. This training repo only needs MAE.
        mae = float(np.mean(abs_errors))

        thesis_metrics = {
            "mae": mae,
        }

        # =============================================================
        # INTERNAL DIAGNOSTICS  (NOT thesis-reported; kept only because
        # compare_runs.py and the W&B monitor read them). RMSE lives here,
        # it is not a reported thesis metric.
        # =============================================================
        rmse = float(np.sqrt(np.mean(errors**2)))
        ss_res = float(np.sum(errors**2))
        ss_tot = float(np.sum((t - t.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        mape = float(np.mean(abs_errors / np.clip(np.abs(t), 1e-8, None))) * 100.0
        max_error = float(np.max(abs_errors)) if abs_errors.size else float("nan")

        diagnostics = {
            "rmse": rmse,
            "r_squared": r2,
            "mape_pct": mape,
            "max_abs_error": max_error,
        }

        # =============================================================
        # FUTURE PhD BOLT-ONS  (NOT reported in the master's thesis,
        # NOT part of H1/H2/H3; inert scaffolding for later research)
        # =============================================================
        phd_metrics = self._phd_bolt_ons(p, t, abs_errors)

        # -------------------------------------------------------------
        # Assemble the record. The three metric blocks are merged as
        # separate steps so it is unambiguous in code review which
        # numbers are master's-thesis results and which are PhD
        # scaffolding.
        # -------------------------------------------------------------
        record = {
            # Experiment identifiers.
            "tier": job.tier,
            "seed": job.seed,
            "checkpoint_idx": job.checkpoint_idx,
            "job_type": job.job_type,
            # Hyperparameters.
            "hyperparams": job.hyperparams,
            "resolved_hyperparams": hp,
            # STATIC model-config fields overlaid with the RESOLVED
            # hyperparameters actually used, so a swept learning rate or
            # dropout is reported correctly rather than the config default.
            "model_hyperparams_used": {**vars(context.model_config), **hp},
            # Dataset information.
            "num_train_days": len(data.train_days),
            "num_val_days": len(data.val_days),
            "num_tickers": len(data.tickers),
            # Training information.
            "best_val_mae": stopper.best_val_mae,
            "epochs_run": epochs_run,
        }
        record.update(thesis_metrics)   # mae                            (THESIS)
        record.update(diagnostics)      # rmse, r_squared, mape_pct, max_abs_error
        record.update(phd_metrics)      # medae, mae_trimmed_p999, qlike (PhD)
        return record

    @staticmethod
    def _phd_bolt_ons(p: np.ndarray, t: np.ndarray, abs_errors: np.ndarray) -> dict:
        """FUTURE PhD ONLY. Robust / volatility-standard metrics.

        Read-only functions of the same (pred, target) arrays. Never
        referenced by training, sweep selection, or the H1/H2/H3 tests.
        Safe to compute on already-saved predictions with no rerun.
        """
        if abs_errors.size == 0:
            return {"medae": float("nan"),
                    "mae_trimmed_p999": float("nan"),
                    "qlike": float("nan")}

        # MedAE: robust twin of MAE.
        medae = float(np.median(abs_errors))

        # Trimmed MAE at the 99.9th percentile of absolute error.
        mae_trimmed_p999 = float(
            np.mean(abs_errors[abs_errors <= np.quantile(abs_errors, 0.999)])
        )

        # QLIKE (Patton 2011), variance-based. Predictions floored at 1e-8
        # so the division and log are defined; with softplus heads the
        # floor should never bind. Targets are realised vol (> 0), squared
        # to variances. No winsorisation of the target.
        vp = np.clip(p, 1e-8, None) ** 2
        vt = t ** 2
        ratio = vt / vp
        qlike = float(np.mean(ratio - np.log(ratio) - 1.0))

        return {
            "medae": medae,
            "mae_trimmed_p999": mae_trimmed_p999,
            "qlike": qlike,
        }
