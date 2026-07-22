"""MetricsCalculator: pure function from predictions to metrics dict.

Single responsibility
---------------------
Compute evaluation metrics from model predictions.

Given predictions, targets, and experiment metadata, this class returns
a dictionary containing all metrics and metadata required for reporting
and downstream analysis.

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
        """
        Compute evaluation metrics for a completed training run.

        Parameters
        ----------
        preds
            Model predictions for the validation set.

        targets
            Ground-truth validation values.

        job
            Manifest record describing the experiment.

        context
            Global training configuration.

        data
            Training and validation dataset metadata.

        stopper
            Early stopping tracker containing the best validation MAE.

        epochs_run
            Number of training epochs actually executed.

        hp
            Fully resolved hyperparameters used during training.

        Returns
        -------
        dict
            Dictionary containing evaluation metrics together with
            experiment metadata.
        """

        # -------------------------------------------------------------
        # Compute prediction errors.
        #
        # Positive values indicate over-prediction, while negative
        # values indicate under-prediction.
        # -------------------------------------------------------------
        # -------------------------------------------------------------
        # NaN / non-finite masking.
        #
        # Keep only entries that are finite in BOTH preds and targets.
        # Genuine extreme values (the 2020 crash observations) are finite
        # and are retained in full: this is masking, not winsorising.
        # Every metric below is computed from the SAME masked arrays so
        # they stay mutually consistent.
        # -------------------------------------------------------------
        preds = np.asarray(preds, dtype=np.float64).ravel()
        targets = np.asarray(targets, dtype=np.float64).ravel()
        valid = np.isfinite(preds) & np.isfinite(targets)
        preds = preds[valid]
        targets = targets[valid]

        errors = preds - targets

        # -------------------------------------------------------------
        # Mean Absolute Error (MAE)
        #
        # Average absolute prediction error. This is the primary
        # optimisation metric used throughout the thesis.
        # -------------------------------------------------------------
        mae = float(np.mean(np.abs(errors)))

        # -------------------------------------------------------------
        # Root Mean Squared Error (RMSE)
        #
        # Similar to MAE but penalises larger errors more heavily due
        # to the squared term.
        # -------------------------------------------------------------
        rmse = float(np.sqrt(np.mean(errors**2)))

        # -------------------------------------------------------------
        # Median Absolute Error (MedAE)
        #
        # Median of the absolute errors. Unlike MAE and RMSE it is not
        # dragged by the fat tail, so it reports typical-day accuracy
        # while the crash days stay in the data untouched.
        # -------------------------------------------------------------
        medae = float(np.median(np.abs(errors)))

        # -------------------------------------------------------------
        # Coefficient of Determination (R²)
        #
        # Compares prediction error against simply predicting the mean
        # of the target values.
        # -------------------------------------------------------------
        ss_res = float(np.sum(errors**2))
        ss_tot = float(np.sum((targets - targets.mean()) ** 2))

        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        # -------------------------------------------------------------
        # Mean Absolute Percentage Error (MAPE)
        #
        # np.clip() prevents division by zero for targets that are
        # extremely close to zero.
        # -------------------------------------------------------------
        mape = (
            float(np.mean(np.abs(errors) / np.clip(np.abs(targets), 1e-8, None)))
            * 100.0
        )

        # -------------------------------------------------------------
        # Maximum Absolute Error
        #
        # Worst prediction error observed in the validation set.
        # -------------------------------------------------------------
        max_error = float(np.max(np.abs(errors))) if errors.size else float("nan")

        # -------------------------------------------------------------
        # QLIKE (variance-based), the standard volatility-forecast loss.
        #
        # Predictions and targets are volatility, so both are squared to
        # variances. Patton (2011) normalised form:
        #     r - log(r) - 1,   r = var_true / var_pred
        # which is non-negative, zero at a perfect forecast, and
        # penalises under-prediction of variance more heavily than over-
        # prediction. Both variances are floored at eps so a zero
        # forecast cannot cause a divide-by-zero or log(0); with softplus
        # on the heads this floor should almost never bind.
        # -------------------------------------------------------------
        eps = 1e-12
        var_pred = np.maximum(preds**2, eps)
        var_true = np.maximum(targets**2, eps)
        ratio = var_true / var_pred
        qlike = float(np.mean(ratio - np.log(ratio) - 1.0))

        # -------------------------------------------------------------
        # Return the complete metrics record.
        #
        # In addition to evaluation metrics, the dictionary includes
        # experiment metadata required for reproducibility and later
        # analysis.
        # -------------------------------------------------------------
        return {
            # Experiment identifiers.
            "tier": job.tier,
            "seed": job.seed,
            "checkpoint_idx": job.checkpoint_idx,
            "job_type": job.job_type,
            # Hyperparameters.
            "hyperparams": job.hyperparams,
            "resolved_hyperparams": hp,
            "model_hyperparams_used": vars(context.model_config),
            # Dataset information.
            "num_train_days": len(data.train_days),
            "num_val_days": len(data.val_days),
            "num_tickers": len(data.tickers),
            # Training information.
            "best_val_mae": stopper.best_val_mae,
            "epochs_run": epochs_run,
            # Evaluation metrics.
            "mae": mae,
            "rmse": rmse,
            "medae": medae,
            "qlike": qlike,
            "r_squared": r2,
            "mape_pct": mape,
            "max_abs_error": max_error,
        }










