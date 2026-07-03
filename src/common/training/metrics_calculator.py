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
        max_error = float(np.max(np.abs(errors)))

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
            "r_squared": r2,
            "mape_pct": mape,
            "max_abs_error": max_error,
        }










