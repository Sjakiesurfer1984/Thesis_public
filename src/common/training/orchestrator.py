"""run_training: the single orchestration function for all four tiers.

Single responsibility
---------------------
Coordinate all components involved in a training run.

This module contains no machine learning logic, tier-specific behaviour,
storage implementation, or monitoring implementation. It simply executes
the training pipeline in the correct order.

Pipeline
--------
1. Resolve effective hyperparameters.
2. Initialise experiment monitoring.
3. Load and split the dataset.
4. Build the model and optimiser.
5. Execute the training loop.
6. Restore the best-performing model.
7. Generate validation predictions.
8. Compute evaluation metrics.
9. Record sweep results.
10. Persist all artifacts.
11. Finish experiment monitoring.
12. Execute any tier-specific post-processing.

All tier-specific behaviour is delegated to the TierTrainer. Cross-cutting
concerns such as persistence, metrics, early stopping, monitoring and data
loading are delegated to dedicated single-responsibility classes.
"""

from __future__ import annotations

import functools
import logging

import numpy as np
import psycopg2
import torch

from src.common.config.context import TrainContext
from src.common.training.artifact_persister import ArtifactPersister
from src.common.training.early_stopping import EarlyStopping
from src.common.training.hyperparam_resolver import resolve_hyperparams
from src.common.training.manifest import JobRecord
from src.common.training.metrics_calculator import MetricsCalculator
from src.common.training.storage_repository import StorageRepository
from src.common.training.sweep_result_writer import SweepResultWriter
from src.common.training.tier_trainer import TierTrainer
from src.common.training.train_data import DataModule
from src.common.training.wandb_monitor import WandbMonitor

logger = logging.getLogger(__name__)


def run_training(
    job: JobRecord,
    storage: StorageRepository,
    context: TrainContext,
    trainer: TierTrainer,
) -> None:
    """
    Execute a complete training job.

    This function acts as the orchestration layer for the training
    pipeline. It knows the sequence of operations but delegates every
    individual task to specialised components.

    Parameters (WHERE EACH COMES FROM)
    ----------
    job
        Manifest entry describing the experiment (tier, job_type, seed,
        checkpoint, hyperparams). Comes from: JobRunner claimed it from the
        Postgres manifest (SELECT ... FOR UPDATE SKIP LOCKED) and passed it
        into the tier's train_fn, which calls this.

    storage
        Repository used to persist checkpoints, metrics and predictions.
        Comes from: the TierHandler for this tier (built in
        ExperimentRunner.run()); it is this tier's blob bucket behind the
        StorageRepository interface (MinIO locally, Azure Blob in cloud).

    context
        Global training configuration (device cpu/cuda, db DSN, universe).
        Comes from: TrainContext assembled in ExperimentRunner from the
        injected InfrastructureConfig; captured into the train_fn closure.

    trainer
        Tier-specific training implementation (the concrete TierTrainer:
        Tier1GCNTrainer / Tier2TGNTrainer / Tier3LatentTGNTrainer /
        Tier4TransformerTrainer). Comes from: TierRegistry.build_train_fn_for(),
        which used the builder each tier self-registered at import
        (tier{N}/train_unit.py). This is the ONLY tier-specific object here;
        everything else in run_training is tier-agnostic. This function calls
        trainer.build / train_epoch / validate / predict / post_hook and never
        knows which tier it is.
    """

    # ================================================================
    # 1. Resolve effective hyperparameters
    # ================================================================
    #
    # Hyperparameters may originate from:
    #
    #   • model defaults
    #   • Grid C winners
    #   • Grid B winners
    #   • per-job manifest overrides
    #
    # The resolver applies the project's precedence rules and returns
    # the final configuration used for training.
    conn = psycopg2.connect(context.db_dsn)

    try:
        hp = resolve_hyperparams(job, context, conn)

    finally:
        conn.close()

    # ================================================================
    # Set random seeds
    # ================================================================
    #
    # Initialising NumPy and PyTorch with the same seed ensures
    # reproducible experiments.
    torch.manual_seed(job.seed)
    np.random.seed(job.seed)

    logger.info(
        "[tier%d] seed=%d checkpoint=%d job_type=%s starting",
        job.tier,
        job.seed,
        job.checkpoint_idx,
        job.job_type,
    )

    # ================================================================
    # 2. Initialise experiment monitoring
    # ================================================================
    #
    # Starts a new Weights & Biases run that will record training
    # progress and final evaluation metrics.
    monitor = WandbMonitor(job, hp)

    # ================================================================
    # 3. Load training and validation data
    # ================================================================
    #
    # DataModule performs all dataset loading and splitting according
    # to the project's locked experimental schedule.
    #
    # Grid C/B use the tuning split.
    # Grid A uses the expanding walk-forward schedule.
    data = DataModule(
        context.data_source,
        job.seed,
    ).load(
        job_type=job.job_type,
        checkpoint_idx=job.checkpoint_idx or 0,
        schedule=context.schedule,
    )

    logger.info(
        "[tier%d] %d train days, %d val days, %d tickers",
        job.tier,
        len(data.train_days),
        len(data.val_days),
        len(data.tickers),
    )

    # ================================================================
    # Resolve the compute device (GPU/CPU)
    # ================================================================
    #
    # context.device is "cuda" in production and "cpu" locally. Fall back
    # to cpu if cuda was requested but is not actually visible, so a
    # misconfigured host degrades to a slow-but-correct run rather than
    # crashing. The chosen device is:
    #   1. stamped onto `data` so day_tensor() creates every batch there;
    #   2. applied to the model below via model.to(device).
    # Every tier's model uses `features.device` internally, so once the
    # input batch and the model are on the GPU, all intermediate tensors
    # follow automatically -- no per-trainer device code is needed.
    cuda_requested = str(context.device).startswith("cuda")
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if (cuda_requested and cuda_available) else "cpu")
    if cuda_requested and not cuda_available:
        logger.warning(
            "[tier%d] device=cuda requested but torch.cuda.is_available()=False; "
            "falling back to CPU. Training will be slow. Check the container was "
            "started with --gpus all on a GPU host.",
            job.tier,
        )
    logger.info(
        "[tier%d] training on device=%s (cuda_available=%s, cuda_requested=%s)",
        job.tier,
        device,
        cuda_available,
        cuda_requested,
    )
    data.device = str(device)

    # ================================================================
    # 4. Build the model
    # ================================================================
    #
    # Architecture construction is delegated to the TierTrainer,
    # allowing each tier to define its own implementation.
    model, optimizer = trainer.build(hp, data)
    model = model.to(device)

    # ================================================================
    # 5. Execute the training loop
    # ================================================================
    #
    # Each epoch consists of:
    #
    #   1. Training
    #   2. Validation
    #   3. Logging
    #   4. Early stopping check
    #
    # The loop terminates either when the maximum number of epochs is
    # reached or early stopping is triggered.
    stopper = EarlyStopping(int(hp["early_stopping_patience"]))

    # Accumulate per-epoch metrics for the training curve artifact.
    # This answers "did the model converge cleanly?" without loading
    # any tensors -- reviewers can read training_curve.json in a text editor.
    training_curve: list[dict] = []

    epoch = 0

    for epoch in range(int(hp["max_epochs"])):
        train_mae = trainer.train_epoch(
            model,
            optimizer,
            data,
            epoch,
        )

        val_mae = trainer.validate(
            model,
            data,
        )

        training_curve.append({
            "epoch": epoch,
            "train_mae": round(float(train_mae), 6),
            "val_mae": round(float(val_mae), 6),
        })

        logger.info(
            "[tier%d] epoch %d, train MAE %.5f, val MAE %.5f",
            job.tier,
            epoch,
            train_mae,
            val_mae,
        )

        monitor.log_epoch(
            epoch,
            train_mae,
            val_mae,
        )

        if stopper.step(epoch, val_mae, model):
            logger.info(
                "[tier%d] early stopping at epoch %d",
                job.tier,
                epoch,
            )

            break

    # ================================================================
    # 6. Restore the best-performing model
    # ================================================================
    #
    # Early stopping stores the weights corresponding to the lowest
    # validation MAE. These weights are restored before evaluation.
    stopper.restore_best(model)

    # ================================================================
    # 7. Generate validation predictions
    # ================================================================
    #
    # Predictions are generated using the restored best model rather
    # than the final epoch.
    preds, targets = trainer.predict(
        model,
        data,
    )

    # ================================================================
    # 8. Compute evaluation metrics
    # ================================================================
    #
    # Produce the complete metrics dictionary for reporting and
    # downstream analysis.
    metrics = MetricsCalculator().compute(
        preds=preds,
        targets=targets,
        job=job,
        context=context,
        data=data,
        stopper=stopper,
        epochs_run=epoch + 1,
        hp=hp,
    )

    # ================================================================
    # 9. Record sweep result
    # ================================================================
    #
    # Grid C and Grid B store their validation MAE so subsequent
    # optimisation stages can determine the winning hyperparameters.
    #
    # For Grid A this operation is a no-op.
    SweepResultWriter(
        context.db_dsn,
    ).record(
        job,
        stopper.best_val_mae,
    )

    # Persist experiment artifacts:
    #   tier{N}/seed{S}/checkpoint{C}/metadata.json
    #   tier{N}/seed{S}/checkpoint{C}/training_curve.json
    #   tier{N}/seed{S}/checkpoint{C}/metrics.json
    #   tier{N}/seed{S}/checkpoint{C}/model.pt
    #   tier{N}/seed{S}/checkpoint{C}/training_checkpoint.pt (optimiser state,
    #     RNG state, hyperparams, schema-versioned research artifact)
    #   tier{N}/seed{S}/checkpoint{C}/predictions.npz
    # Tier-specific tensors (attention.npz, memory.npz, graph.npz) are
    # written by the TierTrainer.post_hook via InstrumentedWriter.
    ArtifactPersister().save(
        job=job,
        metrics=metrics,
        model=model,
        preds=preds,
        targets=targets,
        data=data,
        training_curve=training_curve,
        stopper=stopper,
        hp=hp,
        optimizer=optimizer,
        epochs_completed=epoch + 1,
        storage=storage,
    )

    logger.info(
        "[tier%d] seed=%d checkpoint=%d done, val MAE=%.5f RMSE=%.5f R2=%.4f",
        job.tier,
        job.seed,
        job.checkpoint_idx,
        metrics["mae"],
        metrics["rmse"],
        metrics["r_squared"],
    )

    # ================================================================
    # 11. Finish experiment monitoring
    # ================================================================
    #
    # Upload final metrics and close the W&B run.
    monitor.finish(metrics)

    # ================================================================
    # 12. Execute tier-specific post-processing
    # ================================================================
    #
    # Used by Tiers 2 and 3 for instrumentation.
    #
    # Tiers 1 and 4 implement this as a no-op.
    trainer.post_hook(
        model,
        data,
        job,
        storage,
        context,
    )


def build_train_fn(
    context: TrainContext,
    trainer: TierTrainer,
):
    """
    Create a training function with the context and trainer already bound.

    Returns
    -------
    callable
        Function with signature:

            (job, storage) -> None

        suitable for use by worker processes.
    """

    # functools.partial performs dependency injection by fixing the
    # context and trainer arguments in advance, leaving workers to
    # supply only the job and storage objects.
    return functools.partial(
        run_training,
        context=context,
        trainer=trainer,
    )










