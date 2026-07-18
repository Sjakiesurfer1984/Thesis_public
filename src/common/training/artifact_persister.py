"""ArtifactPersister: Composite and Factory for checkpoint persistence.

Two classes:

CheckpointBundle (Composite)
    Holds a list of ArtifactWriter instances and calls each one in
    sequence when save_all() is called. The bundle knows nothing about
    what any individual writer does; it only knows how to iterate.

ArtifactPersister (thin orchestrator)
    The public entry point called by the training orchestrator.
    Constructs the base bundle (writers common to all four tiers:
    metadata, training curve, metrics, model, predictions) and calls
    save_all(). Tier-specific writers (attention.npz, memory.npz,
    graph.npz) are added via the post_hook mechanism in each
    TierTrainer so that InstrumentedWriter stays responsible for
    the instrumented tensors it already captures.

All artifacts for one checkpoint land under a single path prefix:

    tier{N}/seed{S}/checkpoint{C}/metadata.json
    tier{N}/seed{S}/checkpoint{C}/training_curve.json
    tier{N}/seed{S}/checkpoint{C}/metrics.json
    tier{N}/seed{S}/checkpoint{C}/model.pt
    tier{N}/seed{S}/checkpoint{C}/predictions.npz
    tier{N}/seed{S}/checkpoint{C}/attention.npz   (Tier 3, via post_hook)
    tier{N}/seed{S}/checkpoint{C}/memory.npz      (Tiers 2/3, via post_hook)
    tier{N}/seed{S}/checkpoint{C}/graph.npz       (Tier 2, via post_hook)

This unified prefix makes every checkpoint self-contained: download
one folder and you have everything needed to reproduce, analyse, or
compare that checkpoint against any other.
"""
from __future__ import annotations

import hashlib
import json
import logging

import numpy as np
import torch.nn as nn

from src.common.training.artifact_writers import (
    ArtifactWriter,
    MetadataWriter,
    MetricsWriter,
    ModelCheckpointWriter,
    PredictionWriter,
    TrainingCheckpointWriter,
    TrainingCurveWriter,
)
from src.common.training.early_stopping import EarlyStopping
from src.common.training.manifest import JobRecord
from src.common.training.storage_repository import StorageRepository
from src.common.training.train_data import TrainValData

logger = logging.getLogger(__name__)


def _job_suffix(job_type: str, hyperparams: dict | None) -> str:
    """Disambiguating path segment for one job within a tier/seed/checkpoint.

    Three jobs (hyperparam_sweep, threshold_sweep, walkforward) can share the
    same tier, seed and checkpoint_idx, so job_type alone must enter the path
    or they overwrite one another. Sweep jobs additionally vary by
    hyperparameters (e.g. several LR/dropout combinations under
    hyperparam_sweep), so a short stable hash of the hyperparameters is
    appended for those, giving each combination its own path. The walkforward
    job has empty hyperparameters, so it reduces to just the job_type.
    """
    if not hyperparams:
        return job_type
    # short, stable hash of the sorted hyperparameters
    payload = json.dumps(hyperparams, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
    return f"{job_type}_{digest}"


def checkpoint_prefix(tier: int, seed: int, checkpoint_idx: int,
                      job_type: str = "walkforward",
                      hyperparams: dict | None = None) -> str:
    """Return the canonical storage path prefix for one job's checkpoint.

    Every artifact writer appends its own filename to this prefix. Having a
    single source of truth for the prefix means renaming the layout later
    requires changing exactly one line. job_type (and, for sweeps, a
    hyperparameter hash) is part of the path so that the three job types
    sharing a tier/seed/checkpoint never overwrite each other's artifacts.
    """
    return f"tier{tier}/seed{seed}/checkpoint{checkpoint_idx}/{_job_suffix(job_type, hyperparams)}"


class CheckpointBundle:
    """Composite: calls every registered ArtifactWriter in sequence.

    The bundle is immutable after construction. Callers assemble the
    correct set of writers via the factory and then call save_all()
    exactly once.
    """

    def __init__(
        self,
        writers: list[ArtifactWriter],
        prefix: str,
    ) -> None:
        self._writers = writers
        self._prefix = prefix

    def save_all(self, storage: StorageRepository) -> None:
        """Write every artifact. A failure in one writer is logged and
        re-raised so the orchestrator can mark the job failed rather
        than silently storing a partial checkpoint."""
        for writer in self._writers:
            writer.write(self._prefix, storage)


class ArtifactPersister:
    """Builds and saves the base artifact bundle for any tier.

    Tier-specific artifacts (attention, memory, graph) are written by
    the respective TierTrainer.post_hook via InstrumentedWriter, which
    uses the same checkpoint_prefix() function to ensure they land in
    the same directory.
    """

    def save(
        self,
        job: JobRecord,
        metrics: dict,
        model: nn.Module,
        preds: np.ndarray,
        targets: np.ndarray,
        data: TrainValData,
        training_curve: list[dict],
        stopper: EarlyStopping,
        hp: dict,
        optimizer,
        epochs_completed: int,
        storage: StorageRepository,
        scheduler=None,
        grad_scaler=None,
    ) -> None:
        """Persist the base artifacts common to all four tiers.

        Parameters
        ----------
        job
            Manifest record identifying this run.
        metrics
            Evaluation metrics dict from MetricsCalculator.
        model
            Best-epoch model (after stopper.restore_best() has been called).
        preds
            Flattened predictions from trainer.predict().
        targets
            Corresponding ground-truth values.
        data
            Training/validation split metadata.
        training_curve
            List of {"epoch": int, "train_mae": float, "val_mae": float}
            dicts, one per epoch run by the training loop.
        stopper
            Fitted EarlyStopping tracker (provides best_epoch, best_val_mae).
        hp
            Fully resolved hyperparameters for this run.
        optimizer
            The optimiser instance used to train this checkpoint. Its state
            (Adam momentum and second moment buffers, per-parameter step
            counters) is saved to training_checkpoint.pt as a versioned
            research artifact. Not needed for inference and not touched
            by model.pt.
        epochs_completed
            Number of epochs actually run (including any epochs after the
            best epoch during patience countdown). Recorded in the
            training checkpoint for reproducibility.
        storage
            Storage backend.
        scheduler
            Optional LR scheduler. Included in training_checkpoint.pt
            only if provided. Currently unused; here so introducing a
            scheduler later does not require touching this signature.
        grad_scaler
            Optional AMP GradScaler. Same reasoning as scheduler.
        """
        prefix = checkpoint_prefix(job.tier, job.seed, job.checkpoint_idx, job.job_type, job.hyperparams)

        writers: list[ArtifactWriter] = [
            MetadataWriter(job=job, hp=hp, data=data),
            TrainingCurveWriter(
                epochs=training_curve,
                stopper=stopper,
                patience=int(hp.get("early_stopping_patience", 20)),
            ),
            MetricsWriter(metrics=metrics),
            ModelCheckpointWriter(model=model),
            TrainingCheckpointWriter(
                model=model,
                optimizer=optimizer,
                stopper=stopper,
                epochs_completed=epochs_completed,
                hyperparameters=hp,
                scheduler=scheduler,
                grad_scaler=grad_scaler,
            ),
            PredictionWriter(preds=preds, targets=targets, data=data),
        ]

        bundle = CheckpointBundle(writers=writers, prefix=prefix)
        bundle.save_all(storage)

        logger.info(
            "[tier%d] seed=%d checkpoint=%d: 6 artifacts saved to %s/",
            job.tier, job.seed, job.checkpoint_idx, prefix,
        )






