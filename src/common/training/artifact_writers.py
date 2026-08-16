"""Artifact writers: Strategy pattern for checkpoint persistence.

Each class has exactly one job: serialise one artifact and upload it.
Adding a new artifact type means adding one new class here. Nothing
else in the codebase needs to change (Open/Closed Principle).

The shared contract is ArtifactWriter (Protocol):

    write(prefix: str, storage: StorageRepository) -> None

where prefix is the path up to but not including the filename, e.g.:
    "tier3/seed5/checkpoint7"

Each writer appends its own filename:
    "tier3/seed5/checkpoint7/metadata.json"
    "tier3/seed5/checkpoint7/model.pt"
    etc.

Why a Protocol instead of an ABC: these writers are instantiated by the
factory and held in a list. A Protocol allows the factory to assemble
writers from completely different modules without any of them importing
a shared base class, keeping coupling to a minimum (Interface
Segregation Principle).
"""
from __future__ import annotations

import datetime
import io
import json
import subprocess
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn

from src.common.training.early_stopping import EarlyStopping
from src.common.training.information_set import (
    GRAPH_LOOKAHEAD_BUFFER_DAYS,
    TARGET_HORIZON_DAYS,
)
from src.common.training.manifest import JobRecord
from src.common.training.storage_repository import StorageRepository
from src.common.training.train_data import TrainValData


# ---------------------------------------------------------------------------
# Protocol (the Strategy contract)
# ---------------------------------------------------------------------------

class ArtifactWriter(Protocol):
    """Common interface for all artifact writers."""

    def write(self, prefix: str, storage: StorageRepository) -> None:
        """Serialise one artifact and upload it.

        Parameters
        ----------
        prefix
            Storage key prefix, e.g. "tier3/seed5/checkpoint7".
            Each writer appends its own filename.
        storage
            Storage backend (MinIO or Azure Blob).
        """
        ...


# ---------------------------------------------------------------------------
# Concrete writers (Strategy implementations)
# ---------------------------------------------------------------------------

def _git_hash() -> str:
    """Return the current git commit SHA, or 'unknown' if not in a git repo.

    Containers built from a pushed commit will have the git directory
    stripped. The hash is instead baked into the image at build time
    via the DOCKER_GIT_HASH build arg in the Dockerfile. If neither
    source is available, 'unknown' is returned so metadata.json still
    writes successfully rather than raising.
    """
    import os
    # Prefer build-time baked-in hash (works inside Docker containers).
    env_hash = os.environ.get("DOCKER_GIT_HASH", "")
    if env_hash:
        return env_hash
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


class MetadataWriter:
    """Writes metadata.json: everything needed to reproduce this artifact.

    This is the record that makes an artifact PhD-quality: given only
    this file plus the repo at the recorded commit, the entire training
    run can be re-executed identically.
    """

    def __init__(
        self,
        job: JobRecord,
        hp: dict,
        data: TrainValData,
    ) -> None:
        self._job = job
        self._hp = hp
        self._data = data

    def write(self, prefix: str, storage: StorageRepository) -> None:
        record = {
            # Provenance
            "git_commit": _git_hash(),
            "timestamp_utc": datetime.datetime.utcnow().isoformat(),
            # Experiment identity
            "tier": self._job.tier,
            "seed": self._job.seed,
            "checkpoint_idx": self._job.checkpoint_idx,
            "job_type": self._job.job_type,
            # Fully resolved hyperparameters (model defaults + Grid C/B winners
            # + any per-job manifest overrides applied in order of precedence).
            "hyperparams": self._hp,
            # Date boundaries for this specific checkpoint's training and
            # evaluation windows. These are the actual dates from the data
            # loader, not the locked config dates, so they reflect any
            # adjustment made by the walk-forward expanding window logic.
            "train_start": str(self._data.train_days[0].date()),
            "train_end": str(self._data.train_days[-1].date()),
            "val_start": str(self._data.val_days[0].date()),
            "val_end": str(self._data.val_days[-1].date()),
            "num_train_days": len(self._data.train_days),
            "num_val_days": len(self._data.val_days),
            # Full ticker list, in the exact column order used for predictions.
            # Without this, predictions.npz columns cannot be identified if
            # the universe changes between runs.
            "num_tickers": len(self._data.tickers),
            "tickers": self._data.tickers,
            # Information-set policy in force for this artifact. P2.2 of the
            # critical review: an artifact that does not record which temporal
            # rules produced it cannot be checked for leakage after the fact,
            # and these two constants are the whole policy.
            "target_horizon_days": TARGET_HORIZON_DAYS,
            "graph_lookahead_buffer_days": GRAPH_LOOKAHEAD_BUFFER_DAYS,
            "information_set_policy": "src/common/training/information_set.py",
        }
        storage.save(
            f"{prefix}/metadata.json",
            json.dumps(record, indent=2, default=str).encode("utf-8"),
        )


class TrainingCurveWriter:
    """Writes training_curve.json: per-epoch loss history + early stopping info.

    This is the artifact that answers "did the model converge cleanly?"
    without loading any tensors. Reviewers can read it in a text editor.
    """

    def __init__(
        self,
        epochs: list[dict],
        stopper: EarlyStopping,
        patience: int,
    ) -> None:
        """
        Parameters
        ----------
        epochs
            List of dicts, one per training epoch, each with keys
            "epoch", "train_mae", "val_mae".
        stopper
            Fitted EarlyStopping tracker.
        patience
            The patience value the stopper was configured with.
        """
        self._epochs = epochs
        self._stopper = stopper
        self._patience = patience

    def write(self, prefix: str, storage: StorageRepository) -> None:
        record = {
            "epochs": self._epochs,
            "best_epoch": self._stopper.best_epoch,
            "best_val_mae": self._stopper.best_val_mae,
            # early_stopped: whether training terminated due to patience
            # exhaustion (True) or by completing max_epochs (False).
            # A False here with best_epoch near max_epochs is a signal
            # that max_epochs may be too low for this dataset.
            "early_stopped": self._stopper.stopped,
            "total_epochs_run": len(self._epochs),
            "patience": self._patience,
        }
        storage.save(
            f"{prefix}/training_curve.json",
            json.dumps(record, indent=2).encode("utf-8"),
        )


class MetricsWriter:
    """Writes metrics.json: evaluation metrics for this checkpoint."""

    def __init__(self, metrics: dict) -> None:
        self._metrics = metrics

    def write(self, prefix: str, storage: StorageRepository) -> None:
        storage.save(
            f"{prefix}/metrics.json",
            json.dumps(self._metrics, indent=2, default=str).encode("utf-8"),
        )


class ModelCheckpointWriter:
    """Writes model.pt: the model state_dict for the best checkpoint epoch."""

    def __init__(self, model: nn.Module) -> None:
        self._model = model

    def write(self, prefix: str, storage: StorageRepository) -> None:
        buf = io.BytesIO()
        torch.save(self._model.state_dict(), buf)
        storage.save(f"{prefix}/model.pt", buf.getvalue())


# Bump whenever a field is added, removed, or its semantics change.
# Old loaders must refuse to load anything higher than they were written for.
# New loaders may load lower versions and back-fill missing fields with
# explicit sentinels rather than silently assume defaults.
TRAINING_CHECKPOINT_SCHEMA_VERSION = 1


class TrainingCheckpointWriter:
    """Writes training_checkpoint.pt: the full optimisation state.

    This is a separate file from model.pt on purpose. model.pt is a
    lightweight inference artifact (state_dict only, ~50 KB for Tier 3).
    training_checkpoint.pt is a research artifact: optimiser momentum
    and second moment buffers, RNG state, epoch counter, best epoch,
    resolved hyperparameters, framework version, schema version.

    An analysis script that only wants weights loads model.pt and skips
    the ~4x larger training checkpoint. Investigating Adam dynamics or
    reproducing a run from three years ago loads training_checkpoint.pt.
    The two artifacts do not overlap.

    Schema versioning:
        Every checkpoint carries checkpoint_schema_version. Bump the
        module-level constant whenever fields are added, removed, or
        their meaning changes. Old loaders should refuse anything with
        a higher version than they were written for; new loaders may
        load lower versions but must back-fill missing fields with
        explicit sentinels rather than silent defaults.

    Optional fields (scheduler, GradScaler, CUDA RNG) are only included
    when the corresponding feature is in use. This keeps the file free
    of None-valued placeholders that a future loader would have to
    special-case.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer,  # torch.optim.Optimizer
        stopper,   # EarlyStopping
        epochs_completed: int,
        hyperparameters: dict,
        scheduler=None,     # torch.optim.lr_scheduler._LRScheduler | None
        grad_scaler=None,   # torch.cuda.amp.GradScaler | None
    ) -> None:
        self._model = model
        self._optimizer = optimizer
        self._stopper = stopper
        self._epochs_completed = epochs_completed
        self._hyperparameters = hyperparameters
        self._scheduler = scheduler
        self._grad_scaler = grad_scaler

    def write(self, prefix: str, storage: StorageRepository) -> None:
        payload: dict = {
            "checkpoint_schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
            "checkpoint_type": "training",
            "pytorch_version": torch.__version__,
            "model_state_dict": self._model.state_dict(),
            "optimizer_state_dict": self._optimizer.state_dict(),
            "best_epoch": self._stopper.best_epoch,
            "best_validation_mae": self._stopper.best_val_mae,
            "epochs_completed": self._epochs_completed,
            "hyperparameters": self._hyperparameters,
            # RNG state ships unconditionally. Reproducing a run three
            # years later needs this and it costs almost nothing.
            "cpu_rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
        if self._scheduler is not None:
            payload["scheduler_state_dict"] = self._scheduler.state_dict()
        if self._grad_scaler is not None:
            payload["grad_scaler_state_dict"] = self._grad_scaler.state_dict()

        buf = io.BytesIO()
        torch.save(payload, buf)
        storage.save(f"{prefix}/training_checkpoint.pt", buf.getvalue())


class PredictionWriter:
    """Writes predictions.npz: predictions, targets, dates, tickers.

    Shaped (num_val_days, num_tickers) for predictions and targets,
    plus (num_val_days,) for dates and (num_tickers,) for tickers.
    This layout is identical across all four tiers so downstream
    analysis code can treat every tier uniformly.
    """

    def __init__(
        self,
        preds: np.ndarray,
        targets: np.ndarray,
        data: TrainValData,
    ) -> None:
        self._preds = preds
        self._targets = targets
        self._data = data

    def write(self, prefix: str, storage: StorageRepository) -> None:
        n_val = len(self._data.val_days)
        n_tickers = len(self._data.tickers)
        dates = np.array(
            [d.strftime("%Y-%m-%d") for d in self._data.val_days],
            dtype="U10",
        )
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            predictions=self._preds.reshape(n_val, n_tickers),
            targets=self._targets.reshape(n_val, n_tickers),
            tickers=np.array(self._data.tickers, dtype="U10"),
            dates=dates,
        )
        storage.save(f"{prefix}/predictions.npz", buf.getvalue())


class AttentionTensorWriter:
    """Writes attention.npz: full attention tensors for Tier 3.

    Shaped (num_val_days, num_heads, num_tickers, num_tickers).
    Stored as float16 to keep file sizes manageable; upcast to float32
    for any downstream computation that needs precision.
    """

    def __init__(
        self,
        attn_weights: list[np.ndarray],  # one (H, N, N) per day
        attn_logits: list[np.ndarray],
        attn_output: list[np.ndarray],   # one (N, d) per day
        dates: list[str],
        tickers: list[str],
    ) -> None:
        self._weights = attn_weights
        self._logits = attn_logits
        self._output = attn_output
        self._dates = dates
        self._tickers = tickers

    def write(self, prefix: str, storage: StorageRepository) -> None:
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            attention_weights=np.stack(self._weights).astype(np.float16),
            attention_logits=np.stack(self._logits).astype(np.float16),
            attention_output=np.stack(self._output).astype(np.float16),
            dates=np.array(self._dates, dtype="U10"),
            tickers=np.array(self._tickers, dtype="U10"),
        )
        storage.save(f"{prefix}/attention.npz", buf.getvalue())


class Tier4AttentionTensorWriter:
    """Writes attention.npz for Tier 4: two encoder layers, four heads each.

    Tier 4 has two TransformerEncoderLayer layers. Each layer produces a
    (num_heads, N, N) attention matrix per day. This writer stores both
    layers so analysis can compare:
    - Which cross-stock relationships each layer emphasises.
    - How those relationships compare to Tier 3's latent graph inference.

    Shape conventions:
        attention_weights: (num_val_days, num_layers, num_heads, N, N) float16
        dates:             (num_val_days,) str
        tickers:           (N,) str
        num_layers:        scalar int (2 for the standard Tier 4 config)

    The explicit num_layers scalar means downstream code does not need to
    hard-code the number 2 or infer it from the array shape.
    """

    def __init__(
        self,
        layer_attn_weights: list[list],  # outer=days, inner=layers, each (H, N, N)
        dates: list[str],
        tickers: list[str],
    ) -> None:
        self._layer_attn = layer_attn_weights
        self._dates = dates
        self._tickers = tickers

    def write(self, prefix: str, storage: StorageRepository) -> None:
        import numpy as np
        num_days = len(self._layer_attn)
        num_layers = len(self._layer_attn[0]) if num_days > 0 else 2

        # Stack to (num_days, num_layers, num_heads, N, N)
        stacked = np.stack([
            np.stack([layer.numpy() if hasattr(layer, 'numpy') else layer
                      for layer in day_layers])
            for day_layers in self._layer_attn
        ]).astype(np.float16)

        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            attention_weights=stacked,
            dates=np.array(self._dates, dtype="U10"),
            tickers=np.array(self._tickers, dtype="U10"),
            num_layers=np.array(num_layers),
        )
        storage.save(f"{prefix}/attention.npz", buf.getvalue())


class MemoryTensorWriter:
    """Writes memory.npz: GRU memory states and gate activations.

    Applies to Tiers 2 and 3. Shaped (num_val_days, num_tickers, hidden_dim)
    for memory arrays and (num_val_days, num_tickers, hidden_dim) for gates.
    """

    def __init__(
        self,
        memory_before: list[np.ndarray],
        memory_after: list[np.ndarray],
        update_gate: list[np.ndarray],
        reset_gate: list[np.ndarray],
        dates: list[str],
        tickers: list[str],
    ) -> None:
        self._memory_before = memory_before
        self._memory_after = memory_after
        self._update_gate = update_gate
        self._reset_gate = reset_gate
        self._dates = dates
        self._tickers = tickers

    def write(self, prefix: str, storage: StorageRepository) -> None:
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            memory_before=np.stack(self._memory_before).astype(np.float16),
            memory_after=np.stack(self._memory_after).astype(np.float16),
            update_gate=np.stack(self._update_gate).astype(np.float16),
            reset_gate=np.stack(self._reset_gate).astype(np.float16),
            dates=np.array(self._dates, dtype="U10"),
            tickers=np.array(self._tickers, dtype="U10"),
        )
        storage.save(f"{prefix}/memory.npz", buf.getvalue())


class GraphStructureWriter:
    """Writes graph.npz: Tier 2's EXTERNAL correlation topology, the edge set
    supplied to the GAT. Addresses P1.2 and P1.3 of the critical review.

    Tier 2 has two relational objects and they are not the same thing:

      the correlation topology, a thresholded rolling Pearson matrix rebuilt
      every 20 trading days, which decides WHICH pairs may exchange
      information at all; and

      the learned GAT attention weights over that topology, which decide HOW
      MUCH each admitted pair contributes.

    This writer persists the first. The second is captured separately by the
    instrumentation path. Calling both "the graph" is what made the Tier 2
    against Tier 3 comparison ambiguous in the first place, so the array names
    here say which one they are.

    graph_build_dates is the reproducibility field. A topology is reused for
    up to 20 evaluation days, so knowing the day a prediction was made is not
    enough to know which topology produced it. This records, per evaluation
    day, the day whose returns the active topology was built from.

    Arrays written
    --------------
    correlation_graph_edges  object array, one (2, num_edges) int32 per day
    correlation_values       object array, one (num_edges,) float32 per day,
                             the absolute Pearson correlation of each edge
    dates                    (num_days,) the evaluation day
    graph_build_dates        (num_days,) the day the active topology was built
    tickers                  (N,) column order for the node indices

    Not used by Tier 3, whose latent graph is never materialised as an edge
    set, or by Tiers 1 and 4, which have no dynamic topology.
    """

    def __init__(
        self,
        edge_indices: list[np.ndarray],   # one (2, num_edges) per day
        edge_weights: list[np.ndarray],   # one (num_edges,) per day
        dates: list[str],
        tickers: list[str],
        graph_build_dates: list[str] | None = None,
    ) -> None:
        self._edge_indices = edge_indices
        self._edge_weights = edge_weights
        self._dates = dates
        self._tickers = tickers
        self._build_dates = graph_build_dates or ["unknown"] * len(dates)

    @staticmethod
    def _pack_ragged(arrays: list[np.ndarray]) -> np.ndarray:
        """A (num_days,) object array, one entry per day, regardless of shape.

        np.array(list, dtype=object) is the obvious spelling and it is wrong
        twice over. When the per-day arrays differ in shape, which is the
        normal case for a rolling graph whose edge count moves at every
        refresh, it raises "could not broadcast input array" -- found live in
        the 16 August local run, where every Tier 2 graph.npz write failed
        while everything around it succeeded. And when the per-day arrays all
        share one shape, the complete-graph case, it silently builds a stacked
        (num_days, 2, E) block instead of a (num_days,) object array, so the
        two tiers' files would not even have had the same layout.
        Preallocating the object array and filling it produces (num_days,)
        in both cases.
        """
        packed = np.empty(len(arrays), dtype=object)
        for i, a in enumerate(arrays):
            packed[i] = a
        return packed

    def write(self, prefix: str, storage: StorageRepository) -> None:
        buf = io.BytesIO()
        # Edge lists are variable-length per day (graph density varies),
        # so store as an object array rather than stacking.
        np.savez_compressed(
            buf,
            correlation_graph_edges=self._pack_ragged(self._edge_indices),
            correlation_values=self._pack_ragged(self._edge_weights),
            dates=np.array(self._dates, dtype="U10"),
            graph_build_dates=np.array(self._build_dates, dtype="U16"),
            tickers=np.array(self._tickers, dtype="U10"),
        )
        storage.save(f"{prefix}/graph.npz", buf.getvalue())






