"""EarlyStopping: stateful patience tracker.

Single responsibility:
    Monitor validation performance during training and determine when
    training should stop.

The class keeps track of:
    - The best validation MAE observed so far.
    - The epoch index at which that best score was achieved.
    - A copy of the model weights that achieved that score.
    - How many consecutive epochs have failed to improve.

The training orchestrator calls step() after every epoch. When the
number of consecutive non-improving epochs reaches the configured
patience, step() returns True, indicating that training should stop.
"""

from __future__ import annotations

import math

import torch.nn as nn


class EarlyStopping:
    """Tracks validation performance and implements early stopping."""

    def __init__(self, patience: int) -> None:
        self._patience = patience
        self._best_val_mae = math.inf
        self._best_epoch: int = 0
        self._best_state: dict | None = None
        self._no_improve = 0
        self._stopped = False

    def step(self, epoch: int, val_mae: float, model: nn.Module) -> bool:
        """Update state after one training epoch.

        Parameters
        ----------
        epoch
            Zero-based epoch index. Stored alongside the best weights so
            the training curve writer can mark which epoch was the best.
        val_mae
            Validation MAE for this epoch.
        model
            Current model. Its state_dict is copied whenever val_mae improves.

        Returns
        -------
        bool
            True if training should stop, False if it should continue.
        """
        if val_mae < self._best_val_mae:
            self._best_val_mae = val_mae
            self._best_epoch = epoch
            self._best_state = {k: v.clone() for k, v in model.state_dict().items()}
            self._no_improve = 0
        else:
            self._no_improve += 1

        should_stop = self._no_improve >= self._patience
        if should_stop:
            self._stopped = True
        return should_stop

    def restore_best(self, model: nn.Module) -> None:
        """Load the model weights that achieved the best validation MAE."""
        if self._best_state is not None:
            model.load_state_dict(self._best_state)

    @property
    def best_val_mae(self) -> float:
        return self._best_val_mae

    @property
    def best_epoch(self) -> int:
        """Zero-based epoch index that achieved the best validation MAE."""
        return self._best_epoch

    @property
    def stopped(self) -> bool:
        """True if the patience criterion fired at any epoch, i.e. training
        terminated via early stopping rather than exhausting max_epochs."""
        return self._stopped






