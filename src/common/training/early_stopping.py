"""EarlyStopping: stateful patience tracker.

Single responsibility:
    Monitor validation performance during training and determine when
    training should stop.

The class keeps track of:
    - The best validation MAE observed so far.
    - A copy of the model weights that achieved that score.
    - How many consecutive epochs have failed to improve.

The training orchestrator calls `step()` after every epoch. When the
number of consecutive non-improving epochs reaches the configured
patience, `step()` returns True, indicating that training should stop.
"""

from __future__ import annotations

import math

import torch.nn as nn


class EarlyStopping:
    """Tracks validation performance and implements early stopping."""

    def __init__(self, patience: int) -> None:
        """
        Initialise the early stopping tracker.

        Parameters
        ----------
        patience
            Number of consecutive epochs without improvement that are
            allowed before training is terminated.
        """

        # Maximum number of epochs allowed without improvement.
        self._patience = patience

        # Best validation MAE observed so far.
        # Initialised to positive infinity so that the first epoch
        # always becomes the current best.
        self._best_val_mae = math.inf

        # Stores a snapshot of the model parameters that achieved
        # the lowest validation MAE.
        #
        # This will contain a copy of model.state_dict().
        self._best_state: dict | None = None

        # Counter tracking consecutive epochs without improvement.
        self._no_improve = 0

    def step(self, val_mae: float, model: nn.Module) -> bool:
        """
        Update the early stopping state after one training epoch.

        Parameters
        ----------
        val_mae
            Validation Mean Absolute Error for the current epoch.

        model
            Current PyTorch model whose parameters should be saved if
            validation performance improves.

        Returns
        -------
        bool
            True if training should stop.
            False if training should continue.
        """

        # Has validation performance improved?
        #
        # Lower MAE is better.
        if val_mae < self._best_val_mae:
            # Store the new best validation score.
            self._best_val_mae = val_mae

            # Create a deep copy of every tensor in the model.
            #
            # clone() is important because model.state_dict()
            # contains references to tensors that continue changing
            # during training.
            self._best_state = {k: v.clone() for k, v in model.state_dict().items()}

            # Reset the patience counter because improvement occurred.
            self._no_improve = 0

        else:
            # No improvement this epoch.
            self._no_improve += 1

        # Stop training once patience has been exhausted.
        return self._no_improve >= self._patience

    def restore_best(self, model: nn.Module) -> None:
        """
        Restore the model parameters that achieved the best
        validation MAE during training.

        This is typically called after training has stopped so that
        evaluation uses the best-performing model rather than the
        weights from the final epoch.
        """

        if self._best_state is not None:
            model.load_state_dict(self._best_state)

    # @property turns a method into something that looks like a normal attribute.
    # The method can be accessed like a general attribute, without the ().
    @property
    def best_val_mae(self) -> float:
        """
        Return the best validation MAE observed during training.

        Exposed as a read-only property so callers can simply write

            early_stopping.best_val_mae

        instead of

            early_stopping.best_val_mae()

        Because no setter is defined, external code cannot modify the
        value directly.
        """
        return self._best_val_mae


