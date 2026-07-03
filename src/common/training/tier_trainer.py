"""TierTrainer protocol: the interface every tier trainer must satisfy.

The orchestrator depends on this abstraction, not on any concrete tier.
Each tier implements all five methods. Tier-specific ML logic (graph
construction, memory management, instrumentation) lives entirely in the
concrete trainer, not in the orchestrator.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import torch.nn as nn
from torch.optim import Optimizer

from src.common.config.context import TrainContext
from src.common.training.manifest import JobRecord
from src.common.training.storage_repository import StorageRepository
from src.common.training.train_data import TrainValData


class TierTrainer(Protocol):
    """Structural protocol for tier-specific training behaviour.

    build()        -- construct the model and optimiser (called once)
    train_epoch()  -- one training epoch, returns train MAE
    validate()     -- one validation pass (with memory replay if needed), returns val MAE
    predict()      -- final predictions on val set with best weights, returns (preds, targets)
    post_hook()    -- instrumentation or no-op, called after all artifacts are saved
    """

    def build(self, hp: dict, data: TrainValData) -> tuple[nn.Module, Optimizer]: ...

    def train_epoch(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        data: TrainValData,
        epoch: int,
    ) -> float: ...

    def validate(self, model: nn.Module, data: TrainValData) -> float: ...

    def predict(
        self,
        model: nn.Module,
        data: TrainValData,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def post_hook(
        self,
        model: nn.Module,
        data: TrainValData,
        job: JobRecord,
        storage: StorageRepository,
        context: TrainContext,
    ) -> None: ...










