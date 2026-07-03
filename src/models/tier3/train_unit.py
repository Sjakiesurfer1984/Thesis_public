"""Tier 3 train_unit: wires Tier3LatentTGNTrainer into the shared orchestrator."""
from __future__ import annotations

from src.common.config.context import TrainContext
from src.common.training.orchestrator import build_train_fn
from src.models.tier3.trainer import Tier3LatentTGNTrainer


def build_real_train_fn(context: TrainContext):
    return build_train_fn(context=context, trainer=Tier3LatentTGNTrainer())












