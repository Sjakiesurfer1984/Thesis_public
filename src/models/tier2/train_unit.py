"""Tier 2 train_unit: wires Tier2TGNTrainer into the shared orchestrator."""
from __future__ import annotations

from src.common.config.context import TrainContext
from src.common.training.orchestrator import build_train_fn
from src.models.tier2.trainer import Tier2TGNTrainer


def build_real_train_fn(context: TrainContext):
    return build_train_fn(context=context, trainer=Tier2TGNTrainer())












