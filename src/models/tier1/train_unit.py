"""Tier 1 train_unit: wires Tier1GCNTrainer into the shared orchestrator."""
from __future__ import annotations

from src.common.config.context import TrainContext
from src.common.training.orchestrator import build_train_fn
from src.models.tier1.trainer import Tier1GCNTrainer


def build_real_train_fn(context: TrainContext):
    return build_train_fn(context=context, trainer=Tier1GCNTrainer())












