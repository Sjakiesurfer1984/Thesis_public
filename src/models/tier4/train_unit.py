"""Tier 4 train_unit: wires Tier4TransformerTrainer into the shared orchestrator."""
from __future__ import annotations

from src.common.config.context import TrainContext
from src.common.training.orchestrator import build_train_fn
from src.models.tier4.trainer import Tier4TransformerTrainer


def build_real_train_fn(context: TrainContext):
    return build_train_fn(context=context, trainer=Tier4TransformerTrainer())












