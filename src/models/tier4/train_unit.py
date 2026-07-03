"""Tier 4 train_unit: builds the train fn and registers it with the tier registry.

Importing this module registers Tier 4's builder into the TierRegistry, so
ExperimentRunner can look it up by number without naming the tier. Adding a
new tier means creating its train_unit with the same register_tier call; no
existing file changes.
"""
from __future__ import annotations

from src.common.config.context import TrainContext
from src.common.training.orchestrator import build_train_fn
from src.models.tier4.trainer import Tier4TransformerTrainer
from src.orchestration.tier_registry import register_tier


def build_real_train_fn(context: TrainContext):
    return build_train_fn(context=context, trainer=Tier4TransformerTrainer())


register_tier(4, build_real_train_fn)
