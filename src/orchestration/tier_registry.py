"""Tier registry: the Factory that maps a tier number to its train-fn builder.

Why this exists: the dispatch table in ExperimentRunner used to be a hardcoded
dict {1: t1, 2: t2, 3: t3, 4: t4}. Adding a tier meant editing that line plus
four imports, violating open-closed. With this registry each tier registers
its own builder at import time, so a new Tier 5 registers itself and no
existing file changes.

Pattern: Registry + Factory (GoF). register_tier associates a tier number
with a builder callable; build_train_fn_for looks it up. ExperimentRunner
imports the tier train_unit modules (which triggers their registration) and
then asks the registry for each builder, never naming a specific tier.
"""
from __future__ import annotations

from typing import Callable

from src.common.config.context import TrainContext

# A builder takes a TrainContext and returns a train function.
TrainFnBuilder = Callable[[TrainContext], Callable]

_REGISTRY: dict[int, TrainFnBuilder] = {}


def register_tier(tier: int, builder: TrainFnBuilder) -> None:
    """Register a tier's train-fn builder. Called by each tier's train_unit.

    Raising on a duplicate registration catches the mistake of two tiers
    claiming the same number, which would otherwise silently shadow one.
    """
    if tier in _REGISTRY:
        raise ValueError(f"tier {tier} is already registered")
    _REGISTRY[tier] = builder


def build_train_fn_for(tier: int, context: TrainContext) -> Callable:
    """Return the train function for a tier, or raise if it is not registered."""
    if tier not in _REGISTRY:
        raise ValueError(
            f"no builder registered for tier {tier}. "
            f"Registered tiers: {sorted(_REGISTRY)}. "
            f"Did the tier's train_unit module get imported?"
        )
    return _REGISTRY[tier](context)


def registered_tiers() -> list[int]:
    """The tiers currently registered, sorted. Useful for diagnostics."""
    return sorted(_REGISTRY)
