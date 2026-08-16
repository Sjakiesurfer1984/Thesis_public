"""Tier 2B train_unit: Tier 2's model on a complete graph.

Naming. This tier is the integer 5 to the database, because manifest.tier is an
INTEGER and dedupe_key is built from it, and it is "Tier 2B" to a human,
because it is Tier 2 with one thing removed rather than a fifth architecture.
ModelConfig.label carries the human name; ModelConfig.tier carries the key.

Tier 2B is Tier 2 with one collaborator swapped. Same Tier2TGN, same 47,753
parameters, same memory, same attention inputs, same pipeline order, same
learning rate and dropout, which it inherits from Tier 2's Grid C winner rather
than sweeping its own. The only difference is that every company may attend to
every other instead of only to its correlation neighbours.

That single difference is what makes the second hypothesis attributable:

    Tier 2 against Tier 2B   what the correlation mask was worth.
    Tier 2B against Tier 3   what the attention inputs and the pipeline order
                             were worth, jointly, with the graph held identical.

There is no Tier 2B model file, and there should not be one. A copy of
Tier2TGN would be a second thing to keep in step, and the moment the two
diverged the ablation would silently stop being an ablation.
"""
from __future__ import annotations

from src.common.config.context import TrainContext
from src.common.graph_strategies.complete_graph import CompleteGraphStrategy
from src.common.training.orchestrator import build_train_fn
from src.models.tier2.trainer import Tier2TGNTrainer
from src.orchestration.tier_registry import register_tier


def _complete_graph_from(hp: dict) -> CompleteGraphStrategy:
    """Graph factory for Tier 2B. Takes no hyperparameters: a complete graph has
    no threshold, no window and no refresh cadence."""
    return CompleteGraphStrategy()


def build_real_train_fn(context: TrainContext):
    return build_train_fn(
        context=context,
        trainer=Tier2TGNTrainer(graph_strategy_factory=_complete_graph_from),
    )


# The integer 5 is the manifest key. The label is Tier 2B.
register_tier(5, build_real_train_fn)
