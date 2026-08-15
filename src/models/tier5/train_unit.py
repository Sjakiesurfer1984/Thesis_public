"""Tier 5 train_unit: Tier 2's model on a complete graph.

Tier 5 is Tier 2 with one collaborator swapped. Same Tier2TGN, same 47,753
parameters, same memory, same attention inputs, same pipeline order, same
learning rate and dropout, which it inherits from Tier 2's Grid C winner rather
than sweeping its own. The only difference is that every company may attend to
every other instead of only to its correlation neighbours.

That single difference is what makes the second hypothesis attributable:

    Tier 2 against Tier 5   what the correlation mask was worth.
    Tier 5 against Tier 3   what the attention inputs and the pipeline order
                            were worth, jointly, with the graph held identical.

There is no Tier 5 model file, and there should not be one. A copy of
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
    """Graph factory for Tier 5. Takes no hyperparameters: a complete graph has
    no threshold, no window and no refresh cadence."""
    return CompleteGraphStrategy()


def build_real_train_fn(context: TrainContext):
    return build_train_fn(
        context=context,
        trainer=Tier2TGNTrainer(graph_strategy_factory=_complete_graph_from),
    )


register_tier(5, build_real_train_fn)
