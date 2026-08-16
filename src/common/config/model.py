"""Model configuration: architecture and hyperparameters only.

One YAML per tier. Each tier's YAML contains exactly the fields its model
actually uses. No dead fields, no fields that mean nothing for a given tier.

Tier 1: GCN baseline. No rolling graph, fixed correlation_threshold=0.3.
Tier 2: TGN with rolling correlation graph. Has rolling_window_days and
        graph_recompute_every_days because both are configurable graph params.
        correlation_threshold is swept via Grid B, stored here as a default.
Tier 3: Latent attention TGN. No graph parameters at all.
Tier 4: Transformer baseline. No graph parameters at all.

Grid C per-job overrides arrive via job.hyperparams and are applied at the
point of use inside each train_unit: float(job.hyperparams.get("learning_rate",
context.model_config.learning_rate)).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import yaml


@dataclass(frozen=True)
class ModelConfig:
    """Architecture and hyperparameters for one tier's model.

    Optional fields are None unless the tier needs them:
      correlation_threshold: Tier 1 (fixed at 0.3) and Tier 2 (swept by Grid B).
      rolling_window_days: Tier 2 only (60). The window over which the rolling
                           Pearson correlation is computed.
      graph_recompute_every_days: Tier 2 only (20). How often the rolling
                                   correlation matrix is rebuilt.
    """
    tier: int

    # Architecture (every tier has these)
    in_dim: int
    hidden_dim: int
    num_heads: int

    # Hyperparameters (Grid C may override via job.hyperparams)
    learning_rate: float
    dropout: float
    max_epochs: int
    early_stopping_patience: int

    # Tier 1 and Tier 2 only
    correlation_threshold: Optional[float] = None

    # Tier 2 only
    rolling_window_days: Optional[int] = None
    graph_recompute_every_days: Optional[int] = None

    # Design flags. These move per-tier experiment-design decisions out of
    # hardcoded "if tier == N" branches in the seeders and into each tier's
    # own config, where they are visible and changeable.
    #
    # sweep_dropout: whether Grid C sweeps dropout for this tier. Tier 1 sets
    #   this false because its dropout is locked at 0.2 (Shang et al. 2021);
    #   it sweeps learning rate only. Every other tier sweeps the full grid.
    # requires_threshold_sweep: whether this tier needs a Grid B correlation
    #   threshold sweep. Only Tier 2 has a threshold to sweep, so its Grid A
    #   waits on Grid B and its hyperparameter resolution pulls the Grid B
    #   winner. Other tiers depend only on Grid C.
    # participates_in_hyperparameter_sweep: whether Grid C generates jobs for
    #   this tier at all. An ablation tier that must reuse another tier's
    #   hyperparameters sets this false, because sweeping its own would change
    #   two things at once and the comparison would attribute nothing.
    # inherits_hyperparams_from_tier: which tier's Grid C winner to adopt. None
    #   means "my own". Set together with the flag above.
    sweep_dropout: bool = True
    requires_threshold_sweep: bool = False
    participates_in_hyperparameter_sweep: bool = True
    inherits_hyperparams_from_tier: Optional[int] = None

    # display_name: what a human calls this tier, in the thesis, in figures and
    # in logs. It exists because the tier number is a database key and a human
    # label at the same time, and those two jobs have now come apart. The
    # complete-graph ablation is the integer 5 to the manifest, whose `tier`
    # column is an INTEGER and whose dedupe_key is built from it, but it is
    # "Tier 2B" to a reader, because it is Tier 2 with one thing removed and
    # calling it Tier 5 implies a fifth architecture that does not exist.
    # None means the obvious thing, "Tier {tier}".
    display_name: Optional[str] = None

    @property
    def hyperparam_source_tier(self) -> int:
        """The tier whose Grid C winner this tier's Grid A should use."""
        return self.inherits_hyperparams_from_tier or self.tier

    @property
    def label(self) -> str:
        """Human-facing name. Use this everywhere a person will read it, and
        use `tier` everywhere a machine will key on it."""
        return self.display_name or f"Tier {self.tier}"


def load_model_config(path: str) -> ModelConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return ModelConfig(
        tier=int(raw["tier"]),
        in_dim=int(raw.get("in_dim", 6)),
        hidden_dim=int(raw.get("hidden_dim", 64)),
        num_heads=int(raw.get("num_heads", 4)),
        learning_rate=float(raw["learning_rate"]),
        dropout=float(raw["dropout"]),
        max_epochs=int(raw.get("max_epochs", 30)),
        early_stopping_patience=int(raw.get("early_stopping_patience", 5)),
        correlation_threshold=(
            float(raw["correlation_threshold"]) if "correlation_threshold" in raw else None
        ),
        rolling_window_days=(
            int(raw["rolling_window_days"]) if "rolling_window_days" in raw else None
        ),
        graph_recompute_every_days=(
            int(raw["graph_recompute_every_days"]) if "graph_recompute_every_days" in raw else None
        ),
        sweep_dropout=bool(raw.get("sweep_dropout", True)),
        requires_threshold_sweep=bool(raw.get("requires_threshold_sweep", False)),
        participates_in_hyperparameter_sweep=bool(
            raw.get("participates_in_hyperparameter_sweep", True)
        ),
        inherits_hyperparams_from_tier=(
            int(raw["inherits_hyperparams_from_tier"])
            if raw.get("inherits_hyperparams_from_tier") is not None else None
        ),
        display_name=(
            str(raw["display_name"]) if raw.get("display_name") else None
        ),
    )












