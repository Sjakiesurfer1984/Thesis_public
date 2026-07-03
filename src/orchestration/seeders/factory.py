"""SeederFactory: maps experiment type to the correct Seeder implementation.

Removes all if/elif branching from ExperimentRunner. The runner calls
SeederFactory.create(experiment, model_configs) and receives a Seeder
without knowing which concrete class it is.
"""
from __future__ import annotations

from src.common.config.experiment import (
    ExperimentConfig, HyperparameterConfig, ThresholdConfig, WalkForwardConfig,
)
from src.common.config.model import ModelConfig
from src.orchestration.seeders.base import Seeder
from src.orchestration.seeders.hyperparameter import HyperparameterSeeder
from src.orchestration.seeders.threshold import ThresholdSeeder
from src.orchestration.seeders.walkforward import WalkForwardSeeder


class SeederFactory:
    """Creates the correct Seeder for the given experiment configuration."""

    @staticmethod
    def create(
        experiment: ExperimentConfig,
        model_configs: dict[int, ModelConfig],
    ) -> Seeder:
        if isinstance(experiment, WalkForwardConfig):
            return WalkForwardSeeder(experiment, model_configs)
        if isinstance(experiment, HyperparameterConfig):
            return HyperparameterSeeder(experiment, model_configs)
        if isinstance(experiment, ThresholdConfig):
            return ThresholdSeeder(experiment)
        raise ValueError(f"no Seeder registered for experiment type: {type(experiment).__name__}")












