"""Seeder abstract base class.

Single responsibility: generate a list of JobSpecs to insert into the manifest.
A Seeder does not train models, start workers, or touch the database directly.
It only produces JobSpecs. The ExperimentRunner calls manifest.seed_jobs(seeder.generate()).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from src.common.training.manifest import JobSpec


class Seeder(ABC):
    """Generates JobSpecs for one experiment stage. No other responsibilities."""

    @abstractmethod
    def generate(self) -> list[JobSpec]:
        """Return all JobSpecs for this experiment stage."""
        ...












