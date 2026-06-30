"""Tier4TransformerTrainer: multivariate Transformer baseline trainer.

Single responsibility: implement TierTrainer for the stateless Transformer
baseline. No graph, no memory, no replay. The simplest of the four trainers.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, Optimizer

from src.common.config.context import TrainContext
from src.common.data.synthetic import FEATURE_NAMES
from src.common.training.manifest import JobRecord
from src.common.training.storage_repository import StorageRepository
from src.common.training.train_data import TrainValData
from src.models.tier4.model import Tier4Transformer


class Tier4TransformerTrainer:
    """TierTrainer for the stateless Transformer baseline (Tier 4)."""

    def build(self, hp: dict, data: TrainValData) -> tuple[nn.Module, Optimizer]:
        model = Tier4Transformer(
            in_dim=len(FEATURE_NAMES),
            d_model=64, num_heads=4, num_layers=2,
            dim_feedforward=128,
            dropout=float(hp["dropout"]),
        )
        optimizer = Adam(model.parameters(), lr=float(hp["learning_rate"]))
        return model, optimizer

    def train_epoch(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        data: TrainValData,
        epoch: int,
    ) -> float:
        model.train()
        epoch_loss = 0.0
        for day in data.train_days:
            x, y = data.day_tensor(day)
            optimizer.zero_grad()
            pred = model(x)
            loss = F.l1_loss(pred, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        return epoch_loss / len(data.train_days)

    def validate(self, model: nn.Module, data: TrainValData) -> float:
        model.eval()
        val_errors = []
        with torch.no_grad():
            for day in data.val_days:
                x, y = data.day_tensor(day)
                pred = model(x)
                val_errors.append((pred - y).abs())
        return torch.cat(val_errors).mean().item()

    def predict(
        self,
        model: nn.Module,
        data: TrainValData,
    ) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for day in data.val_days:
                x, y = data.day_tensor(day)
                pred = model(x)
                all_preds.append(pred.numpy())
                all_targets.append(y.numpy())
        return np.concatenate(all_preds), np.concatenate(all_targets)

    def post_hook(
        self,
        model: nn.Module,
        data: TrainValData,
        job: JobRecord,
        storage: StorageRepository,
        context: TrainContext,
    ) -> None:
        pass  # Tier 4 has no instrumented capture




