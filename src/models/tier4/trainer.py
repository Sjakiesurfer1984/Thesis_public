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
from src.common.data.features import FEATURE_NAMES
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
                all_preds.append(pred.cpu().numpy())
                all_targets.append(y.cpu().numpy())
        return np.concatenate(all_preds), np.concatenate(all_targets)

    def post_hook(
        self,
        model: nn.Module,
        data: TrainValData,
        job: JobRecord,
        storage: StorageRepository,
        context: TrainContext,
    ) -> None:
        """Capture cross-stock attention weights for both encoder layers.

        Runs forward_with_attention() on each validation day in eval mode,
        collects per-layer per-head attention matrices, and writes them to
        attention.npz alongside the base artifacts. Shape stored is
        (num_val_days, num_layers, num_heads, N, N) so downstream analysis
        can compare directly against Tier 3's latent graph attention.

        This supports H3: examining what the flat Transformer attends to
        vs what Tier 3's latent graph infers gives mechanistic evidence
        for why one outperforms the other.
        """
        from src.common.training.artifact_persister import checkpoint_prefix
        from src.common.training.artifact_writers import Tier4AttentionTensorWriter

        model.eval()
        layer_attn_per_day: list[list] = []
        dates: list[str] = []

        with torch.no_grad():
            for day in data.val_days:
                x, _ = data.day_tensor(day)
                _, layer_attn = model.forward_with_attention(x)
                # layer_attn: list of (num_heads, N, N) tensors, one per layer
                layer_attn_per_day.append([a.cpu().numpy() for a in layer_attn])
                dates.append(str(day.date()) if hasattr(day, 'date') else str(day)[:10])

        prefix = checkpoint_prefix(job.tier, job.seed, job.checkpoint_idx, job.job_type, job.hyperparams)
        Tier4AttentionTensorWriter(
            layer_attn_weights=layer_attn_per_day,
            dates=dates,
            tickers=data.tickers,
        ).write(prefix, storage)












