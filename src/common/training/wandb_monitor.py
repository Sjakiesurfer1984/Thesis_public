"""WandbMonitor: wraps the W&B lifecycle for one training run.

Single responsibility: W&B init, per-epoch logging, and finish.
Mode is read from WANDB_MODE env var at construction time:
  disabled (default): no traffic, safe for local plumbing tests
  online: streams to wandb.ai, use on cloud GPU VMs
  offline: writes locally, sync later with `wandb sync`
"""

from __future__ import annotations

import os

import wandb

from src.common.training.manifest import JobRecord


class WandbMonitor:
    """Manages W&B run lifecycle for one (job, hyperparams) pair."""

    def __init__(self, job: JobRecord, hp: dict) -> None:
        wandb.init(
            project="thesis-gnn-volatility",
            name=f"tier{job.tier}_{job.job_type}_s{job.seed}_c{job.checkpoint_idx}",
            group=f"tier{job.tier}_{job.job_type}",
            tags=[f"tier{job.tier}", job.job_type, f"seed{job.seed}"],
            config={
                "tier": job.tier,
                "seed": job.seed,
                "checkpoint_idx": job.checkpoint_idx,
                "job_type": job.job_type,
                **hp,
            },
            mode=os.environ.get("WANDB_MODE", "disabled"),
            reinit=True,
        )

    def log_epoch(self, epoch: int, train_mae: float, val_mae: float) -> None:
        wandb.log({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})

    def finish(self, metrics: dict) -> None:
        wandb.log(
            {
                "final_val_mae": metrics["mae"],
                "final_rmse": metrics["rmse"],
                "final_r2": metrics["r_squared"],
                "epochs_run": metrics["epochs_run"],
            }
        )
        wandb.finish()










