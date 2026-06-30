"""Entry point: run the full multi-grid experiment (C → B → A) in one go.

Workers automatically execute Grid C first (no prerequisites), then per-tier
Grid B and Grid A as their upstream sweeps finish. No human intervention
between stages. Maximum parallelism across tiers.

Usage:
    python scripts/run_experiment.py \
        --infra configs/infrastructure/local.yaml \
        --models configs/models/tier1.yaml configs/models/tier2.yaml \
                 configs/models/tier3.yaml configs/models/tier4.yaml \
        --hyperparameter configs/experiments/hyperparameter.yaml \
        --threshold configs/experiments/threshold.yaml \
        --walkforward configs/experiments/walkforward.yaml \
        --data-source configs/data_sources/synthetic.yaml \
        --expected-checkpoints 13
"""

from __future__ import annotations

import argparse
import logging
import sys

import yaml

from src.common.config.data_source import load_data_source_config
from src.common.config.experiment import compute_num_checkpoints, load_experiment_config
from src.common.config.infrastructure import load_infrastructure_config
from src.common.config.model import load_model_config
from src.orchestration.experiment_runner import ExperimentRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full multi-grid experiment.")
    parser.add_argument("--infra", required=True, help="infrastructure YAML")
    parser.add_argument(
        "--models", required=True, nargs="+", help="model YAML files (one per tier)"
    )
    parser.add_argument(
        "--hyperparameter", required=True, help="Grid C (hyperparameter sweep) YAML"
    )
    parser.add_argument(
        "--threshold", required=True, help="Grid B (threshold sweep) YAML"
    )
    parser.add_argument(
        "--walkforward", required=True, help="Grid A (main walk-forward) YAML"
    )
    parser.add_argument("--data-source", required=True, help="data source YAML")
    parser.add_argument(
        "--expected-checkpoints",
        type=int,
        default=None,
        help="if given, refuse to start unless the walk-forward schedule "
        "resolves to exactly this many checkpoints. Use this for "
        "production runs to catch a schedule/data mismatch before any "
        "jobs are seeded, rather than discovering it mid-run.",
    )
    args = parser.parse_args()

    infra = load_infrastructure_config(args.infra)

    model_configs = {}
    for path in args.models:
        mc = load_model_config(path)
        model_configs[mc.tier] = mc

    hp_experiment = load_experiment_config(args.hyperparameter)
    th_experiment = load_experiment_config(args.threshold)
    wf_experiment = load_experiment_config(args.walkforward)

    with open(args.data_source, encoding="utf-8") as f:
        ds_raw = yaml.safe_load(f)
    data_source = load_data_source_config(ds_raw)

    n_checkpoints = compute_num_checkpoints(wf_experiment)
    logger.info("walk-forward schedule resolves to %d checkpoints", n_checkpoints)
    if (
        args.expected_checkpoints is not None
        and n_checkpoints != args.expected_checkpoints
    ):
        logger.error(
            "checkpoint count mismatch: expected %d (--expected-checkpoints), "
            "but the walk-forward schedule in %s resolves to %d. refusing to "
            "start. check walkforward_period_days, test_start, and test_end.",
            args.expected_checkpoints,
            args.walkforward,
            n_checkpoints,
        )
        sys.exit(2)

    logger.info(
        "loaded: infra=%s, tiers=%s, data_source=%s",
        args.infra,
        sorted(model_configs.keys()),
        type(data_source).__name__,
    )

    runner = ExperimentRunner(
        infra=infra,
        model_configs=model_configs,
        hyperparameter_experiment=hp_experiment,
        threshold_experiment=th_experiment,
        walkforward_experiment=wf_experiment,
        data_source=data_source,
    )
    sys.exit(runner.run())


if __name__ == "__main__":
    main()


