#!/usr/bin/env bash
# Creates the project skeleton. Safe to re-run, every step is idempotent.
set -euo pipefail

PLAIN_DIRS=(
  "configs"
  "docker"
  "scripts"
)

PYTHON_PACKAGE_DIRS=(
  "src"
  "src/common"
  "src/common/data"
  "src/common/graph_strategies"
  "src/common/training"
  "src/common/cloud"
  "src/models"
  "src/models/tier1"
  "src/models/tier2"
  "src/models/tier3"
  "src/models/tier4"
  "src/orchestration"
)

for dir in "${PLAIN_DIRS[@]}" "${PYTHON_PACKAGE_DIRS[@]}"; do
  mkdir -p "$dir"
  echo "created $dir"
done

# Python packages need __init__.py so imports like `from src.common.training import manifest` work.
# Plain dirs (configs, docker, scripts) hold non-python or standalone files, no __init__.py needed.
for dir in "${PYTHON_PACKAGE_DIRS[@]}"; do
  touch "$dir/__init__.py"
done

echo ""
echo "project skeleton ready"








