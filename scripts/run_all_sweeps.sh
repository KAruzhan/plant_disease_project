#!/usr/bin/env bash
# Run the hyperparameter sweeps for E3, E1, E2 sequentially; logs go to logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
for exp in e3_resnet18_finetune e1_cnn_scratch e2_cnn_augment; do
  echo "=== $exp started $(date)"
  .venv/bin/python -m src.sweep --config "configs/$exp.yaml" "$@" > "logs/$exp.log" 2>&1
  echo "=== $exp finished $(date)"
done
