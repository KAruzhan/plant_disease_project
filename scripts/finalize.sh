#!/usr/bin/env bash
# take the best run of each experiment (by validation macro-F1),
# evaluate it once on the test split, then build the comparison table and curves.
set -euo pipefail
cd "$(dirname "$0")/.."
runs=()
for exp in e1_cnn_scratch e2_cnn_augment e3_resnet18_finetune; do
  best=$(.venv/bin/python -c "import pandas as pd; print(pd.read_csv('runs/${exp}_sweep.csv').iloc[0]['run'])")
  echo "best $exp: $best"
  .venv/bin/python -m src.evaluate --run "runs/$best" 2>&1 | grep -v "it/s"
  runs+=("runs/$best")
done
.venv/bin/python -m src.compare "${runs[@]}" --out results/v1
