#!/usr/bin/env bash
# ResNet50 with IMAGENET1K_V2 weights.
# Completed runs are skipped. Results go to results/v2/resnet50_control/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
LOG=logs/v2/resnet50_control
OUT=results/v2/resnet50_control
mkdir -p "$LOG" "$OUT"

echo "=== learning-rate sweep $(date +%H:%M)"
$PY -m src.sweep --config configs/v2_pretrained.yaml model=resnet50_v2 name=pv_resnet50_v2_basic > "$LOG/sweep.log" 2>&1
best=$($PY -c "import pandas as pd; print(pd.read_csv('runs/pv_resnet50_v2_basic_sweep.csv').iloc[0]['run'])")
lr=$($PY -c "import pandas as pd; print(pd.read_csv('runs/pv_resnet50_v2_basic_sweep.csv').iloc[0]['lr'])")
echo "selected $best"

for seed in 43 44; do
  run="${best}_s${seed}"
  if [ ! -f "runs/$run/val_summary.json" ]; then
    echo "=== train $run $(date +%H:%M)"
    $PY -m src.train --config configs/v2_pretrained.yaml model=resnet50_v2 name=pv_resnet50_v2_basic \
      lr="$lr" seed="$seed" run_name="$run" > "$LOG/$run.log" 2>&1
  fi
done

# Background-randomized runs (RQ2), same lr and seeds as the basic runs.
lr_tag=$($PY -c "print(f'{float(\"$lr\"):g}')")
for seed in 42 43 44; do
  run="pv_resnet50_v2_bg_lr${lr_tag}_s${seed}"
  if [ ! -f "runs/$run/val_summary.json" ]; then
    echo "=== train $run $(date +%H:%M)"
    $PY -m src.train --config configs/v2_pretrained.yaml model=resnet50_v2 name=pv_resnet50_v2_bg augment=bg \
      lr="$lr" seed="$seed" run_name="$run" > "$LOG/$run.log" 2>&1
  fi
done

# PlantDoc 5-fold CV from ImageNet weights (RQ3). The ctl_ prefix keeps these runs out of the
# main study's cv_summary (which globs pd_*), so its Holm families stay unchanged.
for k in 0 1 2 3 4; do
  run="ctl_pd_resnet50_v2_imagenet_f$k"
  if [ ! -f "runs/$run/val_summary.json" ]; then
    echo "=== train $run $(date +%H:%M)"
    $PY -m src.train --config configs/v2_plantdoc.yaml model=resnet50_v2 name="$run" \
      splits_csv=data/plantdoc/fold$k.csv lr="$lr" init_from=null init_tag=imagenet fold=$k \
      run_name="$run" > "$LOG/$run.log" 2>&1
  fi
  [ -f "runs/$run/test/metrics.json" ] || $PY -m src.evaluate --run "runs/$run" > "$LOG/evaluate_$run.log" 2>&1
done

# Compare the control's CV folds with ResNet50 (V1 weights) and DeiT-S under one Holm family.
CV_DIR="$OUT/cv_runs"
rm -rf "$CV_DIR"; mkdir -p "$CV_DIR"
for k in 0 1 2 3 4; do
  ln -s "../../../../runs/ctl_pd_resnet50_v2_imagenet_f$k" "$CV_DIR/pd_resnet50_v2_imagenet_f$k"
  ln -s "../../../../runs/pd_resnet50_imagenet_f$k" "$CV_DIR/pd_resnet50_imagenet_f$k"
  ln -s "../../../../runs/pd_deit_small_imagenet_f$k" "$CV_DIR/pd_deit_small_imagenet_f$k"
done
$PY -m src.cv_summary --runs-dir "$CV_DIR" --out "$OUT/plantdoc_cv" > "$LOG/cv_summary.log" 2>&1

runs=("runs/$best" "runs/${best}_s43" "runs/${best}_s44"
      "runs/pv_resnet50_v2_bg_lr${lr_tag}_s42" "runs/pv_resnet50_v2_bg_lr${lr_tag}_s43" "runs/pv_resnet50_v2_bg_lr${lr_tag}_s44")
echo "=== evaluate $(date +%H:%M)"
for run in "${runs[@]}"; do
  [ -f "$run/test/metrics.json" ] || $PY -m src.evaluate --run "$run" > "$LOG/evaluate_$(basename "$run").log" 2>&1
done
$PY -m src.eval_plantdoc --plantdoc external/PlantDoc --out "$OUT/plantdoc" "${runs[@]}" > "$LOG/eval_plantdoc.log" 2>&1
$PY -m src.resnet50_control | tee "$LOG/summary.log"
echo "=== control finished $(date +%H:%M)"
