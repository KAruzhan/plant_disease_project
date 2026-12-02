#!/usr/bin/env bash
# experiment pipeline. Resumable: any run with val_summary.json is skipped.
#   nohup scripts/run_v2.sh > logs/v2/pipeline.log 2>&1 &
# Phases:
#   1  PlantVillage lr sweep, 5 ImageNet-1k models, basic augmentation         
#   2  background-randomisation runs at each model's selected lr, + baselines    
#   3  final evaluation of PlantVillage runs: test, PlantDoc zero-shot, background swap, reliability
#   4  PlantDoc 5-fold CV: {SmallCNN + 5 models} x {ImageNet/scratch, PV-basic, PV-bg}   
#   5  extra seeds (43, 44) for every model x {basic, bg}, then re-run phase-3 evaluations
#   TRAIN_ONLY=1 skips every evaluation step, so training and evaluation can run separately.
#   6  cross-domain grid (train x test domain, accuracy and macro-F1), summary tables and figures
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=logs/v2
mkdir -p "$LOG" results/v2
ARCHS="resnet18 resnet50 convnext_tiny deit_small swin_tiny"
PHASES="${PHASES:-1 2 3 4 5 6}"
SEEDS="${SEEDS:-43 44}"
FOLDS="${FOLDS:-0 1 2 3 4}"

has() { [[ " $PHASES " == *" $1 "* ]]; }
done_run() { [ -f "runs/$1/val_summary.json" ]; }
col() { $PY -c "import pandas as pd; print(pd.read_csv('runs/$1_sweep.csv').iloc[0]['$2'])"; }
train() {  # train <run_name> <config> [overrides...]
  local name=$1; shift
  if done_run "$name"; then echo "skip $name"; return; fi
  echo "=== train $name $(date +%H:%M)"
  $PY -m src.train --config "$@" run_name="$name" > "$LOG/$name.log" 2>&1
}
evaluate() { [ "${TRAIN_ONLY:-0}" = 1 ] || [ -f "runs/$1/test/metrics.json" ] || $PY -m src.evaluate --run "runs/$1" 2>&1 | grep -v "it/s" | tail -2; }

E2_RUN=e2_cnn_augment_lr0.0003_bs64_wd0.0001   # selected v1 runs (Adam protocol)
E1_RUN=e1_cnn_scratch_lr0.0003_bs32_wd0.0001
E3_RUN=e3_resnet18_finetune_lr0.0003_bs64_wd0.0001
lr_of() { col "pv_$1_basic" lr; }
basic_run() { col "pv_$1_basic" run; }
bg_run() { echo "pv_$1_bg_lr$($PY -c "print(f'{float(\"$(lr_of $1)\"):g}')")_s${2:-42}"; }

if has 1; then
  for a in $ARCHS; do
    echo "=== sweep pv_${a}_basic $(date +%H:%M)"
    $PY -m src.sweep --config configs/v2_pretrained.yaml model=$a name=pv_${a}_basic > "$LOG/sweep_pv_${a}_basic.log" 2>&1
    echo "    best: $(basic_run $a)"
  done
fi

if has 2; then
  for a in $ARCHS; do
    train "$(bg_run $a)" configs/v2_pretrained.yaml model=$a name=pv_${a}_bg augment=bg lr=$(lr_of $a)
  done
  train pv_small_cnn_bg_s42 configs/e2_cnn_augment.yaml name=pv_small_cnn_bg augment=bg lr=3e-4 batch_size=64 weight_decay=1e-4
  # Transformer without pretraining: does a ViT need ImageNet on a 38k-image dataset?
  train pv_deit_small_scratch_s42 configs/v2_pretrained.yaml model=deit_small_scratch name=pv_deit_small_scratch \
        pretrained=false lr=5e-4 epochs=40 warmup_epochs=3 early_stop_patience=8
fi

pv_runs() {  # all PlantVillage runs to evaluate (v1 selected + v2 selected + optional seeds)
  echo "runs/$E1_RUN runs/$E2_RUN runs/$E3_RUN runs/pv_small_cnn_bg_s42 runs/pv_deit_small_scratch_s42"
  for a in $ARCHS; do
    echo "runs/$(basic_run $a) runs/$(bg_run $a)"
    if [ "${1:-}" = seeds ]; then for s in $SEEDS; do
      for r in "$(basic_run $a)_s$s" "$(bg_run $a $s)"; do [ -d "runs/$r" ] && echo "runs/$r"; done
    done; fi
  done
}
eval_pv() {
  local runs; runs=$(pv_runs "$@" | tr '\n' ' ')
  for r in $runs; do evaluate "$(basename $r)"; done
  $PY -m src.eval_plantdoc --plantdoc external/PlantDoc --out results/v2/plantdoc $runs > "$LOG/eval_plantdoc.log" 2>&1
  $PY -m src.bg_swap_test --out results/v2/bg_swap $runs > "$LOG/bg_swap.log" 2>&1
  $PY -m src.reliability --plantdoc-dir results/v2/plantdoc --out results/v2/reliability $runs > "$LOG/reliability.log" 2>&1
  $PY scripts/significance.py $runs > results/v2/pv_test_significance.txt
}
if has 3; then echo "=== phase 3 eval $(date +%H:%M)"; eval_pv; fi

if has 4; then
  for k in $FOLDS; do
    for a in small_cnn $ARCHS; do
      if [ $a = small_cnn ]; then
        lr=3e-4; inits="scratch:runs/none pv_basic:runs/$E2_RUN pv_bg:runs/pv_small_cnn_bg_s42"
      else
        lr=$(lr_of $a); inits="imagenet:runs/none pv_basic:runs/$(basic_run $a) pv_bg:runs/$(bg_run $a)"
      fi
      for item in $inits; do
        tag=${item%%:*}; src=${item#*:}
        init=null; [ "$src" != runs/none ] && init=$src/checkpoints/best.pt
        name=pd_${a}_${tag}_f$k
        train $name configs/v2_plantdoc.yaml model=$a name=$name splits_csv=data/plantdoc/fold$k.csv \
              lr=$lr init_from=$init init_tag=$tag fold=$k
        evaluate $name
      done
    done
  done
  [ "${TRAIN_ONLY:-0}" = 1 ] || $PY -m src.cv_summary --out results/v2/plantdoc_cv > "$LOG/cv_summary.log" 2>&1
fi

if has 5; then
  for s in $SEEDS; do
    for a in $ARCHS; do
      train "$(basic_run $a)_s$s" configs/v2_pretrained.yaml model=$a name=pv_${a}_basic lr=$(lr_of $a) seed=$s
      train "$(bg_run $a $s)" configs/v2_pretrained.yaml model=$a name=pv_${a}_bg augment=bg lr=$(lr_of $a) seed=$s
    done
  done
  if [ "${TRAIN_ONLY:-0}" != 1 ]; then echo "=== phase 5 eval $(date +%H:%M)"; eval_pv seeds; fi
fi

if has 6; then
  $PY -m src.eval_cross > "$LOG/eval_cross.log" 2>&1
  $PY -m src.summarize_v2 > "$LOG/summarize.log" 2>&1
fi
echo "=== pipeline finished $(date)"
