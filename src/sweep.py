"""
python -m src.sweep --config configs/e1_cnn_scratch.yaml
python -m src.sweep --config configs/e3_resnet18_finetune.yaml epochs=10   # shorter sweep
"""

from __future__ import annotations

import argparse
import itertools
import json

import pandas as pd

from .train import run_name, train
from .utils import PROJECT_ROOT, load_config

GRID = {"lr": [1e-3, 3e-4], "batch_size": [32, 64], "weight_decay": [0.0, 1e-4]}


def main() -> None:
    """Run the grid search for one config."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    base = load_config(args.config, args.overrides)
    out = PROJECT_ROOT / base.get("output_dir", "runs") / f"{base['name']}_sweep.csv"
    grid = {**GRID, **base.get("grid", {})}  # a config may override the grid, e.g. grid: {lr: [1e-4]}
    rows = []
    for lr, bs, wd in itertools.product(grid["lr"], grid["batch_size"], grid["weight_decay"]):
        cfg = dict(base, lr=float(lr), batch_size=int(bs), weight_decay=float(wd), run_name=None)
        cfg.pop("grid", None)
        done = PROJECT_ROOT / cfg.get("output_dir", "runs") / run_name(cfg) / "val_summary.json"
        result = json.loads(done.read_text()) if done.exists() else train(cfg)  # resumable
        rows.append({"lr": lr, "batch_size": bs, "weight_decay": wd, **result})
        pd.DataFrame(rows).sort_values("best_val_macro_f1", ascending=False).to_csv(out, index=False)

    df = pd.read_csv(out)
    print(df.to_string(index=False))
    print(f"\nbest run: {df.iloc[0]['run']}  (saved table to {out})")


if __name__ == "__main__":
    main()
