"""does better ImageNet pretraining explain the DeiT-S advantage over ResNet50?

python -m src.resnet50_control
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cv_summary import mcnemar
from .eval_cross import RUNS, SEEDS, pv_runs, restricted_argmax, score
from .utils import PROJECT_ROOT

R = PROJECT_ROOT / "results" / "v2"
OUT = R / "resnet50_control"
PAIRS = [("resnet50_v2", "resnet50"), ("resnet50_v2", "deit_small"), ("deit_small", "resnet50")]


def control_runs(augment: str) -> dict[int, str]:
    """Return the ResNet50 (IMAGENET1K_V2) control run for each seed."""
    sweep = pd.read_csv(RUNS / "pv_resnet50_v2_basic_sweep.csv").iloc[0]
    if augment == "bg":
        return {seed: f"pv_resnet50_v2_bg_lr{float(sweep['lr']):g}_s{seed}" for seed in SEEDS}
    return {seed: sweep["run"] + ("" if seed == 42 else f"_s{seed}") for seed in SEEDS}


def evaluate_run(model: str, seed: int, run: str, folder: Path) -> tuple[dict, np.ndarray]:
    """Return the metrics of one run and which PlantDoc images it got right."""
    predictions = pd.read_csv(folder / f"{run}_predictions.csv")
    logits = np.load(folder / f"{run}_logits.npy").astype(np.float32)
    y = predictions["true"].to_numpy()
    present = np.unique(y)
    metrics = json.loads((RUNS / run / "test" / "metrics.json").read_text())
    strict, restricted = logits.argmax(1), restricted_argmax(logits, present)
    row = {
        "model": model,
        "seed": seed,
        "run": run,
        "pv_test_acc": metrics["acc"],
        "pv_test_macro_f1": metrics["macro_f1"],
        **{f"pd_{k}_38way": v for k, v in score(y, strict, present).items()},
        **{f"pd_{k}_28way": v for k, v in score(y, restricted, present).items()},
    }
    return row, y == strict


def compare(augment: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare the ResNet50 control with ResNet50 and DeiT-Small for one augmentation setting."""
    runs = {"resnet50": pv_runs("resnet50", augment), "deit_small": pv_runs("deit_small", augment)}
    folders = {"resnet50": R / "plantdoc", "deit_small": R / "plantdoc", "resnet50_v2": OUT / "plantdoc"}
    runs["resnet50_v2"] = control_runs(augment)

    rows, hits = [], {}
    for model, by_seed in runs.items():
        for seed, run in by_seed.items():
            row, hit = evaluate_run(model, seed, run, folders[model])
            rows.append({"augment": augment, **row})
            hits[model, seed] = hit
    per_run = pd.DataFrame(rows)
    summary = per_run.drop(columns=["seed", "run"]).groupby(["augment", "model"], sort=False).agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    pairs = []
    for a, b in PAIRS:
        for seed in SEEDS:
            only_a, only_b, p = mcnemar(hits[a, seed], hits[b, seed])
            pairs.append(
                {
                    "augment": augment,
                    "a": a,
                    "b": b,
                    "seed": seed,
                    "acc_a": hits[a, seed].mean(),
                    "acc_b": hits[b, seed].mean(),
                    "only_a": only_a,
                    "only_b": only_b,
                    "p": p,
                }
            )
    return per_run, summary.reset_index(), pd.DataFrame(pairs)


def main() -> None:
    """Run the ResNet50 pretraining control and save the tables."""
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [compare(augment) for augment in ("basic", "bg")]
    per_run, summary, pairs = (pd.concat(p, ignore_index=True) for p in zip(*parts))
    per_run.to_csv(OUT / "per_run.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    print(summary.set_index(["augment", "model"]).round(4).T.to_string())
    print(pairs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
