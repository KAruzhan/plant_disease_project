"""comparison table and learning curves
python -m src.compare runs/<e1 run> runs/<e2 run> runs/<e3 run> --out results/v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    """Compare runs in one table and plot their learning curves."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/v1")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for run in map(Path, args.runs):
        cfg = json.loads((run / "config.json").read_text())
        val = json.loads((run / "val_summary.json").read_text())
        row = {
            "experiment": cfg["name"],
            "model": cfg["model"],
            "augment": cfg["augment"],
            "lr": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "weight_decay": cfg["weight_decay"],
            "best_epoch": val["best_epoch"],
            "val_acc": val["best_val_acc"],
            "val_macro_f1": val["best_val_macro_f1"],
        }
        metrics_path = run / args.split / "metrics.json"
        if metrics_path.exists():
            m = json.loads(metrics_path.read_text())
            row[f"{args.split}_acc"], row[f"{args.split}_macro_f1"] = m["acc"], m["macro_f1"]
        rows.append(row)

        h = pd.read_csv(run / "history.csv")
        axes[0].plot(h["epoch"], h["train_loss"], "--", label=f"{cfg['name']} train")
        axes[0].plot(h["epoch"], h["val_loss"], label=f"{cfg['name']} val")
        axes[1].plot(h["epoch"], h["val_acc"], label=cfg["name"])
        axes[2].plot(h["epoch"], h["val_macro_f1"], label=cfg["name"])

    for ax, title in zip(axes, ["Loss", "Validation accuracy", "Validation macro-F1"]):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)

    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison.csv", index=False)
    (out / "comparison.md").write_text(
        table.to_markdown(index=False, floatfmt=".4f") if _has_tabulate() else table.to_string(index=False)
    )
    print(table.to_string(index=False))
    print(f"wrote {out}/comparison.csv and {out}/learning_curves.png")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
