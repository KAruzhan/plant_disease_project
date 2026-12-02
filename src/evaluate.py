"""
python -m src.evaluate --run runs/e3_resnet18_finetune_lr0.0003_bs64_wd0
python -m src.evaluate --run <run> --split val     # for error analysis without touching test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from .data import load_splits, make_loader
from .engine import predict, summary_metrics
from .models import build_model
from .utils import get_device, save_json


def short(name: str) -> str:
    """Shorten a class name for plot labels."""
    if "___" not in name:  # PlantDoc class names
        return name
    crop, disease = name.split("___")
    return f"{crop.split('_')[0].split(',')[0]}: {disease.replace('_', ' ').strip()}"


def plot_confusion(cm: np.ndarray, classes: list[str], path: str | Path) -> None:
    """Plot a row-normalized confusion matrix and save it."""
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    labels = [short(c) for c in classes]
    ax.set_xticks(range(len(classes)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] and (i != j or cmn[i, j] < 0.995):
                ax.text(
                    j, i, cm[i, j], ha="center", va="center", fontsize=5, color="white" if cmn[i, j] > 0.5 else "black"
                )
    fig.colorbar(im, fraction=0.046, pad=0.04, label="Row-normalized rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_misclassified(
    df: pd.DataFrame, data_root: str | Path, classes: list[str], path: str | Path, n: int = 24
) -> None:
    """Plot the most confident misclassified images and save the grid."""
    wrong = df[df["true"] != df["pred"]].sort_values("confidence", ascending=False).head(n)
    if wrong.empty:
        return
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.4))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), wrong.iterrows()):
        ax.imshow(Image.open(Path(data_root) / r["path"]).convert("RGB"))
        ax.set_title(
            f"T: {short(classes[r['true']])}\nP: {short(classes[r['pred']])} ({r['confidence']:.2f})", fontsize=7
        )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Evaluate a run's best checkpoint on a split and save metrics, predictions and plots."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing checkpoints/best.pt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    run = Path(args.run)
    ckpt = torch.load(run / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    cfg, classes = ckpt["config"], ckpt["classes"]
    cfg = dict(cfg, batch_size=args.batch_size)
    device = get_device()

    model = build_model(cfg["model"], len(classes), pretrained=False, dropout=cfg.get("dropout", 0.3))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).to(memory_format=torch.channels_last)

    df, _ = load_splits(cfg["splits_csv"])
    loader = make_loader(df, args.split, cfg, train=False)
    y, yhat, probs, _ = predict(model, loader, device, desc=args.split)

    out = run / args.split
    out.mkdir(exist_ok=True)
    metrics = summary_metrics(y, yhat)
    metrics.update({"split": args.split, "n": int(len(y)), "best_epoch": ckpt["epoch"], "run": run.name})
    save_json(metrics, out / "metrics.json")

    report = classification_report(
        y, yhat, labels=range(len(classes)), target_names=classes, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.to_csv(out / "per_class.csv")

    cm = confusion_matrix(y, yhat, labels=range(len(classes)))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / "confusion_matrix.csv")
    plot_confusion(cm, classes, out / "confusion_matrix.png")

    off = [
        (classes[i], classes[j], int(cm[i, j]))
        for i in range(len(classes))
        for j in range(len(classes))
        if i != j and cm[i, j]
    ]
    pd.DataFrame(sorted(off, key=lambda t: -t[2]), columns=["true", "pred", "count"]).to_csv(
        out / "top_confusions.csv", index=False
    )

    split_df = df[df["split"] == args.split].reset_index(drop=True)
    preds = pd.DataFrame({"path": split_df["path"], "true": y, "pred": yhat, "confidence": probs.max(1)})
    preds.to_csv(out / "predictions.csv", index=False)
    plot_misclassified(preds, cfg["data_root"], classes, out / "misclassified.png")

    print(
        f"{run.name} [{args.split}]  acc={metrics['acc']:.4f}  macro-F1={metrics['macro_f1']:.4f}  "
        f"errors={int((y != yhat).sum())}/{len(y)}"
    )
    print(f"results in {out}")


if __name__ == "__main__":
    main()
