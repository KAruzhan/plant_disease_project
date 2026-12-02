"""
python -m src.bg_swap_test runs/<run> [runs/<run> ...] --out results/v2/bg_swap
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from .backgrounds import SWAP_CONDITIONS, bg_paths, load_segmap, swap_background
from .data import build_transforms
from .engine import predict
from .models import build_model
from .utils import get_device


class SwapDataset(Dataset):
    """PlantVillage test images with their background replaced according to a swap condition."""

    def __init__(
        self, df: pd.DataFrame, root: str | Path, segmap: dict[str, str], condition: str, transform: Callable
    ) -> None:
        self.paths, self.labels = df["path"].tolist(), df["label"].tolist()
        self.root, self.segmap, self.cond, self.tf = Path(root), segmap, condition, transform
        self.test_bgs = bg_paths("test")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        if self.cond != "orig":
            seg = Image.open(self.root / self.segmap[self.paths[i]])
            img = swap_background(img, seg, self.cond, i, self.test_bgs)
        return self.tf(img), self.labels[i]


def load_run(run: str | Path, n_classes: int, device: torch.device) -> tuple[nn.Module, dict]:
    """Load the best checkpoint of a run and return the model and its config."""
    ckpt = torch.load(Path(run) / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    m = build_model(cfg["model"], n_classes, pretrained=False, dropout=cfg.get("dropout", 0.3))
    m.load_state_dict(ckpt["model"])
    return m.to(device).to(memory_format=torch.channels_last), cfg


def main() -> None:
    """Evaluate runs under each background-swap condition and save the accuracy tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/v2/bg_swap")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--conditions", nargs="+", default=list(SWAP_CONDITIONS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()

    df = pd.read_csv(args.splits)
    test = df[df["split"] == "test"].reset_index(drop=True)
    segmap = load_segmap()
    n_classes = df["label"].nunique()
    tf = build_transforms(train=False, augment=False)
    loaders = {
        c: DataLoader(SwapDataset(test, "PlantVillage", segmap, c, tf), batch_size=128, num_workers=12)
        for c in args.conditions
    }

    rows = []
    for run in map(Path, args.runs):
        model, cfg = load_run(run, n_classes, device)
        hits = {}
        for cond, loader in loaders.items():
            y, yhat, probs, _ = predict(model, loader, device, desc=f"{run.name}:{cond}")
            hits[cond] = y == yhat
            rows.append(
                {
                    "run": run.name,
                    "model": cfg["model"],
                    "augment": str(cfg.get("augment")),
                    "seed": cfg.get("seed", 42),
                    "condition": cond,
                    "acc": hits[cond].mean(),
                    "macro_f1": f1_score(y, yhat, average="macro"),
                    "mean_conf": probs.max(1).mean(),
                }
            )
            pd.DataFrame({"path": test["path"], "true": y, "pred": yhat, "conf": probs.max(1)}).to_csv(
                out / f"{run.name}_{cond}_predictions.csv", index=False
            )
        for cond in hits:  # McNemar vs. the original background
            if cond == "orig":
                continue
            a, b = int((hits["orig"] & ~hits[cond]).sum()), int((~hits["orig"] & hits[cond]).sum())
            rows[-len(hits) + list(hits).index(cond)]["p_vs_orig"] = binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
        print(pd.DataFrame(rows[-len(hits) :]).to_string(index=False))

    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    wide = table.pivot_table(index=["run", "model", "augment"], columns="condition", values="acc")
    wide = wide[[c for c in args.conditions if c in wide.columns]]
    wide.to_csv(out / "summary_wide.csv")
    print(wide.round(4).to_string())


if __name__ == "__main__":
    main()
