"""PlantVillage-trained models on PlantDoc field images.

python -m src.eval_plantdoc --plantdoc external/PlantDoc runs/<e1> runs/<e2> runs/<e3>
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from .data import build_transforms
from .engine import predict
from .evaluate import short
from .models import build_model
from .utils import get_device, save_json

PLANTDOC_TO_PV = {
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}


def index_plantdoc(root: Path, classes: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """List PlantDoc images with their PlantVillage labels and the unreadable files."""
    rows, bad = [], []
    for split in ("train", "test"):
        for d in sorted((root / split).iterdir()):
            if not d.is_dir():
                continue
            label = classes.index(PLANTDOC_TO_PV[d.name])
            for f in sorted(d.iterdir()):
                try:
                    with Image.open(f) as im:
                        im.verify()
                    rows.append({"path": str(f), "plantdoc_class": d.name, "label": label})
                except Exception:
                    bad.append(str(f))
    return pd.DataFrame(rows), bad


class FileDataset(Dataset):
    """Dataset of image paths and labels."""

    def __init__(self, df: pd.DataFrame, transform: Callable) -> None:
        self.paths, self.labels, self.transform = df["path"].tolist(), df["label"].tolist(), transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.transform(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def crop_of(name: str) -> str:
    """Return the crop part of a PlantVillage class name."""
    return name.split("___")[0]


def main() -> None:
    """Evaluate PlantVillage-trained runs zero-shot on PlantDoc and save predictions and metrics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--plantdoc", default="external/PlantDoc")
    ap.add_argument("--out", default="results/v1/plantdoc")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()

    first = torch.load(Path(args.runs[0]) / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    classes = first["classes"]
    df, bad = index_plantdoc(Path(args.plantdoc), classes)
    print(f"PlantDoc: {len(df)} readable images, {len(bad)} unreadable skipped, {df['label'].nunique()} classes")
    present = np.array(sorted(df["label"].unique()))
    crops = np.array([crop_of(c) for c in classes])

    clean = None
    index_csv = Path("data/plantdoc/index.csv")
    if index_csv.exists():  # clean flag from src.prepare_plantdoc
        idx = pd.read_csv(index_csv).set_index("path")["clean"]
        rel = [str(Path(p).relative_to(args.plantdoc)) + ".jpg" for p in df["path"]]
        clean = idx.reindex(rel).fillna(False).to_numpy(bool)
    loader = DataLoader(FileDataset(df, build_transforms(train=False, augment=False)), batch_size=64, num_workers=8)
    rows, correct, rng = [], {}, np.random.default_rng(42)
    boots = [rng.integers(0, len(df), len(df)) for _ in range(1000)]
    for run in map(Path, args.runs):
        ckpt = torch.load(run / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = build_model(cfg["model"], len(classes), pretrained=False, dropout=cfg.get("dropout", 0.3))
        model.load_state_dict(ckpt["model"])
        model = model.to(device).to(memory_format=torch.channels_last)
        name = run.name
        y, yhat, probs, _, logits = predict(model, loader, device, desc=name, return_logits=True)
        np.save(out / f"{name}_logits.npy", logits.astype(np.float16))

        restricted = present[probs[:, present].argmax(1)]
        hit = y == yhat
        correct[name] = hit
        acc_ci = np.percentile([hit[b].mean() for b in boots], [2.5, 97.5])
        rows.append(
            {
                "experiment": name,
                "model": cfg["model"],
                "augment": str(cfg.get("augment")),
                "n": len(y),
                "acc_38way": hit.mean(),
                "acc_38way_ci95": f"[{acc_ci[0]:.3f}, {acc_ci[1]:.3f}]",
                "acc_restricted": (restricted == y).mean(),
                "crop_acc": (crops[yhat] == crops[y]).mean(),
                "macro_f1": f1_score(y, yhat, labels=present, average="macro", zero_division=0),
                "pred_into_absent_classes": float((~np.isin(yhat, present)).mean()),
                "acc_clean": hit[clean].mean() if clean is not None else np.nan,
            }
        )
        pd.DataFrame(
            {
                "path": df["path"],
                "plantdoc_class": df["plantdoc_class"],
                "true": y,
                "pred": yhat,
                "pred_name": [classes[i] for i in yhat],
                "confidence": probs.max(1),
            }
        ).to_csv(out / f"{name}_predictions.csv", index=False)

        per_class = (
            pd.DataFrame({"plantdoc_class": df["plantdoc_class"], "hit": hit})
            .groupby("plantdoc_class")["hit"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "acc"})
        )
        per_class.to_csv(out / f"{name}_per_class.csv")

        cm = confusion_matrix(y, yhat, labels=range(len(classes)))[present]
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(present)), [short(classes[i]) for i in present], fontsize=7)
        ax.set_xticks(range(len(classes)), [short(c) for c in classes], rotation=90, fontsize=7)
        ax.set_xlabel("Predicted (38 PlantVillage classes)")
        ax.set_ylabel("True (PlantDoc class)")
        ax.set_title(f"{name} on PlantDoc: accuracy {hit.mean():.3f}")
        fig.tight_layout()
        fig.savefig(out / f"{name}_confusion.png", dpi=130)
        plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    lines = [table.to_string(index=False), "", "McNemar (exact), paired PlantDoc predictions:"]
    for a, b in combinations(correct, 2):
        oa, ob = int((correct[a] & ~correct[b]).sum()), int((~correct[a] & correct[b]).sum())
        p = binomtest(oa, oa + ob, 0.5).pvalue if oa + ob else 1.0
        lines.append(f"  {a} vs {b}: only {a} correct={oa}, only {b} correct={ob}, p={p:.2g}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    save_json({"unreadable": bad, "n": len(df)}, out / "data_info.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
