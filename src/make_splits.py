"""70/15/15 train/val/test split
python -m src.make_splits --data-root PlantVillage --out data/splits.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def leaf_id_for(class_name: str, file_name: str, leaf_map: dict) -> str:
    """Return the leaf ID of an image so images of the same leaf share a group."""
    ident = file_name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    ident = ident.strip()
    suggestions = leaf_map.get(ident.lower().strip())
    if suggestions:
        if len(suggestions) == 1:
            return suggestions[0]
        for s in suggestions:
            if class_name in s:
                return s
    return f"fallback_{class_name}_{ident}"


def build_index(data_root: Path, variant: str) -> pd.DataFrame:
    """List PlantVillage images with their class, label and leaf ID."""
    with open(data_root / "leaf_grouping" / "leaf-map.json") as f:
        leaf_map = json.load(f)
    img_dir = data_root / "raw" / variant
    rows = []
    for class_dir in sorted(p for p in img_dir.iterdir() if p.is_dir()):
        for img in sorted(class_dir.iterdir()):
            if img.suffix.lower() in IMG_EXTS:
                rows.append(
                    {
                        "path": str(img.relative_to(data_root)),
                        "label_name": class_dir.name,
                        "leaf_id": leaf_id_for(class_dir.name, img.name, leaf_map),
                    }
                )
    df = pd.DataFrame(rows)
    classes = sorted(df["label_name"].unique())
    df["label"] = df["label_name"].map({c: i for i, c in enumerate(classes)})
    return df


def split(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Assign train/val/test splits, keeping images of the same leaf together."""
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["leaf_id"])):
        fold[idx] = k
    df = df.copy()
    df["split"] = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    return df


def main() -> None:
    """Build and save the PlantVillage train/val/test splits."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="PlantVillage")
    ap.add_argument("--variant", default="color", choices=["color", "grayscale", "segmented"])
    ap.add_argument("--out", default="data/splits.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    df = split(build_index(data_root, args.variant), args.seed)

    # Sanity checks: no leaf crosses splits.
    leaks = df.groupby("leaf_id")["split"].nunique().gt(1).sum()
    assert leaks == 0, f"{leaks} leaf ids appear in more than one split"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    n_fallback = df["leaf_id"].str.startswith("fallback_").sum()
    print(
        f"images: {len(df)}  classes: {df['label'].nunique()}  "
        f"leaf groups: {df['leaf_id'].nunique()}  unmatched images: {n_fallback}"
    )
    print(df["split"].value_counts(normalize=True).round(4).to_string())
    counts = df.pivot_table(index="label_name", columns="split", values="path", aggfunc="count")
    counts.to_csv(out.with_name("split_counts.csv"))
    print(f"wrote {out} and {out.with_name('split_counts.csv')}")


if __name__ == "__main__":
    main()
