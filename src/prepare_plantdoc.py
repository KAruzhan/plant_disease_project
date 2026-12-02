"""
python -m src.prepare_plantdoc --plantdoc external/PlantDoc
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

from .eval_plantdoc import PLANTDOC_TO_PV
from .utils import PROJECT_ROOT, save_json

CACHE = PROJECT_ROOT / "external" / "plantdoc_cache"
OUT = PROJECT_ROOT / "data" / "plantdoc"


def phash(img: Image.Image) -> int:
    """Compute a 64-bit perceptual hash of an image."""
    a = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float32)
    d = dctn(a, norm="ortho")[:8, :8].ravel()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def process(args: tuple[str, str]) -> tuple[str, str | None, int | None]:
    """Copy a resized image and return its path, MD5 hash and perceptual hash (None if unreadable)."""
    src, dst = args
    try:
        raw = Path(src).read_bytes()
        with Image.open(src) as im:
            im = im.convert("RGB")
            h = phash(im)
            im.thumbnail((512, 512))
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, quality=95)
        return src, hashlib.md5(raw).hexdigest(), h
    except Exception:
        return src, None, None


class UnionFind:
    """Union-find structure for grouping near-duplicate images."""

    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def main() -> None:
    """Clean PlantDoc, group near-duplicates and build the cross-validation folds."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantdoc", default="external/PlantDoc")
    ap.add_argument("--hamming", type=int, default=6)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    root = Path(args.plantdoc)

    jobs, meta = [], []
    for split in ("train", "test"):
        for d in sorted(p for p in (root / split).iterdir() if p.is_dir()):
            for f in sorted(d.iterdir()):
                rel = Path(split) / d.name / (f.name + ".jpg")
                jobs.append((str(f), str(CACHE / rel)))
                meta.append({"path": str(rel), "label_name": d.name, "official_split": split})
    with ProcessPoolExecutor(16) as ex:
        res = list(ex.map(process, jobs, chunksize=16))
    df = pd.DataFrame(meta)
    df["md5"] = [r[1] for r in res]
    df["phash"] = [r[2] for r in res]
    unreadable = df[df["md5"].isna()]["path"].tolist()
    df = df.dropna(subset=["md5"]).reset_index(drop=True)
    df["phash"] = df["phash"].astype(object)

    # near-duplicate groups
    hashes = np.array([int(h) for h in df["phash"]], dtype=np.uint64)
    uf = UnionFind(len(df))
    for i in range(len(df)):
        x = np.bitwise_xor(hashes[i + 1 :], hashes[i])
        dist = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
        for j in np.nonzero(dist <= args.hamming)[0]:
            uf.union(i, i + 1 + int(j))
    for j in df.groupby("md5").indices.values():  # exact duplicates
        for k in j[1:]:
            uf.union(int(j[0]), int(k))
    df["group"] = [uf.find(i) for i in range(len(df))]

    sizes = df.groupby("group").size()
    dup_groups = sizes[sizes > 1]
    g_classes = df.groupby("group")["label_name"].nunique()
    g_splits = df.groupby("group")["official_split"].nunique()
    test = df[df["official_split"] == "test"]
    leaked_test = int(test["group"].isin(g_splits[g_splits > 1].index).sum())
    stats = {
        "images": len(df),
        "unreadable": unreadable,
        "hamming_threshold": args.hamming,
        "exact_duplicate_images": int(df.duplicated("md5").sum()),
        "groups": int(df["group"].nunique()),
        "images_in_duplicate_groups": int(dup_groups.sum()),
        "duplicate_groups_with_conflicting_labels": int((g_classes > 1).sum()),
        "official_test_images": len(test),
        "official_test_images_with_duplicate_in_train": leaked_test,
    }

    counts = df["label_name"].value_counts()
    df["clean"] = ~df["group"].isin(g_classes[g_classes > 1].index) & df["label_name"].isin(counts[counts >= 10].index)
    clean = df[df["clean"]].reset_index(drop=True)
    stats["clean_images"] = len(clean)
    stats["dropped_classes"] = sorted(counts[counts < 10].index)

    # label space: clean PlantDoc classes, ordered by PlantVillage name (stable, documented)
    classes = sorted(clean["label_name"].unique(), key=lambda c: PLANTDOC_TO_PV[c])
    clean["label"] = clean["label_name"].map({c: i for i, c in enumerate(classes)})
    clean["pv_label_name"] = clean["label_name"].map(PLANTDOC_TO_PV)
    stats["clean_classes"] = len(classes)

    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    clean["fold"] = -1
    for k, (_, idx) in enumerate(sgkf.split(clean, clean["label"], clean["group"])):
        clean.loc[idx, "fold"] = k
    OUT.mkdir(parents=True, exist_ok=True)
    df = df.merge(clean[["path", "fold"]], on="path", how="left")
    df["fold"] = df["fold"].fillna(-1).astype(int)
    df.drop(columns=["phash"]).to_csv(OUT / "index.csv", index=False)
    for k in range(args.folds):
        split = np.where(clean["fold"] == k, "test", np.where(clean["fold"] == (k + 1) % args.folds, "val", "train"))
        f = clean.assign(split=split)[["path", "label_name", "label", "split", "group", "pv_label_name"]]
        f.to_csv(OUT / f"fold{k}.csv", index=False)
        assert not set(f[f.split == "test"].group) & set(f[f.split != "test"].group)
    stats["fold_sizes"] = clean["fold"].value_counts().sort_index().tolist()
    stats["min_class_count"] = int(clean["label"].value_counts().min())
    save_json(stats, OUT / "duplicates.json")
    print(stats)


if __name__ == "__main__":
    main()
