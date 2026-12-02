"""
python -m src.prepare_masks   -> data/pv_segmap.csv
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .backgrounds import SEGMAP_CSV, leaf_mask
from .utils import PROJECT_ROOT

ROOT = PROJECT_ROOT / "PlantVillage"


def key(stem: str) -> str:
    """Return the part of a file name that identifies the image, without the class prefix."""
    return stem.split("___", 1)[-1]


def main() -> None:
    """Match each PlantVillage image to its segmented image and save the mapping."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "splits.csv")
    by_class = defaultdict(lambda: defaultdict(list))
    for f in (ROOT / "raw" / "segmented").rglob("*_final_masked.jpg"):
        by_class[f.parent.name][key(f.stem[: -len("_final_masked")])].append(f)

    rows, missing, ambiguous = [], 0, 0
    for p in df["path"]:
        cp = Path(p)
        direct = ROOT / "raw" / "segmented" / cp.parent.name / f"{cp.stem}_final_masked.jpg"
        if direct.exists():
            seg = direct
        else:
            cands = by_class[cp.parent.name].get(key(cp.stem), [])
            if len(cands) != 1:
                missing += len(cands) == 0
                ambiguous += len(cands) > 1
                continue
            seg = cands[0]
        rows.append({"path": p, "seg_path": str(seg.relative_to(ROOT))})
    out = pd.DataFrame(rows)

    # alignment check on a random sample
    diffs = []
    for _, r in out.sample(300, random_state=0).iterrows():
        c = np.asarray(Image.open(ROOT / r["path"]).convert("RGB"), dtype=np.float32)
        s_img = Image.open(ROOT / r["seg_path"])
        s = np.asarray(s_img.convert("RGB"), dtype=np.float32)
        m = leaf_mask(s_img) > 0.9
        diffs.append(np.abs(c - s)[m].mean() if m.any() else np.nan)
    diffs = np.array(diffs)
    out.to_csv(SEGMAP_CSV, index=False)
    print(
        f"matched {len(out)}/{len(df)} (missing {missing}, ambiguous {ambiguous}); "
        f"mean |colour - segmented| inside mask: median {np.nanmedian(diffs):.1f}, "
        f"95th pct {np.nanpercentile(diffs, 95):.1f} (0-255 scale); wrote {SEGMAP_CSV}"
    )
    leaf_frac = [leaf_mask(Image.open(ROOT / s)).mean() for s in out["seg_path"].sample(300, random_state=1)]
    print(f"leaf area fraction: median {np.median(leaf_frac):.2f}, 5th pct {np.percentile(leaf_frac, 5):.2f}")


if __name__ == "__main__":
    main()
