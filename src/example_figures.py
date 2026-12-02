"""qualitative figures for the report

``python -m src.example_figures`` (needs PlantVillage/, external/plantdoc_cache/ and external/dtd/).
"""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from .backgrounds import SWAP_CONDITIONS, bg_paths, composite, leaf_mask, load_segmap, random_crop_bg, swap_background

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "v2"
PV_ROOT = ROOT / "PlantVillage"
PD_ROOT = ROOT / "external" / "plantdoc_cache"


PAIRS = [
    ("Apple\nscab", "Apple___Apple_scab", "Apple Scab Leaf", 10),
    ("Corn\ncommon rust", "Corn_(maize)___Common_rust_", "Corn rust leaf", 13),
    ("Tomato\nlate blight", "Tomato___Late_blight", "Tomato leaf late blight", 13),
    ("Potato\nearly blight", "Potato___Early_blight", "Potato leaf early blight", 11),
]
SWAP_CLASS = "Tomato___Late_blight"
SWAP_TITLES = {
    "orig": "Original",
    "black": "Black",
    "gray": "Gray",
    "texture": "Unseen texture",
    "leaf_removed": "Leaf removed",
}


def square(im: Image.Image, size: int = 256) -> Image.Image:
    """Center-crop an image to a square and resize it."""
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size), Image.BICUBIC)


def first_test_image(splits: pd.DataFrame, label: str) -> str:
    """Return the path of the first test image of a class."""
    return splits[(splits.split == "test") & (splits.label_name == label)].path.iloc[0]


def fig_examples(splits: pd.DataFrame, pd_index: pd.DataFrame) -> None:
    """Plot matching PlantVillage and PlantDoc example images side by side."""
    fig, axes = plt.subplots(2, len(PAIRS), figsize=(3.5, 2.1))
    for j, (title, pv_cls, pd_cls, k) in enumerate(PAIRS):
        pv_img = Image.open(PV_ROOT / first_test_image(splits, pv_cls)).convert("RGB")
        pd_path = pd_index[(pd_index.label_name == pd_cls) & pd_index.clean].path.iloc[k]
        pd_img = Image.open(PD_ROOT / pd_path).convert("RGB")
        for i, im in enumerate((pv_img, pd_img)):
            ax = axes[i, j]
            ax.imshow(square(im))
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0, j].set_title(title, fontsize=6.5)
    axes[0, 0].set_ylabel("PlantVillage\n(lab)", fontsize=7)
    axes[1, 0].set_ylabel("PlantDoc\n(field)", fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.2)
    fig.savefig(OUT / "fig_examples.png", dpi=400)
    plt.close(fig)


def fig_swap_examples(splits: pd.DataFrame) -> None:
    """Plot one test image under every background-swap condition."""
    segmap = load_segmap()
    path = first_test_image(splits, SWAP_CLASS)
    img = Image.open(PV_ROOT / path).convert("RGB")
    seg = Image.open(PV_ROOT / segmap[path])
    test_bgs = bg_paths("test")
    panels = [(SWAP_TITLES[c], swap_background(img, seg, c, 0, test_bgs)) for c in SWAP_CONDITIONS]

    # One training view with background randomization (DTD train/val texture), for comparison.
    rng = random.Random(3)
    with Image.open(rng.choice(bg_paths("trainval"))) as b:
        bg = random_crop_bg(b.convert("RGB"), img.size, rng)
    panels.append(("bg training view", composite(img, leaf_mask(seg, size=img.size), bg)))

    fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.6))
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=7, pad=2)
        ax.axis("off")
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.8)
    fig.savefig(OUT / "fig_swap_examples.png", dpi=400)
    plt.close(fig)


def main() -> None:
    """Build the example-image figures for the report."""
    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    pd_index = pd.read_csv(ROOT / "data" / "plantdoc" / "index.csv")
    pd_index = pd_index[pd_index.clean.astype(str) == "True"]
    pd_index["clean"] = True
    fig_examples(splits, pd_index)
    fig_swap_examples(splits)
    print("wrote", OUT / "fig_examples.png", "and", OUT / "fig_swap_examples.png")


if __name__ == "__main__":
    main()
