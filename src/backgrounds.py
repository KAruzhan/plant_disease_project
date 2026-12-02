from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEGMAP_CSV = PROJECT_ROOT / "data" / "pv_segmap.csv"
DTD_DIR = PROJECT_ROOT / "external" / "dtd"


def load_segmap(path: Path = SEGMAP_CSV) -> dict[str, str]:
    """Load the mapping from each PlantVillage image to its segmented (leaf-only) image."""
    df = pd.read_csv(path)
    return dict(zip(df["path"], df["seg_path"]))


def bg_paths(split: str = "trainval") -> list[str]:
    """List the DTD texture images of a split, sorted."""
    return sorted(str(p) for p in (DTD_DIR / split).glob("*.jpg"))


def leaf_mask(seg_img: Image.Image, threshold: int = 20, size: tuple[int, int] | None = None) -> np.ndarray:
    """Build a soft leaf mask in [0, 1] from a segmented image, keeping the largest leaf region."""
    seg_img = seg_img.convert("RGB")
    if size is not None and seg_img.size != tuple(size):
        seg_img = seg_img.resize(size, Image.BILINEAR)
    a = np.asarray(seg_img)
    m = a.max(2) > threshold
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_fill_holes(m)
    soft = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    return np.asarray(soft, dtype=np.float32) / 255.0


def random_crop_bg(bg: Image.Image, size: tuple[int, int], rng: random.Random) -> Image.Image:
    """Take a random square crop of a background, resize it and randomly flip it."""
    w, h = bg.size
    s = rng.uniform(0.4, 1.0) * min(w, h)
    x, y = rng.uniform(0, w - s), rng.uniform(0, h - s)
    bg = bg.crop((int(x), int(y), int(x + s), int(y + s))).resize(size, Image.BILINEAR)
    if rng.random() < 0.5:
        bg = bg.transpose(Image.FLIP_LEFT_RIGHT)
    return bg


def composite(fg: Image.Image, mask: np.ndarray, bg: Image.Image | tuple[int, int, int]) -> Image.Image:
    """Paste the masked leaf from fg onto a background image or solid colour."""
    f = np.asarray(fg.convert("RGB"), dtype=np.float32)
    if isinstance(bg, tuple):
        b = np.broadcast_to(np.array(bg, dtype=np.float32), f.shape)
    else:
        b = np.asarray(bg.convert("RGB").resize(fg.size), dtype=np.float32)
    m = mask[..., None]
    return Image.fromarray((f * m + b * (1 - m)).clip(0, 255).astype(np.uint8))


class BackgroundRandomizer:
    """Training augmentation that replaces the image background with a random texture or colour."""

    def __init__(self, p: float = 0.8, split: str = "trainval", solid_p: float = 0.15) -> None:
        self.p, self.solid_p = p, solid_p
        self.paths = bg_paths(split)
        assert self.paths, f"no background textures in {DTD_DIR / split}"

    def __call__(self, img: Image.Image, seg: Image.Image) -> Image.Image:
        rng = random
        if rng.random() >= self.p:
            return img
        mask = leaf_mask(seg, size=img.size)
        if rng.random() < self.solid_p:
            bg = tuple(rng.randint(0, 255) for _ in range(3))
        else:
            with Image.open(rng.choice(self.paths)) as b:
                bg = random_crop_bg(b.convert("RGB"), img.size, rng)
        return composite(img, mask, bg)


GRAY = (124, 116, 104)


def swap_background(img: Image.Image, seg: Image.Image, condition: str, idx: int, test_bgs: list[str]) -> Image.Image:
    """Apply a background-swap test condition (orig, black, gray, texture or leaf_removed) to an image."""
    if condition == "orig":
        return img
    mask = leaf_mask(seg, size=img.size)
    if condition == "black":
        return composite(img, mask, (0, 0, 0))
    if condition == "gray":
        return composite(img, mask, GRAY)
    if condition == "texture":
        rng = random.Random(idx)
        with Image.open(test_bgs[idx % len(test_bgs)]) as b:
            return composite(img, mask, random_crop_bg(b.convert("RGB"), img.size, rng))
    if condition == "leaf_removed":
        hard = ndimage.binary_dilation(mask > 0.5, iterations=6).astype(np.float32)
        return composite(img, 1 - hard, GRAY)
    raise ValueError(condition)


SWAP_CONDITIONS = ("orig", "black", "gray", "texture", "leaf_removed")
