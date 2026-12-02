"""Tests for splitting, class mapping, background compositing and duplicate detection."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.backgrounds import composite, leaf_mask, swap_background
from src.data import build_transforms, subsample
from src.eval_plantdoc import PLANTDOC_TO_PV, crop_of
from src.make_splits import leaf_id_for, split
from src.prepare_plantdoc import UnionFind, phash


def load_downloader() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def leaf_image() -> Image.Image:
    pixels = np.zeros((64, 64, 3), dtype=np.uint8)
    pixels[16:48, 16:48] = (40, 180, 40)
    pixels[30:34, 30:34] = 0
    return Image.fromarray(pixels)


def test_leaf_id_uses_map_and_falls_back() -> None:
    leaf_map = {"abc 1": ["Tomato___healthy/leaf7"]}
    assert leaf_id_for("Tomato___healthy", "uuid___ABC 1.JPG", leaf_map) == "Tomato___healthy/leaf7"
    assert leaf_id_for("Tomato___healthy", "uuid___other.JPG", leaf_map).startswith("fallback_")


def test_split_keeps_each_leaf_in_one_split() -> None:
    n = 2000
    df = pd.DataFrame({"label": np.arange(n) % 4, "leaf_id": [f"leaf{i // 4}" for i in range(n)]})
    result = split(df, seed=42)
    assert result.groupby("leaf_id")["split"].nunique().max() == 1
    fractions = result["split"].value_counts(normalize=True)
    assert abs(fractions["train"] - 0.70) < 0.03
    assert abs(fractions["val"] - 0.15) < 0.03
    assert abs(fractions["test"] - 0.15) < 0.03


def test_split_is_reproducible() -> None:
    df = pd.DataFrame({"label": np.arange(400) % 4, "leaf_id": [f"leaf{i}" for i in range(400)]})
    pd.testing.assert_series_equal(split(df, 42)["split"], split(df, 42)["split"])


def test_plantdoc_mapping_is_one_to_one() -> None:
    assert len(PLANTDOC_TO_PV) == 28
    assert len(set(PLANTDOC_TO_PV.values())) == 28
    assert all("___" in name for name in PLANTDOC_TO_PV.values())
    assert crop_of("Tomato___Late_blight") == "Tomato"


def test_leaf_mask_fills_dark_lesions() -> None:
    mask = leaf_mask(leaf_image())
    assert mask[32, 32] > 0.9
    assert mask[2, 2] < 0.1


def test_composite_keeps_leaf_and_replaces_background() -> None:
    image = Image.new("RGB", (8, 8), (10, 200, 10))
    mask = np.zeros((8, 8), dtype=np.float32)
    mask[:, :4] = 1
    result = np.asarray(composite(image, mask, (255, 0, 0)))
    assert tuple(result[0, 0]) == (10, 200, 10)
    assert tuple(result[0, 7]) == (255, 0, 0)


def test_leaf_removed_hides_the_leaf() -> None:
    color = Image.new("RGB", (64, 64), (200, 200, 200))
    removed = np.asarray(swap_background(color, leaf_image(), "leaf_removed", 0, []))
    assert tuple(removed[32, 32]) == (124, 116, 104)
    assert tuple(removed[1, 1]) == (200, 200, 200)


def test_eval_transform_shape_and_determinism() -> None:
    image = Image.new("RGB", (100, 80), (120, 90, 60))
    transform = build_transforms(train=False, augment=False, image_size=48)
    first, second = transform(image), transform(image)
    assert first.shape == (3, 48, 48)
    assert torch.equal(first, second)


def test_subsample_is_stratified() -> None:
    df = pd.DataFrame({"label": [0] * 100 + [1] * 20})
    counts = subsample(df, 0.5, seed=1)["label"].value_counts()
    assert counts[0] == 50
    assert counts[1] == 10


def test_phash_matches_resized_copy_and_differs_from_other_image() -> None:
    rng = np.random.default_rng(0)
    a = Image.fromarray(rng.integers(0, 255, (8, 8), dtype=np.uint8)).resize((128, 128))
    b = a.resize((64, 64))
    c = Image.fromarray(rng.integers(0, 255, (8, 8), dtype=np.uint8)).resize((128, 128))
    assert bin(phash(a) ^ phash(b)).count("1") <= 6
    assert bin(phash(a) ^ phash(c)).count("1") > 6


def test_union_find_groups_elements() -> None:
    groups = UnionFind(4)
    groups.union(0, 1)
    groups.union(1, 2)
    assert groups.find(0) == groups.find(2)
    assert groups.find(3) != groups.find(0)


def test_dtd_file_names_match_the_study_layout() -> None:
    downloader = load_downloader()
    assert downloader.dtd_filename("validation", 12, 46) == "validation_00012_46.jpg"
    assert downloader.dtd_partition("train") == downloader.dtd_partition("validation") == "trainval"
    assert downloader.dtd_partition("test") == "test"
