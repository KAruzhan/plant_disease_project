"""Shared test fixtures: a tiny synthetic image dataset, so tests need no downloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> tuple[Path, Path]:
    # Create two easily separable classes and return the image root and split CSV
    root = tmp_path / "images"
    root.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    splits = ["train"] * 8 + ["val"] * 2 + ["test"] * 2
    for label, (name, color) in enumerate((("red", (220, 30, 30)), ("blue", (30, 30, 220)))):
        for i, split in enumerate(splits):
            noise = rng.integers(-15, 15, (32, 32, 3))
            pixels = np.clip(np.array(color) + noise, 0, 255).astype(np.uint8)
            path = f"{name}_{i}.png"
            Image.fromarray(pixels).save(root / path)
            rows.append({"path": path, "label_name": name, "label": label, "split": split})
    csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return root, csv
