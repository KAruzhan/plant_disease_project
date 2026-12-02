#!/usr/bin/env python
"""
python scripts/download_data.py
python scripts/download_data.py --only plantdoc dtd
"""

from __future__ import annotations

import argparse
import io
import subprocess
import zipfile
from collections.abc import Iterable
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PLANTVILLAGE_REPO = "mohanty/PlantVillage"
PLANTVILLAGE_REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
PLANTVILLAGE_COLOR_IMAGES = 54305
PLANTDOC_URL = "https://github.com/pratikkayal/PlantDoc-Dataset.git"
PLANTDOC_REVISION = "5467f601"
DTD_REPO = "jxie/dtd"
DTD_REVISION = "3ee4f82"
DTD_FILES = {
    "train": "data/train-00000-of-00001-ebe06d6bffa9b3c3.parquet",
    "validation": "data/validation-00000-of-00001-4c0e2e1fd7fbd259.parquet",
    "test": "data/test-00000-of-00001-b49cbb6beb34aad1.parquet",
}
DTD_COUNTS = {"trainval": 3760, "test": 1880}
DTD_MAX_SIDE = 384
DTD_JPEG_QUALITY = 92


def count_files(folder: Path, pattern: str = "*") -> int:
    """Count files under a folder that match a glob pattern (0 if the folder is missing)."""
    return sum(1 for p in folder.rglob(pattern) if p.is_file()) if folder.exists() else 0


def download_plantvillage(root: Path) -> None:
    """Download and unzip PlantVillage at the pinned revision, then check the image count."""
    dest = root / "PlantVillage"
    if count_files(dest / "raw" / "color") >= PLANTVILLAGE_COLOR_IMAGES:
        print("PlantVillage: already complete")
        return
    snapshot_download(
        PLANTVILLAGE_REPO,
        repo_type="dataset",
        revision=PLANTVILLAGE_REVISION,
        local_dir=dest,
        allow_patterns=["data.zip", "leaf_grouping/*", "README.md"],
    )
    with zipfile.ZipFile(dest / "data.zip") as archive:
        archive.extractall(dest)
    found = count_files(dest / "raw" / "color")
    if found != PLANTVILLAGE_COLOR_IMAGES:
        raise RuntimeError(f"PlantVillage: expected {PLANTVILLAGE_COLOR_IMAGES} colour images, found {found}")
    print(f"PlantVillage: {found} colour images")


def download_plantdoc(root: Path) -> None:
    """Clone PlantDoc and check out the pinned revision."""
    dest = root / "external" / "PlantDoc"
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", PLANTDOC_URL, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", PLANTDOC_REVISION], check=True)
    print(f"PlantDoc: revision {PLANTDOC_REVISION}, {count_files(dest / 'train') + count_files(dest / 'test')} files")


def dtd_filename(split: str, index: int, label: int) -> str:
    """Build the file name for a DTD image from its split, index and label."""
    return f"{split}_{index:05d}_{label}.jpg"


def dtd_partition(split: str) -> str:
    """Map a DTD split to its output folder: 'test' or 'trainval'."""
    return "test" if split == "test" else "trainval"


def save_dtd_image(data: bytes, path: Path) -> None:
    """Decode a DTD image, shrink it to at most DTD_MAX_SIDE pixels and save it as JPEG."""
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
    rgb.thumbnail((DTD_MAX_SIDE, DTD_MAX_SIDE))
    rgb.save(path, quality=DTD_JPEG_QUALITY)


def iter_dtd_rows(parquet_file: str | Path) -> Iterable[tuple[int, bytes, int]]:
    """Yield (index, image bytes, label) for every row of a DTD parquet file."""
    table = pq.read_table(parquet_file, columns=["image", "label"])
    for index, row in enumerate(table.to_pylist()):
        yield index, row["image"]["bytes"], row["label"]


def download_dtd(root: Path) -> None:
    """Download the DTD texture images at the pinned revision and save them as JPEG files."""
    dest = root / "external" / "dtd"
    if all(count_files(dest / part, "*.jpg") == n for part, n in DTD_COUNTS.items()):
        print("DTD: already complete")
        return
    for split, filename in DTD_FILES.items():
        parquet_file = hf_hub_download(DTD_REPO, filename, repo_type="dataset", revision=DTD_REVISION)
        folder = dest / dtd_partition(split)
        folder.mkdir(parents=True, exist_ok=True)
        for index, data, label in iter_dtd_rows(parquet_file):
            save_dtd_image(data, folder / dtd_filename(split, index, label))
    for part, expected in DTD_COUNTS.items():
        found = count_files(dest / part, "*.jpg")
        if found != expected:
            raise RuntimeError(f"DTD {part}: expected {expected} images, found {found}")
    print(f"DTD: {DTD_COUNTS['trainval']} training and {DTD_COUNTS['test']} test textures")


DOWNLOADERS = {"plantvillage": download_plantvillage, "plantdoc": download_plantdoc, "dtd": download_dtd}


def main() -> None:
    """Download the datasets selected on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=sorted(DOWNLOADERS), default=sorted(DOWNLOADERS))
    parser.add_argument("--root", type=Path, default=ROOT, help="project folder that receives the datasets")
    args = parser.parse_args()
    for name in args.only:
        DOWNLOADERS[name](args.root)


if __name__ == "__main__":
    main()
