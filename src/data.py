from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .utils import seed_worker

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_transforms(train: bool, augment: bool | str | None, image_size: int = 224) -> T.Compose:
    """Build the image transforms for training (with optional augmentation) or evaluation."""
    ops = [T.Resize((image_size, image_size))]
    if train and augment not in (False, None, "none"):
        ops += [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        ]
    ops += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


class CSVImageDataset(Dataset):
    """Image dataset read from a splits table, with optional background randomization."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: str | Path,
        transform: Callable,
        bg_randomizer: Callable | None = None,
        segmap: dict[str, str] | None = None,
    ) -> None:
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.root = Path(data_root)
        self.transform = transform
        self.bg = bg_randomizer
        self.segmap = segmap or {}

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        if self.bg is not None and self.paths[i] in self.segmap:
            seg = Image.open(self.root / self.segmap[self.paths[i]])
            img = self.bg(img, seg)
        return self.transform(img), self.labels[i]


PlantVillageDataset = CSVImageDataset


def load_splits(splits_csv: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Load the splits table and the class names ordered by label index."""
    df = pd.read_csv(splits_csv)
    classes = df.drop_duplicates("label").sort_values("label")["label_name"].tolist()
    return df, classes


def subsample(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Keep a stratified fraction of the rows of each class."""
    if fraction >= 1:
        return df
    return df.groupby("label").sample(frac=fraction, random_state=seed).reset_index(drop=True)


def make_loader(df: pd.DataFrame, split: str, cfg: dict, train: bool) -> DataLoader:
    """Build the DataLoader for one split according to the config."""
    part = df[df["split"] == split].reset_index(drop=True)
    if train and cfg.get("train_fraction", 1.0) < 1:
        part = subsample(part, cfg["train_fraction"], cfg.get("seed", 42))
    bg = segmap = None
    if train and cfg.get("augment") == "bg":
        from .backgrounds import BackgroundRandomizer, load_segmap

        bg, segmap = BackgroundRandomizer(p=cfg.get("bg_p", 0.8)), load_segmap()
    ds = CSVImageDataset(
        part,
        cfg["data_root"],
        build_transforms(train, cfg.get("augment", False), cfg.get("image_size", 224)),
        bg,
        segmap,
    )
    g = torch.Generator()
    g.manual_seed(cfg.get("seed", 42))
    workers = cfg.get("num_workers", 8)
    return DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=train and len(ds) > cfg["batch_size"],
    )
