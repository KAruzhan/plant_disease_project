"""Predict the class of leaf images with a trained run.

python -m src.predict --run runs/<run> path/to/leaf.jpg [more.jpg ...]
python -m src.predict --checkpoint artifacts/checkpoints/pd_swin_tiny.pt path/to/leaf.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .data import build_transforms
from .models import build_model
from .utils import get_device


def main() -> None:
    """Print the top-k predicted classes for each input image."""
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="run directory containing checkpoints/best.pt")
    source.add_argument("--checkpoint", help="path to an exported checkpoint")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    path = Path(args.checkpoint) if args.checkpoint else Path(args.run) / "checkpoints" / "best.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg, classes = ckpt["config"], ckpt["classes"]
    device = get_device()
    model = build_model(cfg["model"], len(classes), pretrained=False, dropout=cfg.get("dropout", 0.3))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tf = build_transforms(train=False, augment=False, image_size=cfg.get("image_size", 224))

    for path in args.images:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            p = model(x).softmax(1)[0].cpu()
        top = p.topk(args.topk)
        print(path)
        for prob, idx in zip(top.values, top.indices):
            print(f"  {prob:.3f}  {classes[idx]}")


if __name__ == "__main__":
    main()
