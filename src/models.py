from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 conv + BatchNorm + ReLU layers followed by 2x2 max pooling."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Small CNN trained from scratch, used as a baseline."""

    def __init__(
        self, num_classes: int, widths: tuple[int, ...] = (32, 64, 128, 256, 512), dropout: float = 0.3
    ) -> None:
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers.append(conv_block(c_in, w))
            c_in = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


TIMM_MODELS = {
    "convnext_tiny": ("convnext_tiny.fb_in1k", "cnn"),
    "deit_small": ("deit_small_patch16_224.fb_in1k", "transformer"),
    "deit_small_scratch": ("deit_small_patch16_224.fb_in1k", "transformer"),
    "swin_tiny": ("swin_tiny_patch4_window7_224.ms_in1k", "transformer"),
}
FAMILY = {
    "small_cnn": "cnn",
    "resnet18": "cnn",
    "resnet50": "cnn",
    "resnet50_v2": "cnn",
    **{k: v[1] for k, v in TIMM_MODELS.items()},
}


def build_model(
    name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3, drop_path: float = 0.1
) -> nn.Module:
    """Build a model by name, optionally with ImageNet weights, with a new classification head."""
    if name == "small_cnn":
        return SmallCNN(num_classes, dropout=dropout)
    if name in ("resnet18", "resnet50", "resnet50_v2"):
        ctor, w = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
            "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
            "resnet50_v2": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
        }[name]
        m = ctor(weights=w if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
        return m
    if name in TIMM_MODELS:
        import timm

        model_id, _ = TIMM_MODELS[name]
        if name.endswith("_scratch"):
            pretrained = False
        return timm.create_model(
            model_id, pretrained=pretrained, num_classes=num_classes, drop_rate=dropout, drop_path_rate=drop_path
        )
    raise ValueError(f"unknown model: {name}")


def head_module(model: nn.Module) -> nn.Module:
    """Return the classification head of a model."""
    if hasattr(model, "get_classifier"):  # timm
        return model.get_classifier()
    if hasattr(model, "fc"):  # torchvision ResNet
        return model.fc
    return model.head  # SmallCNN


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze every parameter outside the classification head."""
    head_ids = {id(p) for p in head_module(model).parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def load_backbone(model: nn.Module, ckpt_path: str | Path) -> list[str]:
    """Load matching backbone weights from a checkpoint and return the names of skipped parameters."""

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(set(own) - set(keep))
    head_ids = {id(p) for p in head_module(model).parameters()}
    head = {n for n, p in model.named_parameters() if id(p) in head_ids}
    unexpected = [k for k in skipped if k not in head and not k.endswith("num_batches_tracked")]
    if unexpected:
        raise ValueError(
            f"{ckpt_path} does not match this architecture: {len(unexpected)} non-head "
            f"tensors missing, e.g. {unexpected[:3]}"
        )
    model.load_state_dict(keep, strict=False)
    return skipped


def count_params(model: nn.Module) -> int:
    """Return the number of parameters of a model."""
    return sum(p.numel() for p in model.parameters())
