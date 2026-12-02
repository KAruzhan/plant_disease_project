"""Tests for models, configuration, schedules and a short end-to-end training run."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models import SmallCNN, build_model, count_params, head_module, load_backbone, set_backbone_trainable
from src.train import cosine_with_warmup, make_optimizer, run_name, train
from src.utils import load_config, set_seed


def test_small_cnn_output_shape() -> None:
    model = SmallCNN(num_classes=5).eval()
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 5)
    assert count_params(model) > 1_000_000


def test_build_model_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("not_a_model", 3)


def test_resnet_head_matches_class_count() -> None:
    model = build_model("resnet18", 7, pretrained=False)
    assert head_module(model)[-1].out_features == 7


def test_resnet50_control_uses_the_resnet50_architecture() -> None:
    control = build_model("resnet50_v2", 7, pretrained=False)
    baseline = build_model("resnet50", 7, pretrained=False)
    assert count_params(control) == count_params(baseline)


def test_freezing_keeps_only_the_head_trainable() -> None:
    model = SmallCNN(num_classes=3)
    set_backbone_trainable(model, False)
    head = {id(p) for p in head_module(model).parameters()}
    assert all(p.requires_grad == (id(p) in head) for p in model.parameters())


def test_load_backbone_copies_features_and_resets_head(tmp_path: Path) -> None:
    source = SmallCNN(num_classes=38)
    path = tmp_path / "source.pt"
    torch.save({"model": source.state_dict()}, path)
    target = SmallCNN(num_classes=27)
    skipped = load_backbone(target, path)
    assert skipped == ["head.2.bias", "head.2.weight"] or set(skipped) == {"head.2.weight"}
    first = next(iter(source.state_dict()))
    assert torch.equal(source.state_dict()[first], target.state_dict()[first])


def test_config_overrides_parse_numbers(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("lr: 0.1\nname: base\n")
    config = load_config(path, ["lr=3e-4", "name=changed", "epochs=2"])
    assert config == {"lr": pytest.approx(3e-4), "name": "changed", "epochs": 2}


def test_set_seed_makes_random_sources_repeatable() -> None:
    def draw() -> tuple[float, float, float]:
        set_seed(123)
        return random.random(), float(np.random.random()), float(torch.rand(1))

    assert draw() == draw()


def test_run_name_marks_non_default_seed() -> None:
    config = {"name": "exp", "lr": 3e-4, "batch_size": 64, "weight_decay": 0.05, "seed": 43}
    assert run_name(config) == "exp_lr0.0003_bs64_wd0.05_s43"
    assert run_name({"run_name": "fixed"}) == "fixed"


def test_adamw_excludes_norms_and_biases_from_weight_decay() -> None:
    model = SmallCNN(num_classes=2)
    optimizer = make_optimizer(model, {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.05})
    decayed, undecayed = optimizer.param_groups
    assert decayed["weight_decay"] == 0.05
    assert undecayed["weight_decay"] == 0.0
    assert all(p.ndim > 1 for p in decayed["params"])
    assert all(p.ndim <= 1 for p in undecayed["params"])


def test_cosine_schedule_warms_up_then_decays_to_zero() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = cosine_with_warmup(optimizer, warmup_steps=2, total_steps=10)
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(10):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert rates[0] == pytest.approx(0.5)
    assert rates[1] == pytest.approx(1.0)
    assert rates[-1] == pytest.approx(0.0, abs=1e-9)


def test_short_training_run_learns_and_saves_outputs(tiny_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    root, csv = tiny_dataset
    config = {
        "name": "smoke",
        "run_name": "smoke",
        "model": "small_cnn",
        "pretrained": False,
        "augment": False,
        "splits_csv": str(csv),
        "data_root": str(root),
        "output_dir": str(tmp_path / "runs"),
        "image_size": 32,
        "seed": 42,
        "num_workers": 0,
        "epochs": 6,
        "early_stop_patience": 6,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "warmup_epochs": 1,
        "lr": 1e-3,
        "batch_size": 4,
        "weight_decay": 0.0,
    }
    summary = train(config)
    run = tmp_path / "runs" / "smoke"
    assert summary["best_val_acc"] == pytest.approx(1.0)
    assert (run / "checkpoints" / "best.pt").exists()
    assert json.loads((run / "val_summary.json").read_text())["run"] == "smoke"
    assert (run / "history.csv").exists()
