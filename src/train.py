from __future__ import annotations

import argparse
import math
import time

import pandas as pd
import torch
import torch.nn as nn

from .data import load_splits, make_loader
from .engine import predict, summary_metrics, train_one_epoch
from .models import build_model, count_params, load_backbone, set_backbone_trainable
from .utils import PROJECT_ROOT, get_device, load_config, save_json, set_seed


def run_name(cfg: dict) -> str:
    """Return the run name from the config."""
    if cfg.get("run_name"):
        return cfg["run_name"]
    name = f"{cfg['name']}_lr{cfg['lr']:g}_bs{cfg['batch_size']}_wd{cfg['weight_decay']:g}"
    return name + (f"_s{cfg['seed']}" if cfg.get("seed", 42) != 42 else "")


def make_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """Build Adam or AdamW (without weight decay on biases and norms) from the config."""
    if cfg.get("optimizer", "adam") == "adamw":
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
        groups = [{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=cfg["lr"])
    return torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def cosine_with_warmup(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay of the learning rate."""

    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def train(cfg: dict) -> dict:
    """Train a model from a config, save the best checkpoint and return the test metrics."""
    set_seed(cfg.get("seed", 42), cfg.get("deterministic", False))
    device = get_device()
    out_dir = PROJECT_ROOT / cfg.get("output_dir", "runs") / run_name(cfg)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    df, classes = load_splits(cfg["splits_csv"])
    cfg["num_classes"] = len(classes)
    save_json(cfg, out_dir / "config.json")

    train_loader = make_loader(df, "train", cfg, train=True)
    val_loader = make_loader(df, "val", cfg, train=False)

    model = build_model(
        cfg["model"], len(classes), cfg.get("pretrained", True), cfg.get("dropout", 0.3), cfg.get("drop_path", 0.1)
    )
    if cfg.get("init_from"):
        skipped = load_backbone(model, PROJECT_ROOT / cfg["init_from"])
        print(f"initialised from {cfg['init_from']} (re-initialised: {skipped})")
    model = model.to(device).to(memory_format=torch.channels_last)
    freeze_epochs = cfg.get("freeze_backbone_epochs", 0)
    if freeze_epochs > 0:
        set_backbone_trainable(model, False)
    print(
        f"{run_name(cfg)}: {cfg['model']} ({count_params(model) / 1e6:.2f}M params) on {device}; "
        f"train={len(train_loader.dataset)} val={len(val_loader.dataset)}"
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    optimizer = make_optimizer(model, cfg)
    scheduler = step_scheduler = None
    if cfg.get("scheduler", "plateau") == "cosine":
        steps = len(train_loader)
        step_scheduler = cosine_with_warmup(optimizer, int(cfg.get("warmup_epochs", 1) * steps), cfg["epochs"] * steps)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg.get("lr_factor", 0.1), patience=cfg.get("lr_patience", 2)
        )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_f1, best_epoch, bad_epochs, history = -1.0, 0, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        if freeze_epochs and epoch == freeze_epochs + 1:
            set_backbone_trainable(model, True)
            print("unfroze backbone")
        t0 = time.time()
        tr = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            f"ep{epoch} train",
            step_scheduler,
            cfg.get("clip_grad"),
        )
        y, yhat, _, val_loss = predict(model, val_loader, device, criterion, f"ep{epoch} val")
        val = summary_metrics(y, yhat)
        if scheduler is not None:
            scheduler.step(val_loss)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr["loss"],
            "train_acc": tr["acc"],
            "val_loss": val_loss,
            "val_acc": val["acc"],
            "val_macro_f1": val["macro_f1"],
            "seconds": time.time() - t0,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(
            f"ep {epoch:2d} | train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
            f"val loss {val_loss:.4f} acc {val['acc']:.4f} f1 {val['macro_f1']:.4f} | "
            f"lr {row['lr']:.1e} | {row['seconds']:.0f}s"
        )

        if val["macro_f1"] > best_f1 + cfg.get("min_delta", 1e-4):
            best_f1, best_epoch, bad_epochs = val["macro_f1"], epoch, 0
            torch.save(
                {"model": model.state_dict(), "classes": classes, "config": cfg, "epoch": epoch},
                out_dir / "checkpoints" / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.get("early_stop_patience", 5):
                print(f"early stopping at epoch {epoch}")
                break

    summary = {
        "run": run_name(cfg),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_acc": history[best_epoch - 1]["val_acc"],
        "epochs_run": len(history),
    }
    save_json(summary, out_dir / "val_summary.json")
    print(summary)
    return summary


def main() -> None:
    """Train a model from a config file with optional key=value overrides."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value overrides, e.g. lr=3e-4")
    args = ap.parse_args()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
