from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm


def autocast(device: torch.device) -> torch.autocast:
    """Return a float16 autocast context on CUDA (disabled on CPU)."""
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: Callable,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    desc: str = "train",
    step_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    clip_grad: float | None = None,
) -> dict[str, float]:
    """Train the model for one epoch and return the mean loss and accuracy."""
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        if clip_grad:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(optimizer)
        scaler.update()
        if step_scheduler is not None:
            step_scheduler.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return {"loss": total_loss / n, "acc": correct / n}


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: Callable | None = None,
    desc: str = "eval",
    return_logits: bool = False,
) -> tuple:
    """Run the model over a loader and return labels, predictions, probabilities and loss (and logits)."""
    model.eval()
    ys, outs, total_loss, n = [], [], 0.0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with autocast(device):
            logits = model(x)
        if criterion is not None:
            total_loss += criterion(logits.float(), y).item() * y.size(0)
        n += y.size(0)
        ys.append(y.cpu())
        outs.append(logits.float().cpu())
    y_true = torch.cat(ys).numpy()
    z = torch.cat(outs)
    p = z.softmax(1).numpy()
    loss = total_loss / n if criterion is not None else float("nan")
    if return_logits:
        return y_true, p.argmax(1), p, loss, z.numpy()
    return y_true, p.argmax(1), p, loss


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return accuracy and macro-F1."""
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
