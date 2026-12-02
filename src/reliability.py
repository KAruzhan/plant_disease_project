"""do  models know when they are wrong?

python -m src.reliability runs/<run> ... --plantdoc-dir results/v2/plantdoc --out results/v2/reliability
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.metrics import roc_auc_score, roc_curve

from .data import load_splits, make_loader
from .engine import predict
from .models import build_model
from .utils import get_device, save_json


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Return the expected calibration error."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def nll(logits: np.ndarray, y: np.ndarray) -> float:
    """Return the mean negative log-likelihood of the true labels."""
    return float(-log_softmax(logits, 1)[np.arange(len(y)), y].mean())


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Return the multi-class Brier score."""
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit the temperature that minimizes the NLL on the given logits."""
    z, t = torch.tensor(logits, dtype=torch.float64), torch.tensor(y)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def fpr_at_95tpr(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Return the false positive rate at 95% true positive rate for OOD detection."""
    lab = np.r_[np.ones(len(id_scores)), np.zeros(len(ood_scores))]
    fpr, tpr, _ = roc_curve(lab, np.r_[id_scores, ood_scores])
    return float(fpr[np.searchsorted(tpr, 0.95)])


def reliability_diagram(ax: plt.Axes, probs: np.ndarray, y: np.ndarray, title: str, bins: int = 15) -> None:
    """Plot a reliability diagram (accuracy vs confidence) on the given axes."""
    conf, hit = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    accs = [
        hit[(conf > lo) & (conf <= hi)].mean() if ((conf > lo) & (conf <= hi)).any() else np.nan
        for lo, hi in zip(edges[:-1], edges[1:])
    ]
    ax.bar(edges[:-1], accs, width=1 / bins, align="edge", edgecolor="k", alpha=0.7)
    ax.plot([0, 1], [0, 1], "r--", lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="accuracy", title=title)


def main() -> None:
    """Compute calibration and shift-detection metrics for each run and save the plots."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--plantdoc-dir", default="results/v2/plantdoc")
    ap.add_argument("--out", default="results/v2/reliability")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    rows = []
    for run in map(Path, args.runs):
        ckpt = torch.load(run / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
        cfg, classes = ckpt["config"], ckpt["classes"]
        model = build_model(cfg["model"], len(classes), pretrained=False, dropout=cfg.get("dropout", 0.3))
        model.load_state_dict(ckpt["model"])
        model = model.to(device).to(memory_format=torch.channels_last)
        df, _ = load_splits(cfg["splits_csv"])
        c = dict(cfg, batch_size=128)
        logits = {}
        for split in ("val", "test"):
            cache = run / f"{split}_logits.npz"
            if cache.exists():
                d = np.load(cache)
                logits[split] = (d["z"].astype(np.float64), d["y"])
            else:
                y, _, _, _, z = predict(
                    model,
                    make_loader(df, split, c, train=False),
                    device,
                    desc=f"{run.name}:{split}",
                    return_logits=True,
                )
                np.savez_compressed(cache, z=z, y=y)
                logits[split] = (z.astype(np.float64), y)
        pd_preds = pd.read_csv(Path(args.plantdoc_dir) / f"{run.name}_predictions.csv")
        logits["plantdoc"] = (
            np.load(Path(args.plantdoc_dir) / f"{run.name}_logits.npy").astype(np.float64),
            pd_preds["true"].to_numpy(),
        )

        T = fit_temperature(*logits["val"])
        row = {
            "run": run.name,
            "model": cfg["model"],
            "augment": str(cfg.get("augment")),
            "seed": cfg.get("seed", 42),
            "temperature": T,
        }
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for i, ds in enumerate(("test", "plantdoc")):
            z, y = logits[ds]
            for tag, zz in (("", z), ("_ts", z / T)):
                p = softmax(zz, 1)
                row[f"{ds}_ece{tag}"] = ece(p, y)
                row[f"{ds}_nll{tag}"] = nll(zz, y)
                row[f"{ds}_brier{tag}"] = brier(p, y)
            p = softmax(z / T, 1)
            row[f"{ds}_acc"] = float((p.argmax(1) == y).mean())
            row[f"{ds}_mean_conf_ts"] = float(p.max(1).mean())
            reliability_diagram(
                axes[i],
                p,
                y,
                f"{'PlantVillage test' if ds == 'test' else 'PlantDoc'} (ECE {row[f'{ds}_ece_ts']:.3f}, T={T:.2f})",
            )
        fig.suptitle(run.name, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"{run.name}_reliability.png", dpi=120)
        plt.close(fig)

        (zi, _), (zo, yo) = logits["test"], logits["plantdoc"]
        for score, f in (("msp", lambda z: softmax(z / T, 1).max(1)), ("energy", lambda z: logsumexp(z, 1))):  # noqa: B023
            si, so = f(zi), f(zo)
            row[f"auroc_{score}"] = float(roc_auc_score(np.r_[np.ones(len(si)), np.zeros(len(so))], np.r_[si, so]))
            row[f"fpr95_{score}"] = fpr_at_95tpr(si, so)
        conf, hit = softmax(zo / T, 1).max(1), zo.argmax(1) == yo
        order = np.argsort(-conf)
        for cov in (0.1, 0.2, 0.5):
            row[f"plantdoc_acc_at_{int(cov * 100)}pct_coverage"] = float(hit[order[: int(cov * len(hit))]].mean())
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    save_json({"note": "T fitted on PlantVillage val; AUROC: PlantVillage test (ID) vs PlantDoc"}, out / "README.json")


if __name__ == "__main__":
    main()
