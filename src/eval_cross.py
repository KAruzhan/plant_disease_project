"""train on one dataset, test on the other, on one shared label space

python -m src.eval_cross
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .data import CSVImageDataset, build_transforms
from .engine import predict
from .eval_plantdoc import PLANTDOC_TO_PV
from .models import FAMILY, build_model
from .utils import PROJECT_ROOT, get_device

RUNS = PROJECT_ROOT / "runs"
R = PROJECT_ROOT / "results/v2"
MODELS = ["resnet18", "resnet50", "convnext_tiny", "deit_small", "swin_tiny"]
PAIRS = [("resnet50", "deit_small"), ("convnext_tiny", "swin_tiny")]
SEEDS = (42, 43, 44)
FOLDS = range(5)


def pv_runs(model: str, augment: str) -> dict[int, str]:
    """Return the PlantVillage run name for each seed of a model and augmentation setting."""
    best = pd.read_csv(RUNS / f"pv_{model}_basic_sweep.csv").iloc[0]
    if augment == "basic":
        return {s: best["run"] + ("" if s == 42 else f"_s{s}") for s in SEEDS}
    return {s: f"pv_{model}_bg_lr{float(best['lr']):g}_s{s}" for s in SEEDS}


def score(y: np.ndarray, pred: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Return accuracy and macro-F1 over the given labels."""
    return {
        "acc": float((y == pred).mean()),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
    }


def restricted_argmax(z: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Take the argmax over the allowed classes only."""
    return allowed[z[:, allowed].argmax(1)]


def load_pv_test() -> tuple[pd.DataFrame, list[str]]:
    """Load the PlantVillage test split and the class names."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "splits.csv")
    classes = df.drop_duplicates("label").sort_values("label")["label_name"].tolist()
    return df[df["split"] == "test"].reset_index(drop=True), classes


def load_plantdoc_zero_shot(run: str, clean_paths: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load saved PlantDoc logits and labels of a PlantVillage run and mark the clean images."""
    p = pd.read_csv(R / "plantdoc" / f"{run}_predictions.csv")
    z = np.load(R / "plantdoc" / f"{run}_logits.npy").astype(np.float32)
    rel = [str(Path(x).relative_to("external/PlantDoc")) + ".jpg" for x in p["path"]]
    return z, p["true"].to_numpy(), np.array([r in clean_paths for r in rel]), rel


def pd_to_pv_logits(
    run: str, test: pd.DataFrame, device: torch.device, cache_dir: Path, batch_size: int = 128
) -> tuple[np.ndarray, list[str]]:
    """Compute (or load cached) logits of a PlantDoc-trained run on the PlantVillage test set."""
    cache = cache_dir / f"pd2pv_{run}.npz"
    ckpt = torch.load(RUNS / run / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    if cache.exists():
        return np.load(cache)["z"], ckpt["classes"]
    cfg = ckpt["config"]
    model = build_model(cfg["model"], len(ckpt["classes"]), pretrained=False, dropout=cfg.get("dropout", 0.3))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).to(memory_format=torch.channels_last)
    ds = CSVImageDataset(test, PROJECT_ROOT / "PlantVillage", build_transforms(train=False, augment=False))
    loader = DataLoader(ds, batch_size=batch_size, num_workers=8, pin_memory=True)
    *_, z = predict(model, loader, device, desc=run, return_logits=True)
    np.savez_compressed(cache, z=z.astype(np.float32))
    return z, ckpt["classes"]


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar test; return how many items only a and only b got right, and the p-value."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return only_a, only_b, binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0


def main() -> None:
    """Build the cross-domain grid: every model, training domain and test domain, with paired tests."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "cross").mkdir(parents=True, exist_ok=True)
    device = get_device()

    test_all, pv_classes = load_pv_test()
    pv_index = {c: i for i, c in enumerate(pv_classes)}
    index = pd.read_csv(PROJECT_ROOT / "data" / "plantdoc" / "index.csv")
    clean = index[index["clean"]]
    clean_paths = set(clean["path"])
    shared_names = sorted({PLANTDOC_TO_PV[c] for c in clean["label_name"].unique()})
    shared = np.array(sorted(pv_index[c] for c in shared_names))
    assert len(shared) == 27, len(shared)
    in_shared = test_all["label"].isin(shared).to_numpy()
    print(
        f"PlantVillage test: {in_shared.sum()} of {len(test_all)} images in the 27 shared classes; "
        f"PlantDoc clean: {len(clean)} images"
    )

    rows, zero_shot, hits = [], [], {}

    def add(
        model: str,
        train: str,
        test: str,
        unit: int,
        run: str,
        y: np.ndarray,
        pred_shared: np.ndarray,
        pred_strict: np.ndarray,
    ) -> None:
        for mode, pred in (("shared", pred_shared), ("strict", pred_strict)):
            rows.append(
                {
                    "model": model,
                    "family": FAMILY[model],
                    "train": train,
                    "test": test,
                    "mode": mode,
                    "unit": unit,
                    "run": run,
                    "n": len(y),
                    **score(y, pred, shared),
                }
            )
        hits[model, train, test, unit] = y == pred_shared

    for model in MODELS:
        for augment in ("basic", "bg"):
            train = f"PV-{augment}"
            for seed, run in pv_runs(model, augment).items():
                d = np.load(RUNS / run / "test_logits.npz")
                z, y = d["z"], d["y"]
                assert (y == test_all["label"].to_numpy()).all(), run
                add(
                    model,
                    train,
                    "PV",
                    seed,
                    run,
                    y[in_shared],
                    restricted_argmax(z[in_shared], shared),
                    z[in_shared].argmax(1),
                )

                z, y, is_clean, _ = load_plantdoc_zero_shot(run, clean_paths)
                assert is_clean.sum() == len(clean), run
                add(
                    model,
                    train,
                    "PD",
                    seed,
                    run,
                    y[is_clean],
                    restricted_argmax(z[is_clean], shared),
                    z[is_clean].argmax(1),
                )

                present = np.unique(y)
                zero_shot.append(
                    {
                        "model": model,
                        "family": FAMILY[model],
                        "augment": augment,
                        "seed": seed,
                        "run": run,
                        "n": len(y),
                        **{f"{k}_38way": v for k, v in score(y, z.argmax(1), present).items()},
                        **{f"{k}_28way": v for k, v in score(y, restricted_argmax(z, present), present).items()},
                    }
                )

        for fold in FOLDS:
            run = f"pd_{model}_imagenet_f{fold}"
            # PD -> PD: the fold's own held-out images, labels translated to PlantVillage indices
            z, pd_classes = pd_to_pv_logits(run, test_all[in_shared].reset_index(drop=True), device, out / "cross")
            to_pv = np.array([pv_index[PLANTDOC_TO_PV[c]] for c in pd_classes])
            assert sorted(to_pv) == sorted(shared), run
            p = pd.read_csv(RUNS / run / "test" / "predictions.csv")
            y, pred = to_pv[p["true"].to_numpy()], to_pv[p["pred"].to_numpy()]
            add(model, "PD", "PD", fold, run, y, pred, pred)
            # PD -> PV: reverse cross-test on the shared-class PlantVillage test images
            y = test_all.loc[in_shared, "label"].to_numpy()
            pred = to_pv[z.argmax(1)]
            add(model, "PD", "PV", fold, run, y, pred, pred)
        print(f"finished {model}")

    per_run = pd.DataFrame(rows)
    per_run.to_csv(out / "cross_per_run.csv", index=False)
    grid = (
        per_run.groupby(["model", "family", "train", "test", "mode"], sort=False)
        .agg(
            n_runs=("run", "size"),
            n_images=("n", "sum"),
            acc_mean=("acc", "mean"),
            acc_std=("acc", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
        )
        .reset_index()
    )
    grid.to_csv(out / "cross_grid.csv", index=False)
    pd.DataFrame(zero_shot).to_csv(out / "zero_shot_metrics.csv", index=False)

    pairs = []
    for cnn, vit in PAIRS:
        for (m, train, test, unit), h in hits.items():
            if m != cnn or (train, test) == ("PD", "PD"):  # PD -> PD pairs are tested in src.cv_summary
                continue
            only_cnn, only_vit, p = mcnemar(h, hits[vit, train, test, unit])
            pairs.append(
                {
                    "cnn": cnn,
                    "transformer": vit,
                    "train": train,
                    "test": test,
                    "unit": unit,
                    "acc_cnn": h.mean(),
                    "acc_transformer": hits[vit, train, test, unit].mean(),
                    "only_cnn": only_cnn,
                    "only_transformer": only_vit,
                    "p": p,
                }
            )
    pd.DataFrame(pairs).to_csv(out / "cross_pairs.csv", index=False)

    view = grid[grid["mode"] == "shared"].pivot_table(
        index=["model", "train"], columns="test", values=["acc_mean", "macro_f1_mean"]
    )
    print(view.round(3).to_string())
    (out / "cross" / "README.json").write_text(
        json.dumps(
            {
                "shared_classes": [pv_classes[i] for i in shared],
                "pv_test_images": int(in_shared.sum()),
                "plantdoc_clean_images": len(clean),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
