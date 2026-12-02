"""Error analysis
Everything is computed on the 2,510 clean PlantDoc images with the argmax restricted to the
27 shared classes

Usage: python -m src.error_analysis
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mode

MODELS = ["resnet18", "resnet50", "convnext_tiny", "deit_small", "swin_tiny"]
LR = {
    "resnet18": "0.0003",
    "resnet50": "0.0001",
    "convnext_tiny": "0.0003",
    "deit_small": "0.0001",
    "swin_tiny": "0.0001",
}
ZS_DIR = Path("results/v2/plantdoc")
OUT = Path("results/v2/error_analysis")


def crop(name: str) -> str:
    """Return the crop part of a PlantVillage class name."""
    return name.split("___")[0]


def healthy(name: str) -> bool:
    """Return True if the class name is a healthy class."""
    return name.endswith("healthy")


def zs_runs(aug: str, model: str) -> list[str]:
    """Return the three seed runs of a PlantVillage model for an augmentation setting."""
    if aug == "basic":
        base = f"pv_{model}_basic_lr{LR[model]}_bs64_wd0.05"
        return [base, base + "_s43", base + "_s44"]
    return [f"pv_{model}_bg_lr{LR[model]}_s4{i}" for i in (2, 3, 4)]


def main() -> None:
    """Analyse PlantDoc errors: within-crop vs cross-crop mistakes, model overlap and top confusions."""
    OUT.mkdir(parents=True, exist_ok=True)
    folds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("data/plantdoc/fold*.csv"))])
    clean = set(folds.path)
    pv = sorted(pd.read_csv("data/splits.csv").label_name.unique())
    shared = np.array(sorted(pv.index(c) for c in folds.pv_label_name.unique()))
    assert len(pv) == 38 and len(shared) == 27
    by_crop: dict[str, list[int]] = {}
    for i in shared:
        by_crop.setdefault(crop(pv[i]), []).append(int(i))

    def load_zs(run: str) -> tuple[pd.DataFrame, np.ndarray]:
        d = pd.read_csv(ZS_DIR / f"{run}_predictions.csv")
        z = np.load(ZS_DIR / f"{run}_logits.npy")
        key = d.path.str.replace("external/PlantDoc/", "", regex=False) + ".jpg"
        keep = key.isin(clean).to_numpy()
        d, z = d[keep].copy(), z[keep]
        d["key"] = key[keep].to_numpy()
        zs = np.full_like(z, -np.inf)
        zs[:, shared] = z[:, shared]
        d["p"] = zs.argmax(1)
        order = np.argsort(d.key.to_numpy())
        return d.iloc[order].reset_index(drop=True), z[order]

    def describe(true_names: pd.Series, pred_names: pd.Series) -> dict[str, float]:
        ok = true_names == pred_names
        h = true_names.map(healthy)
        wrong = ~ok
        return {
            "acc": ok.mean(),
            "crop_acc": (true_names.map(crop) == pred_names.map(crop)).mean(),
            "errors_within_crop": (true_names[wrong].map(crop) == pred_names[wrong].map(crop)).mean(),
            "healthy_acc": ok[h].mean(),
            "diseased_acc": ok[~h].mean(),
            "healthy_called_diseased": (~pred_names[h].map(healthy)).mean(),
            "diseased_called_healthy": pred_names[~h].map(healthy).mean(),
            "top1_pred_share": pred_names.value_counts(normalize=True).iloc[0],
            "top3_pred_share": pred_names.value_counts(normalize=True).iloc[:3].sum(),
        }

    summary, overlap, per_class = [], [], {}
    preds: dict[str, dict[str, pd.DataFrame]] = {}
    for aug in ("basic", "bg"):
        preds[aug] = {}
        for m in MODELS:
            for s, run in enumerate(zs_runs(aug, m)):
                d, z = load_zs(run)
                t, p = d.true.map(lambda i: pv[i]), d.p.map(lambda i: pv[i])
                row = {"setting": f"PV-{aug} -> PD", "model": m, "seed_idx": s, **describe(t, p)}
                hits = [al[int(np.argmax(zz[al]))] == y for y, zz in zip(d.true, z) for al in [by_crop[crop(pv[y])]]]
                row["crop_given_acc"] = float(np.mean(hits))
                summary.append(row)
                per_class.setdefault(f"PV-{aug}", []).append((d.true == d.p).groupby(t).mean())
                if s == 0:
                    preds[aug][m] = d.assign(pred=d.p)

    cv = {}
    for m in MODELS:
        d = pd.concat([pd.read_csv(f"runs/pd_{m}_imagenet_f{k}/test/predictions.csv") for k in range(5)])
        cv[m] = d.sort_values("path").reset_index(drop=True)
    pd_names = folds.drop_duplicates("label").set_index("label").pv_label_name.to_dict()
    for m, d in cv.items():
        t, p = d.true.map(pd_names), d.pred.map(pd_names)
        summary.append({"setting": "PD -> PD (CV)", "model": m, "seed_idx": 0, **describe(t, p)})
        per_class.setdefault("PD", []).append((d.true == d.pred).groupby(t).mean())
    preds["pd"] = cv

    for setting, ps in preds.items():
        truth = ps[MODELS[0]].true.to_numpy()
        assert all((ps[m].true.to_numpy() == truth).all() for m in MODELS)
        hit = np.stack([(ps[m].pred.to_numpy() == truth) for m in MODELS], 1)
        vote = mode(np.stack([ps[m].pred.to_numpy() for m in MODELS], 1), axis=1, keepdims=False).mode
        pc = pd.concat([pd.Series(hit[:, j]).groupby(truth).mean() for j in range(5)], axis=1)
        rho = pc.corr("spearman").to_numpy()[np.triu_indices(5, 1)]
        overlap.append(
            {
                "setting": setting,
                "all5_wrong": (hit.sum(1) == 0).mean(),
                "all5_wrong_if_independent": np.prod(1 - hit.mean(0)),
                "any_right": (hit.sum(1) > 0).mean(),
                "majority_vote_acc": (vote == truth).mean(),
                "best_single_acc": hit.mean(0).max(),
                "per_class_spearman_mean": rho.mean(),
                "per_class_spearman_min": rho.min(),
            }
        )

    s = pd.DataFrame(summary)
    s.to_csv(OUT / "per_run.csv", index=False)
    s.groupby("setting", sort=False).mean(numeric_only=True).drop(columns="seed_idx").to_csv(OUT / "summary.csv")
    pd.DataFrame(overlap).to_csv(OUT / "overlap.csv", index=False)
    pcd = pd.DataFrame({k: pd.concat(v, axis=1).mean(axis=1) for k, v in per_class.items()})
    pcd["n_images"] = folds.drop_duplicates("path").pv_label_name.value_counts()
    pcd.sort_values("PD").to_csv(OUT / "per_class.csv")
    allcv = pd.concat(cv.values())
    w = allcv[allcv.true != allcv.pred]
    conf = (w.groupby(["true", "pred"]).size() / len(MODELS)).sort_values(ascending=False).head(15)
    conf.rename(index=pd_names).rename("count_per_model").to_csv(OUT / "top_confusions_cv.csv")
    print(pd.read_csv(OUT / "summary.csv", index_col=0).round(3).T.to_string())
    print(pd.DataFrame(overlap).round(3).to_string())
    print(pcd.corr("spearman").round(2).to_string())
    crops = folds.drop_duplicates("path").pv_label_name.map(crop)
    print("within-crop chance:", round(float((1 / crops.map(lambda c: len(by_crop[c]))).mean()), 3))


if __name__ == "__main__":
    main()
