"""aggregate PlantDoc 5-fold cross-validation runs
python -m src.cv_summary --runs-dir runs --out results/v2/plantdoc_cv
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from .models import FAMILY


def holm(pvals: np.ndarray) -> np.ndarray:
    """Apply the Holm-Bonferroni correction to a set of p-values."""
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar test; return how many items only a and only b got right, and the p-value."""
    oa, ob = int((a & ~b).sum()), int((~a & b).sum())
    return oa, ob, (binomtest(oa, oa + ob, 0.5).pvalue if oa + ob else 1.0)


def main() -> None:
    """Summarize PlantDoc cross-validation runs across folds and run paired significance tests."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--prefix", default="pd_")
    ap.add_argument("--out", default="results/v2/plantdoc_cv")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    per_fold, oof = [], {}
    for run in sorted(Path(args.runs_dir).glob(f"{args.prefix}*")):
        pred_csv = run / "test" / "predictions.csv"
        if not pred_csv.exists():
            continue
        cfg = json.loads((run / "config.json").read_text())
        key = (cfg["model"], cfg["init_tag"])
        p = pd.read_csv(pred_csv)
        per_fold.append(
            {
                "model": cfg["model"],
                "init": cfg["init_tag"],
                "fold": cfg["fold"],
                "acc": (p["true"] == p["pred"]).mean(),
                "macro_f1": f1_score(p["true"], p["pred"], average="macro"),
                "best_epoch": json.loads((run / "val_summary.json").read_text())["best_epoch"],
            }
        )
        oof.setdefault(key, []).append(p)
    per_fold = pd.DataFrame(per_fold)
    per_fold.to_csv(out / "per_fold.csv", index=False)

    rng = np.random.default_rng(42)
    rows, hits = [], {}
    for key, parts in oof.items():
        if len(parts) != args.folds:
            print(f"skipping {key}: {len(parts)}/{args.folds} folds finished")
            continue
        p = pd.concat(parts).sort_values("path").reset_index(drop=True)
        hit = (p["true"] == p["pred"]).to_numpy()
        hits[key] = (p["path"].to_numpy(), hit)
        boots = [hit[rng.integers(0, len(hit), len(hit))].mean() for _ in range(1000)]
        f = per_fold[(per_fold.model == key[0]) & (per_fold.init == key[1])]
        rows.append(
            {
                "model": key[0],
                "family": FAMILY.get(key[0], "?"),
                "init": key[1],
                "n": len(hit),
                "acc_mean": f["acc"].mean(),
                "acc_std": f["acc"].std(ddof=1),
                "macro_f1_mean": f["macro_f1"].mean(),
                "macro_f1_std": f["macro_f1"].std(ddof=1),
                "oof_acc": hit.mean(),
                "oof_acc_ci95": f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]",
                "oof_macro_f1": f1_score(p["true"], p["pred"], average="macro"),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["init", "oof_acc"], ascending=[True, False])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))

    tests = []
    keys = list(hits)
    for a, b in combinations(keys, 2):
        family = "architecture" if a[1] == b[1] else ("init" if a[0] == b[0] else None)
        if family is None:
            continue
        assert (hits[a][0] == hits[b][0]).all()
        oa, ob, p = mcnemar(hits[a][1], hits[b][1])
        tests.append(
            {
                "family": family,
                "a": f"{a[0]}/{a[1]}",
                "b": f"{b[0]}/{b[1]}",
                "acc_a": hits[a][1].mean(),
                "acc_b": hits[b][1].mean(),
                "only_a": oa,
                "only_b": ob,
                "p": p,
            }
        )
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = np.nan
        for idx in tests.groupby("family").groups.values():
            tests.loc[idx, "p_holm"] = holm(tests.loc[idx, "p"].to_numpy())
        tests.to_csv(out / "mcnemar.csv", index=False)
        print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
