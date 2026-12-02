#!/usr/bin/env python
"""Print bootstrap confidence intervals and pairwise McNemar tests for selected runs.
python scripts/significance.py runs/<run> [runs/<run> ...]
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score


def main() -> None:
    """Print bootstrap confidence intervals and pairwise McNemar tests for the given runs."""
    runs = {Path(r).name: pd.read_csv(Path(r) / "test" / "predictions.csv") for r in sys.argv[1:]}
    rng = np.random.default_rng(42)
    n = len(next(iter(runs.values())))
    boots = [rng.integers(0, n, n) for _ in range(1000)]
    rows = []
    for name, p in runs.items():
        y, yh = p["true"].to_numpy(), p["pred"].to_numpy()
        acc = [np.mean(y[b] == yh[b]) for b in boots]
        f1 = [f1_score(y[b], yh[b], average="macro") for b in boots]
        rows.append(
            {
                "experiment": name,
                "errors": int((y != yh).sum()),
                "n": n,
                "acc": np.mean(y == yh),
                "acc_ci95": f"[{np.percentile(acc, 2.5):.4f}, {np.percentile(acc, 97.5):.4f}]",
                "macro_f1": f1_score(y, yh, average="macro"),
                "f1_ci95": f"[{np.percentile(f1, 2.5):.4f}, {np.percentile(f1, 97.5):.4f}]",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nMcNemar (exact) on paired test predictions:")
    for a, b in combinations(runs, 2):
        ca = runs[a]["true"] == runs[a]["pred"]
        cb = runs[b]["true"] == runs[b]["pred"]
        only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        print(f"  {a} vs {b}: only {a} correct={only_a}, only {b} correct={only_b}, p={p:.3f}")


if __name__ == "__main__":
    main()
