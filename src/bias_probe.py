"""can a classical model predict the disease from the *background alone?
python -m src.bias_probe   -> results/v2/bias_probe/{summary.csv,features.npz}
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .backgrounds import leaf_mask, load_segmap
from .utils import PROJECT_ROOT

ROOT = PROJECT_ROOT / "PlantVillage"
OUT = PROJECT_ROOT / "results/v2" / "bias_probe"


def region_features(rgb: np.ndarray, hsv: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Return an HSV colour histogram plus RGB mean and std of the selected pixels."""
    if sel.sum() < 50:  # (almost) no pixels in this region
        return np.zeros(512 + 6, dtype=np.float32)
    h = hsv[sel] // 32  # 8 bins per channel
    hist = np.bincount(h[:, 0] * 64 + h[:, 1] * 8 + h[:, 2], minlength=512).astype(np.float32)
    px = rgb[sel].astype(np.float32) / 255
    return np.concatenate([hist / hist.sum(), px.mean(0), px.std(0)])


def features(args: tuple[str, str]) -> np.ndarray:
    """Compute background, leaf and background-area colour features for one image."""
    path, seg_path = args
    img = Image.open(ROOT / path).convert("RGB")
    rgb, hsv = np.asarray(img), np.asarray(img.convert("HSV"))
    leaf = leaf_mask(Image.open(ROOT / seg_path), size=img.size) > 0.5
    bg = ~ndimage.binary_dilation(leaf, iterations=6)
    return np.concatenate([region_features(rgb, hsv, bg), region_features(rgb, hsv, leaf), [bg.mean()]]).astype(
        np.float32
    )


def main() -> None:
    """Train simple classifiers on background-only and leaf-only colour features to measure background bias."""
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROJECT_ROOT / "data" / "splits.csv")
    segmap = load_segmap()
    cache = OUT / "features.npz"
    if cache.exists():
        X = np.load(cache)["X"]
    else:
        t = time.time()
        with ProcessPoolExecutor(12) as ex:
            X = np.stack(list(ex.map(features, [(p, segmap[p]) for p in df["path"]], chunksize=64)))
        np.savez_compressed(cache, X=X)
        print(f"features {X.shape} in {time.time() - t:.0f}s")
    d = 518
    views = {
        "background_only": np.c_[X[:, :d], X[:, -1:]],
        # same without the area fraction, which indirectly encodes leaf size (a leaf property)
        "background_only_no_area": X[:, :d],
        "leaf_only": X[:, d : 2 * d],
    }
    y = df["label"].to_numpy()
    tr, te = (df["split"] == "train").to_numpy(), (df["split"] == "test").to_numpy()

    models = {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "gbm": lambda: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, early_stopping=True, random_state=42
        ),
        "svm_rbf": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
    }
    rows = []
    for view, Xv in views.items():
        for name, make in models.items():
            t = time.time()
            clf = make().fit(Xv[tr], y[tr])
            pred = clf.predict(Xv[te])
            rows.append(
                {
                    "features": view,
                    "classifier": name,
                    "test_acc": accuracy_score(y[te], pred),
                    "test_macro_f1": f1_score(y[te], pred, average="macro"),
                    "chance": 1 / 38,
                    "majority": np.bincount(y[tr]).max() / tr.sum(),
                    "seconds": round(time.time() - t),
                }
            )
            print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
