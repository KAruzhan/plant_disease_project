"""final model checkpoints
python -m src.export_artifacts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from .eval_cross import MODELS, RUNS, pv_runs
from .utils import PROJECT_ROOT, save_json


def sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def final_runs() -> dict[str, str]:
    """Return the released file name and source run of every final checkpoint."""
    selected = {}
    for model in MODELS:
        selected[f"pv_bg_{model}.pt"] = pv_runs(model, "bg")[42]
        selected[f"pd_{model}.pt"] = f"pd_{model}_imagenet_f0"
    return selected


def link_or_copy(source: Path, target: Path) -> None:
    """Hard-link a file when possible, otherwise copy it."""
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> None:
    """Export the final checkpoints and write the manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "artifacts" / "checkpoints")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = []
    for filename, run in final_runs().items():
        source = RUNS / run / "checkpoints" / "best.pt"
        target = args.out / filename
        link_or_copy(source, target)
        metrics = json.loads((RUNS / run / "test" / "metrics.json").read_text())
        manifest.append(
            {
                "file": filename,
                "run": run,
                "bytes": target.stat().st_size,
                "sha256": sha256(target),
                "test_acc": metrics["acc"],
                "test_macro_f1": metrics["macro_f1"],
            }
        )
        print(f"exported {filename} from {run}")
    save_json(manifest, args.out / "MANIFEST.json")
    print(f"wrote {len(manifest)} checkpoints to {args.out}")


if __name__ == "__main__":
    main()
