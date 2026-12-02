"""summary tables and figures from the per-experiment results

python -m src.summarize_v2
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

from .models import FAMILY
from .utils import PROJECT_ROOT

R = PROJECT_ROOT / "results/v2"
RUNS = PROJECT_ROOT / "runs"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAMILY_COLOR = {"cnn": BLUE, "transformer": ORANGE}
LABEL = {
    "small_cnn": "SmallCNN",
    "resnet18": "ResNet18",
    "resnet50": "ResNet50",
    "convnext_tiny": "ConvNeXt-T",
    "deit_small": "DeiT-S",
    "deit_small_scratch": "DeiT-S (scratch)",
    "swin_tiny": "Swin-T",
}
ORDER = ["small_cnn", "resnet18", "resnet50", "convnext_tiny", "deit_small_scratch", "deit_small", "swin_tiny"]
PRETRAINED = ["resnet18", "resnet50", "convnext_tiny", "deit_small", "swin_tiny"]
MARKER = {"resnet18": "o", "resnet50": "s", "convnext_tiny": "^", "deit_small": "D", "swin_tiny": "v"}


def style(ax: plt.Axes) -> None:
    """Apply the shared figure style to the axes."""
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def aug_of(cfg: dict) -> str:
    """Return the augmentation setting name from a run config."""
    a = cfg.get("augment")
    return {True: "basic", False: "none", "basic": "basic", "bg": "bg"}.get(a, str(a))


def setting_of(run: str) -> tuple[str, str, int, str]:
    """Return the model, augmentation, seed and optimizer of a run."""
    cfg = json.loads((RUNS / run / "config.json").read_text())
    return cfg["model"], aug_of(cfg), cfg.get("seed", 42), cfg.get("optimizer", "adam")


def read(path: str | Path) -> pd.DataFrame | None:
    """Read a CSV file, or return None if it does not exist."""
    return pd.read_csv(path) if Path(path).exists() else None


def main_table() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Build the main results table from the saved summaries."""
    pdz = read(R / "plantdoc" / "summary.csv")
    if pdz is None:
        print("no PlantDoc zero-shot results yet")
        return None
    rows = []
    swap = read(R / "bg_swap" / "summary.csv")
    rel = read(R / "reliability" / "summary.csv")
    for _, z in pdz.iterrows():
        run = z["experiment"]
        model, aug, seed, opt = setting_of(run)
        m = RUNS / run / "test" / "metrics.json"
        row = {
            "run": run,
            "model": model,
            "family": FAMILY.get(model, "?"),
            "augment": aug,
            "protocol": "v1 (Adam)" if opt == "adam" else "v2 (AdamW)",
            "seed": seed,
            "pv_test_acc": np.nan,
            "pv_test_macro_f1": np.nan,
            "pd_zeroshot_acc": z["acc_38way"],
            "pd_zeroshot_acc_restricted": z["acc_restricted"],
            "pd_crop_acc": z["crop_acc"],
            "pd_zeroshot_macro_f1": z["macro_f1"],
        }
        if m.exists():
            mm = json.loads(m.read_text())
            row["pv_test_acc"], row["pv_test_macro_f1"] = mm["acc"], mm["macro_f1"]
        if swap is not None:
            for _, s in swap[swap["run"] == run].iterrows():
                row[f"swap_{s['condition']}_acc"] = s["acc"]
        if rel is not None and (rel["run"] == run).any():
            r = rel[rel["run"] == run].iloc[0]
            for k in (
                "temperature",
                "plantdoc_ece",
                "plantdoc_ece_ts",
                "auroc_msp",
                "auroc_energy",
                "fpr95_energy",
                "plantdoc_acc_at_20pct_coverage",
            ):
                row[k] = r[k]
        rows.append(row)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(R / "per_run_table.csv", index=False)
    num = per_run.select_dtypes("number").columns.drop("seed")
    g = per_run.groupby(["model", "family", "augment", "protocol"])
    table = g[num].mean().add_suffix("")
    std = g[num].std(ddof=1).add_suffix("_std")
    table = table.join(std).join(g.size().rename("n_seeds")).reset_index()
    table["_o"] = table["model"].map({m: i for i, m in enumerate(ORDER)})
    table = table.sort_values(["_o", "protocol", "augment"]).drop(columns="_o")
    table.to_csv(R / "main_table.csv", index=False)
    cols = [
        "model",
        "augment",
        "protocol",
        "n_seeds",
        "pv_test_acc",
        "pd_zeroshot_acc",
        "pd_zeroshot_acc_std",
        "swap_texture_acc",
        "swap_leaf_removed_acc",
        "plantdoc_ece_ts",
        "auroc_energy",
    ]
    print(table[[c for c in cols if c in table]].round(4).to_string(index=False))
    return per_run, table


def fig_lab_vs_field(table: pd.DataFrame) -> None:
    """Plot lab (PlantVillage) accuracy against field (PlantDoc) accuracy."""
    t = table[table["protocol"].str.startswith("v2") & table["model"].isin(PRETRAINED)]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style(ax)
    for model, grp in t.groupby("model"):
        c = FAMILY_COLOR.get(FAMILY.get(model), INK2)
        pts = {r["augment"]: r for _, r in grp.iterrows()}
        if "basic" in pts and "bg" in pts:  # arrow: effect of background randomisation
            a, b = pts["basic"], pts["bg"]
            ax.annotate(
                "",
                (b["pv_test_acc"] * 100, b["pd_zeroshot_acc"] * 100),
                (a["pv_test_acc"] * 100, a["pd_zeroshot_acc"] * 100),
                arrowprops=dict(arrowstyle="->", color=c, lw=1.2, alpha=0.7),
            )
        for aug, r in pts.items():
            filled = aug != "bg"
            yerr = r.get("pd_zeroshot_acc_std", np.nan)
            ax.errorbar(
                r["pv_test_acc"] * 100,
                r["pd_zeroshot_acc"] * 100,
                yerr=None if np.isnan(yerr) else yerr * 100,
                fmt="o",
                ms=8,
                color=c,
                mfc=c if filled else "white",
                mew=2,
                elinewidth=1,
                capsize=0,
            )
            if aug == "bg" or len(pts) == 1:
                ax.annotate(
                    LABEL.get(model, model),
                    (r["pv_test_acc"] * 100, r["pd_zeroshot_acc"] * 100),
                    xytext=(7, 0),
                    textcoords="offset points",
                    fontsize=8,
                    color=INK,
                    va="center",
                )
    ax.axhline(100 / 28, color=INK2, lw=1, ls=":")
    ax.text(ax.get_xlim()[0], 100 / 28 + 0.4, " chance (1/28)", fontsize=7, color=INK2)
    ax.set_xlabel("PlantVillage test accuracy (%)  — lab", fontsize=9, color=INK)
    ax.set_ylabel("PlantDoc zero-shot accuracy (%)  — field", fontsize=9, color=INK)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="CNN"),
        plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=7, label="Transformer"),
        plt.Line2D([], [], marker="o", ls="", color=INK2, ms=7, label="basic augmentation"),
        plt.Line2D([], [], marker="o", ls="", color=INK2, mfc="white", mew=2, ms=7, label="+ background randomisation"),
    ]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.08))
    ax.set_title("Lab accuracy does not predict field accuracy", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(R / "fig_lab_vs_field.png", dpi=200)
    plt.close(fig)


def fig_bg_swap(table: pd.DataFrame) -> None:
    """Plot accuracy under each background-swap condition."""
    conds = ["orig", "black", "gray", "texture", "leaf_removed"]
    cols = [f"swap_{c}_acc" for c in conds]
    t = table[table["protocol"].str.startswith("v2") & table["model"].isin(PRETRAINED)].dropna(subset=cols[:1])
    if t.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, aug in zip(axes, ["basic", "bg"]):
        style(ax)
        s = t[t["augment"] == aug]
        s = s.assign(_o=s["model"].map({m: i for i, m in enumerate(ORDER)})).sort_values("_o")
        x = np.arange(len(conds))
        for _, r in s.iterrows():
            ax.plot(
                x,
                [r[cl] * 100 for cl in cols],
                marker=MARKER[r["model"]],
                ms=7,
                lw=2,
                color=FAMILY_COLOR.get(r["family"], INK2),
                mec="white",
                mew=1,
                label=LABEL.get(r["model"], r["model"]),
            )
        ax.axhline(100 / 38, color=INK2, lw=1, ls=":")
        ax.set_xticks(x, ["original", "black", "gray", "texture\n(unseen DTD)", "leaf removed\n(bg only)"], fontsize=8)
        ax.set_title(
            {"basic": "Trained with basic augmentation", "bg": "Trained with background randomisation"}[aug],
            fontsize=9,
            color=INK,
            loc="left",
        )
    axes[0].set_ylabel("PlantVillage test accuracy (%)", fontsize=9, color=INK)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.06))
    fig.tight_layout()
    fig.savefig(R / "fig_bg_swap.png", dpi=200)
    plt.close(fig)


def fig_cv() -> None:
    """Plot the PlantDoc cross-validation results."""
    s = read(R / "plantdoc_cv" / "summary.csv")
    if s is None:
        return
    s = s.copy()
    s["init"] = s["init"].replace({"scratch": "imagenet"})  # SmallCNN has no ImageNet weights
    inits = [
        ("imagenet", "ImageNet", BLUE),
        ("pv_basic", "ImageNet → PlantVillage", ORANGE),
        ("pv_bg", "ImageNet → PlantVillage + bg-rand.", AQUA),
    ]
    models = [m for m in ORDER if m in set(s["model"]) and m in PRETRAINED]
    fig, ax = plt.subplots(figsize=(8, 4))
    style(ax)
    x = np.arange(len(models))
    w = 0.26
    for j, (tag, lab, c) in enumerate(inits):
        r = s[s["init"] == tag].set_index("model").reindex(models)
        ax.bar(
            x + (j - 1) * w,
            r["acc_mean"] * 100,
            w - 0.02,
            yerr=r["acc_std"] * 100,
            color=c,
            label=lab,
            error_kw=dict(ecolor=INK2, lw=1),
            edgecolor="white",
            linewidth=1,
        )
    ax.set_xticks(x, [LABEL[m] for m in models], fontsize=8)
    ax.set_ylabel("PlantDoc test accuracy (%), 5-fold CV", fontsize=9, color=INK)
    ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left")
    ax.set_ylim(0, max(100, ax.get_ylim()[1]))
    ax.set_title(
        "In-domain PlantDoc accuracy by architecture and initialisation (mean ± std over folds)",
        fontsize=9,
        color=INK,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(R / "fig_plantdoc_cv.png", dpi=200)
    plt.close(fig)


def fig_cross_grid() -> None:
    """Plot the cross-domain accuracy grid."""
    g = read(R / "cross_grid.csv")
    if g is None:
        return
    g = g[g["mode"] == "shared"]
    trains = [("PV-basic", "PlantVillage"), ("PV-bg", "PlantVillage\n+ bg-rand."), ("PD", "PlantDoc")]
    tests = [("PV", "PlantVillage"), ("PD", "PlantDoc")]
    cmap = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", "#8db8ea", BLUE, "#123f7a"])
    fig, axes = plt.subplots(1, 5, figsize=(11, 3), sharey=True)
    for ax, model in zip(axes, PRETRAINED):
        for i, (tr, _) in enumerate(trains):
            for j, (te, _) in enumerate(tests):
                c = g[(g["model"] == model) & (g["train"] == tr) & (g["test"] == te)].iloc[0]
                v = c["acc_mean"]
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=cmap(v), edgecolor="white", lw=2))
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    f"{v * 100:.1f}%\nF1 {c['macro_f1_mean']:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > 0.5 else INK,
                )
        ax.set(xlim=(0, 2), ylim=(3, 0))
        ax.set_xticks([0.5, 1.5], [t[1] for t in tests], fontsize=7.5, color=INK2)
        ax.set_yticks([0.5, 1.5, 2.5], [t[1] for t in trains], fontsize=7.5, color=INK2)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(LABEL[model], fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel("Trained on", fontsize=9, color=INK)
    fig.supxlabel("Tested on (27 shared classes)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(R / "fig_cross_grid.png", dpi=200)
    plt.close(fig)


def fig_pipeline() -> None:
    """Draw the pipeline overview figure."""
    columns = [
        (
            "Data",
            [
                "PlantVillage (lab)\n54,305 images, 38 classes",
                "PlantDoc (field)\n2,510 clean images, 27 classes",
                "Leaf masks + DTD textures",
            ],
        ),
        ("Models", ["ImageNet-1k weights", "CNNs: ResNet18/50,\nConvNeXt-T", "Transformers: DeiT-S, Swin-T"]),
        (
            "Training",
            [
                "PlantVillage, basic aug.\n3 seeds",
                "PlantVillage, bg-randomized\n3 seeds",
                "PlantDoc fine-tuning\n5 grouped folds",
            ],
        ),
        (
            "Evaluation",
            [
                "Cross-domain grid\n27 shared classes",
                "Background probes\nand swap test",
                "Calibration and\nshift detection",
            ],
        ),
        ("Answers", ["RQ1 Architecture", "RQ2 Background shortcut", "RQ3 Field data, RQ4 Reliability"]),
    ]
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.set(xlim=(0, 10), ylim=(0, 3.4))
    ax.axis("off")
    for c, (title, boxes) in enumerate(columns):
        x = c * 2 + 0.08
        ax.text(x, 3.2, title, fontsize=10, color=INK, weight="bold", va="center")
        for r, label in enumerate(boxes):
            y = 2.15 - r * 1.0
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    1.62,
                    0.76,
                    boxstyle="round,pad=0.01,rounding_size=0.06",
                    facecolor="#eef4fc" if c != 4 else "#fdf0ea",
                    edgecolor=INK2,
                    lw=0.8,
                )
            )
            ax.text(x + 0.81, y + 0.38, label, ha="center", va="center", fontsize=7.5, color=INK)
        if c < 4:
            ax.annotate("", (x + 1.98, 1.53), (x + 1.68, 1.53), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
    fig.tight_layout()
    fig.savefig(R / "fig_pipeline.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Build all v2 tables and figures from the saved results."""
    R.mkdir(exist_ok=True)
    res = main_table()
    if res is not None:
        fig_lab_vs_field(res[1])
        fig_bg_swap(res[1])
    fig_cv()
    fig_cross_grid()
    fig_pipeline()
    print(f"wrote tables and figures to {R}")


if __name__ == "__main__":
    main()
