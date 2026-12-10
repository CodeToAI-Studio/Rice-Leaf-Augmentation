"""Result figures 1-7 (ROADMAP Dec 16). Figure 8 (Grad-CAM) is in gradcam.py.

  python -I src/figures/results_figures.py                       # real results -> figures/results/
  python -I src/figures/results_figures.py --results DIR --out DIR

Colours: validated categorical slots 1-4 (dataviz reference palette, light mode,
adjacent pairs pass CVD and normal-vision checks). Three slots are below 3:1 contrast
on white, so every series also has its own marker and a direct label. Results from a
folder containing a SYNTHETIC marker are titled "SYNTHETIC DATA".
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("none", "basic", "policy", "mixed")
LABEL = {"none": "None", "basic": "Basic", "policy": "Policy (AutoAugment)", "mixed": "Mixed-sample (MixUp/CutMix)"}
SHORT = {"none": "None", "basic": "Basic", "policy": "Policy", "mixed": "Mixed"}
COLOR = {"none": "#257de0", "basic": "#f47230", "policy": "#00b894", "mixed": "#f2a600"}
MARKER = {"none": "o", "basic": "s", "policy": "^", "mixed": "D"}
FRACS = (0.10, 0.25, 0.50, 1.00)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLOCK_TITLE = {"main": "MobileNetV3-Large, Kaggle", "a12": "EfficientNet-B0, Kaggle", "a11": "MobileNetV3-Large, RiceLeafDiseaseBD"}
CLASS_NAME = {"BLB": "Bact. leaf blight", "BS": "Brown spot", "H": "Healthy", "LB": "Leaf blast", "LS": "Leaf scald",
              "NBS": "Narrow brown spot", "x_leaf_smut": "Leaf smut", "x_sheath_blight": "Sheath blight", "x_tungro": "Tungro"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_rb", ["#b8302f", "#ec4647", "#f5b5b5", "#efefef", "#9dc8f7", "#257de0", "#1757ac"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False, "font.family": "DejaVu Sans",
})


# ------------------------------------------------------------------ data

def load(res_root: Path):
    runs = {}
    for f in sorted(res_root.glob("*/*/metrics.json")):
        m = json.loads(f.read_text())
        c = m["config"]
        runs[(c["block"], c["arm"], float(c["fraction"]), int(c["seed"]))] = {"m": m, "dir": f.parent}
    return runs


def seeds_of(runs, block, arm, f):
    return [r for (b, a, ff, s), r in sorted(runs.items()) if b == block and a == arm and ff == f]


def mean_ci(vals):
    v = np.asarray(vals, float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else math.nan, 0.0
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def blocks_present(runs):
    return [b for b in ("main", "a12", "a11") if any(k[0] == b for k in runs)]


class Fig:
    def __init__(self, out: Path, synthetic: bool):
        self.out, self.synthetic = out, synthetic
        out.mkdir(parents=True, exist_ok=True)

    def title(self, fig, text):
        prefix = "SYNTHETIC DATA (code test, not results). " if self.synthetic else ""
        fig.suptitle(prefix + text, x=0.01, ha="left", fontsize=10.5, color="#b8302f" if self.synthetic else TEXT)

    def note(self, fig, text):
        fig.text(0.01, -0.03, text, fontsize=7.5, color=TEXT2, ha="left", va="top")

    def save(self, fig, name):
        for ext in ("png", "svg"):  # PDF export is blocked by Windows Application Control (fontTools DLL)
            fig.savefig(self.out / f"{name}.{ext}")
        plt.close(fig)
        return self.out / f"{name}.png"


def frac_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1.0])
    ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.minorticks_off()
    ax.set_xlim(0.085, 2.3)
    ax.set_xlabel("Training data used")


def end_labels(ax, ys_by_arm, x=1.0, fmt=None):
    """Direct labels right of the last point, nudged apart so they don't collide."""
    items = sorted(((y, a) for a, y in ys_by_arm.items() if not math.isnan(y)), key=lambda t: t[0])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.075
    placed = []
    for y, a in items:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    excess = (placed[-1] - (hi - 0.6 * gap)) if placed else 0
    if excess > 0:  # keep the whole stack inside the axes
        placed = [p - excess for p in placed]
    for (y, a), yy in zip(items, placed):
        ax.annotate(SHORT[a] if fmt is None else fmt(a, y), (x, y), xytext=(x * 1.22, yy), textcoords="data",
                    fontsize=7.5, color=TEXT, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=COLOR[a], lw=0.8, shrinkA=0, shrinkB=2))


def shared_legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), fontsize=7.5, bbox_to_anchor=(0.5, 0.0), handlelength=2.2)


def arm_lines(ax, runs, block, getter, scale=100.0):
    last = {}
    for a in ARMS:
        xs, ms, cis = [], [], []
        for f in FRACS:
            v = [getter(r["m"]) for r in seeds_of(runs, block, a, f)]
            v = [x for x in v if x is not None]
            if not v:
                continue
            m, ci = mean_ci(np.asarray(v) * scale)
            xs.append(f); ms.append(m); cis.append(ci)
        if xs:
            ax.errorbar(xs, ms, yerr=cis, color=COLOR[a], marker=MARKER[a], capsize=2.5, elinewidth=1,
                        markeredgecolor="white", markeredgewidth=1, label=LABEL[a], zorder=3)
            last[a] = ms[-1] if xs[-1] == 1.0 else math.nan
    return last


# ------------------------------------------------------------------ figures

def fig1_f1_vs_fraction(runs, F):
    bl = blocks_present(runs)
    fig, axes = plt.subplots(1, len(bl), figsize=(3.4 * len(bl), 3.1), squeeze=False)
    for ax, b in zip(axes[0], bl):
        last = arm_lines(ax, runs, b, lambda m: m["test"]["macro_f1"])
        frac_axis(ax)
        ax.set_title(BLOCK_TITLE[b], loc="left")
        ax.set_ylabel("Test macro-F1 (%)")
        end_labels(ax, last)
    shared_legend(fig, axes[0][0])
    F.title(fig, "Test macro-F1 by training fraction and augmentation arm")
    F.note(fig, "Mean over 5 seeds; bars are 95% t-intervals over seeds. Each seed has its own split; arms within a seed share it.")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    return F.save(fig, "fig1_macro_f1_vs_fraction")


def fig3_cost(runs, F, block="main"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, key, xl in ((axes[0], "train_seconds", "Training time per run (min)"), (axes[1], "energy_wh", "GPU energy per run (Wh)")):
        for a in ARMS:
            xs, ys = [], []
            for f in FRACS:
                rs = seeds_of(runs, block, a, f)
                xv = [r["m"]["training"][key] for r in rs if r["m"]["training"].get(key) is not None]
                if not rs or not xv:
                    continue
                xs.append(np.median(xv) / (60 if key == "train_seconds" else 1))
                ys.append(np.mean([r["m"]["test"]["macro_f1"] for r in rs]) * 100)
            if xs:
                ax.plot(xs, ys, color=COLOR[a], marker=MARKER[a], markeredgecolor="white", label=LABEL[a], zorder=3)
        ax.set_xlabel(xl)
        ax.set_ylabel("Test macro-F1 (%)")
        ax.grid(axis="x", color=GRID)
    shared_legend(fig, axes[0])
    F.title(fig, f"Accuracy against training cost ({BLOCK_TITLE[block]})")
    F.note(fig, "Points: training fractions 10-100% (left to right). x = median over 5 seeds; y = mean macro-F1. Laptop RTX 3050, one run at a time.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    return F.save(fig, "fig3_cost")


def fig2_per_class(runs, F, block="main"):
    classes = next(r["m"]["config"]["classes"] for k, r in runs.items() if k[0] == block)
    rows, labels = [], []
    for a in ARMS[1:]:
        for f in FRACS:
            diffs = []
            for s_run in seeds_of(runs, block, a, f):
                s = s_run["m"]["config"]["seed"]
                base = runs.get((block, "none", f, s))
                if base:
                    diffs.append(100 * (np.array(s_run["m"]["test"]["per_class_f1"]) - np.array(base["m"]["test"]["per_class_f1"])))
            if diffs:
                rows.append(np.mean(diffs, 0)); labels.append(f"{SHORT[a]} {round(f * 100)}%")
    M = np.array(rows)
    v = max(5.0, float(np.nanmax(np.abs(M))))
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(rows) + 1.6))
    im = ax.imshow(M, cmap=DIV, vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(classes)), [CLASS_NAME.get(c, c) for c in classes], rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=7, color="white" if abs(M[i, j]) > 0.6 * v else TEXT)
    for y in (3.5, 7.5):
        ax.axhline(y, color="white", lw=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("F1 change vs none (points)")
    cb.outline.set_visible(False)
    F.title(fig, f"Per-class F1 change from no augmentation ({BLOCK_TITLE[block]})")
    F.note(fig, "Mean over 5 seeds of the paired difference (arm minus none, same seed and split). Blue: better than none; red: worse.")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return F.save(fig, "fig2_per_class_f1_change")


def fig4_confusion(runs, F, block="main", fracs=(0.10, 1.00)):
    classes = next(r["m"]["config"]["classes"] for k, r in runs.items() if k[0] == block)
    names = [c if len(c) <= 3 else CLASS_NAME.get(c, c)[:8] for c in classes]
    fig, axes = plt.subplots(len(fracs), 4, figsize=(10, 2.6 * len(fracs) + 0.6), squeeze=False)
    for i, f in enumerate(fracs):
        for j, a in enumerate(ARMS):
            ax = axes[i][j]
            ax.grid(False)
            rs = seeds_of(runs, block, a, f)
            if not rs:
                ax.axis("off"); continue
            C = np.sum([np.array(r["m"]["test"]["confusion"]) for r in rs], 0).astype(float)
            P = 100 * C / np.maximum(C.sum(1, keepdims=True), 1)
            ax.imshow(P, cmap=SEQ, vmin=0, vmax=100)
            for p in range(P.shape[0]):
                for q in range(P.shape[1]):
                    if P[p, q] >= 0.5:
                        ax.text(q, p, f"{P[p, q]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if P[p, q] > 55 else TEXT)
            ax.set_xticks(range(len(names)), names if i == len(fracs) - 1 else [], rotation=90, fontsize=6.5)
            ax.set_yticks(range(len(names)), names if j == 0 else [], fontsize=6.5)
            ax.set_title(f"{SHORT[a]}, {round(f * 100)}% data", loc="left", fontsize=8.5)
            if j == 0:
                ax.set_ylabel("True class")
            if i == len(fracs) - 1:
                ax.set_xlabel("Predicted class")
    F.title(fig, f"Confusion matrices, test set ({BLOCK_TITLE[block]})")
    F.note(fig, "Row-normalized percentages, summed over 5 seeds; rows sum to 100. Cells below 0.5% left blank.")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return F.save(fig, "fig4_confusion")


def fig5_reliability(runs, F, block="main", fracs=(0.10, 1.00), bins=10):
    fig, axes = plt.subplots(1, len(fracs), figsize=(3.6 * len(fracs), 4.1), squeeze=False)
    for ax, f in zip(axes[0], fracs):
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", zorder=1, label="Perfect calibration")
        for a in ARMS:
            confs, corr, eces = [], [], []
            for r in seeds_of(runs, block, a, f):
                z = np.load(r["dir"] / "logits.npz")
                lg, y = z["test_logits"], z["test_y"]
                p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                confs.append(p.max(1)); corr.append(p.argmax(1) == y); eces.append(r["m"]["test"]["ece"])
            if not confs:
                continue
            c, k = np.concatenate(confs), np.concatenate(corr)
            edges = np.linspace(0, 1, bins + 1)
            xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (c > lo) & (c <= hi)
                if sel.sum() >= 5:
                    xs.append(c[sel].mean()); ys.append(k[sel].mean())
            ax.plot(xs, ys, color=COLOR[a], marker=MARKER[a], markeredgecolor="white", zorder=3,
                    label=f"{SHORT[a]} (ECE {np.mean(eces):.3f})")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        ax.set_title(f"{round(f * 100)}% training data", loc="left")
        ax.grid(axis="x", color=GRID)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    F.title(fig, f"Reliability diagrams, test set, before temperature scaling ({BLOCK_TITLE[block]})")
    F.note(fig, "Test predictions pooled over 5 seeds, 10 equal-width bins (bins with fewer than 5 images omitted). ECE: mean over seeds, 15 bins.")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return F.save(fig, "fig5_reliability")


def fig6_corruption(runs, F, block="main", fracs=(0.10, 1.00)):
    kinds = (("blur", "Gaussian blur (unseen)"), ("noise", "Gaussian noise (unseen)"), ("jpeg", "JPEG compression (unseen)"),
             ("brightness", "Brightness (seen by basic, mixed)"))
    fig, axes = plt.subplots(len(fracs), 4, figsize=(10.5, 2.5 * len(fracs) + 0.6), squeeze=False, sharey="row")
    for i, f in enumerate(fracs):
        for j, (kind, title) in enumerate(kinds):
            ax = axes[i][j]
            for a in ARMS:
                rs = seeds_of(runs, block, a, f)
                if not rs:
                    continue
                ys = [np.mean([r["m"]["test"]["macro_f1"] for r in rs]) * 100]
                ys += [np.mean([r["m"]["corruption"][f"{kind}_{s}"]["macro_f1"] for r in rs]) * 100 for s in (1, 2, 3)]
                ax.plot([0, 1, 2, 3], ys, color=COLOR[a], marker=MARKER[a], markeredgecolor="white", label=LABEL[a], zorder=3)
            ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
            ax.set_title(f"{title}, {round(f * 100)}%", loc="left", fontsize=8)
            if j == 0:
                ax.set_ylabel("Test macro-F1 (%)")
            if i == len(fracs) - 1:
                ax.set_xlabel("Severity")
    shared_legend(fig, axes[0][0])
    F.title(fig, f"Robustness to image corruptions ({BLOCK_TITLE[block]})")
    F.note(fig, "Mean over 5 seeds. Severities: blur sigma 1/2/3 px; noise sd 0.04/0.08/0.12; JPEG quality 50/25/10; brightness x1.4/1.8/2.2.")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    return F.save(fig, "fig6_corruption")


def fig7_external(runs, F, block="main"):
    any_run = next((r for k, r in runs.items() if k[0] == block and "external" in r["m"]), None)
    if any_run is None:
        return None
    sources = sorted(any_run["m"]["external_by_source"])
    src_name = {"bd5": "RiceLeafDisease-BD5", "dhan": "Dhan-Shomadhan (field)", "rimi": "RiceLeafBD (healthy)", "sethy": "Sethy et al. 2020"}
    fig, axes = plt.subplots(1, 1 + len(sources), figsize=(2.6 * (1 + len(sources)), 3.0), squeeze=False)
    ax0 = axes[0][0]
    last = arm_lines(ax0, runs, block, lambda m: m.get("external", {}).get("macro_f1"))
    frac_axis(ax0); ax0.set_title("All 2,401 images", loc="left"); ax0.set_ylabel("External macro-F1 (%)")
    end_labels(ax0, last)
    for ax, s in zip(axes[0][1:], sources):
        arm_lines(ax, runs, block, lambda m, s=s: m.get("external_by_source", {}).get(s, {}).get("accuracy"))
        frac_axis(ax); ax.set_title(src_name.get(s, s), loc="left", fontsize=8); ax.set_ylabel("Accuracy (%)")
    shared_legend(fig, ax0)
    F.title(fig, f"External test set from four independent sources ({BLOCK_TITLE[block]})")
    F.note(fig, "Mean over 5 seeds, 95% t-intervals. Per-source panels show accuracy because each source covers only some classes.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    return F.save(fig, "fig7_external")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "figures" / "results"))
    a = ap.parse_args(argv)
    res = Path(a.results)
    runs = load(res)
    if not runs:
        sys.exit(f"no runs in {res}")
    F = Fig(Path(a.out), synthetic=(res / "SYNTHETIC").exists())
    made = [fig1_f1_vs_fraction(runs, F), fig2_per_class(runs, F), fig3_cost(runs, F), fig4_confusion(runs, F),
            fig5_reliability(runs, F), fig6_corruption(runs, F), fig7_external(runs, F)]
    for p in made:
        if p:
            print(p)


if __name__ == "__main__":
    main()
