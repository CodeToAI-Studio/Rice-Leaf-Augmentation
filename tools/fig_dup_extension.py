"""Dose-curve figure for the duplicate-augmentation extension (configs/extension_duplicates.md).

  python -I tools/fig_dup_extension.py   # needs results/extension_duplicates/analysis/all_runs.csv
                                         # -> figures/results/fig9_duplicate_dose.{png,svg}

Small multiples, one panel per group, so no colour has to carry identity: filled violet points are
copies added (Study A), hollow grey points exact repeats of the originals (Study B), drawn 14 images
right of the 100% point they match so both stay visible. The dashed line
is all copies added at once. Top row test macro-F1, bottom row external macro-F1; both are the
paired difference from the registered none run at 100% (same seed), mean over five seeds with 95%
t-intervals. Style follows src/figures/results_figures.py.
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "extension_duplicates" / "analysis" / "all_runs.csv"
OUT = ROOT / "figures" / "results"
GROUPS = (("G1", "Flips"), ("G2", "Rotations"), ("G3", "Same image"), ("G4", "Edited or near-copy"))
COPY, REPEAT, ALL = "#6a4ce2", "#666666", "#191919"   # dataviz slot 7 (violet), text-secondary, text
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False, "font.family": "DejaVu Sans",
})


def mean_ci(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def load():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    base = {r["seed"]: r for r in rows if r["condition"] == "baseline"}
    by = defaultdict(list)
    for r in rows:
        if r["condition"] == "baseline":
            continue
        b = base[r["seed"]]
        by[r["condition"]].append({
            "added": int(r["added"]),
            "test": 100 * (float(r["test_macro_f1"]) - float(b["test_macro_f1"])),
            "ext": 100 * (float(r["external_macro_f1"]) - float(b["external_macro_f1"])),
        })
    assert all(len(v) == 5 for v in by.values()), "every condition needs five seeds"
    return by


def summary(by, cond, key):
    v = by[cond]
    m, ci = mean_ci([x[key] for x in v])
    return float(np.mean([x["added"] for x in v])), m, ci


def main():
    by = load()
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.9), sharex=True, sharey="row")
    for row, (key, ylab) in enumerate((("test", "Test macro-F1\nchange (points)"), ("ext", "External macro-F1\nchange (points)"))):
        _, all_m, _ = summary(by, "kdup_all", key)
        for col, (g, name) in enumerate(GROUPS):
            ax = axes[row][col]
            ax.axhline(0, color=TEXT2, lw=0.8, zorder=1)
            ax.axhline(all_m, color=ALL, lw=1, ls=(0, (4, 3)), zorder=1)
            pts = [(0.0, 0.0, 0.0, 0)] + [(*summary(by, f"kdup_{g}_p{p:03d}", key), p) for p in (25, 50, 75, 100)]
            xs, ms, cis, ps = zip(*pts)
            ax.plot(xs, ms, color=COPY, lw=2, zorder=2)
            ax.errorbar(xs[1:], ms[1:], yerr=cis[1:], fmt="o", color=COPY, ms=6, capsize=2.5, elinewidth=1,
                        markeredgecolor="white", markeredgewidth=1, zorder=3, label="Copies added (Study A)")
            if g in ("G1", "G2"):
                x, m, ci = summary(by, f"kdup_rep_{g}", key)
                ax.errorbar([x + 14], [m], yerr=[ci], fmt="o", color=REPEAT, mfc="white", ms=6, capsize=2.5,
                            elinewidth=1, markeredgewidth=1.5, zorder=4, label="Exact repeats (Study B)")
            if row == 0:
                ax.set_title(f"{g} {name}", loc="left")
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 1:
                ax.set_xlabel("Images added")
    axes[0][0].set_xlim(-15, 400)
    h1, l1 = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h1 = h1 + [Line2D([], [], color=ALL, lw=1, ls=(0, (4, 3)))]
    l1 = l1 + ["All copies at once (about 860 images)"]
    fig.legend(h1, l1, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), handlelength=2.2)
    fig.suptitle("Change in macro-F1 when the dataset's own copies are added back to training",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.text(0.01, -0.03, "MobileNetV3-Large, none arm, 100% of distinct photos. Difference from the registered none run of the same seed;\n"
             "mean over 5 seeds, bars 95% t-intervals. Points are 25, 50, 75 and 100% of the group, left to right; repeats\n"
             "are drawn slightly right of the 100% point they match. Exploratory.", fontsize=7.5, color=TEXT2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"fig9_duplicate_dose.{ext}")
    print("wrote", OUT / "fig9_duplicate_dose.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
