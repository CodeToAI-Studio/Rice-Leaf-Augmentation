"""Figure: images per class in each dataset, split into distinct photos and extra copies.

Reads results/audit/dup_groups.csv (written by data_audit.py groups).
Distinct = number of same-class duplicate groups at pHash distance <= 2.
Run: python -I src/audit/plot_audit.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, BLUE_LIGHT = "#257de0", "#a8cdf5"      # modelled classes: distinct / extra copies
GREY, GREY_LIGHT = "#8c8c8c", "#d4d4d4"      # classes not modelled

ORDER = ["BLB", "BS", "H", "LB", "LS", "NBS", "x_leaf_smut", "x_sheath_blight", "x_tungro"]
LABEL = {"BLB": "Bacterial leaf blight", "BS": "Brown spot", "H": "Healthy", "LB": "Leaf blast",
         "LS": "Leaf scald", "NBS": "Narrow brown spot", "x_leaf_smut": "Leaf smut*",
         "x_sheath_blight": "Sheath blight*", "x_tungro": "Tungro*"}
PANELS = [("kaggle", "Kaggle (primary)"), ("munna", "RiceLeafDiseaseBD"), ("bd5", "RiceLeafDisease-BD5"),
          ("rimi", "RiceLeafBD"), ("dhan", "Dhan-Shomadhan")]


def main():
    counts = defaultdict(lambda: defaultdict(int))
    groups = defaultdict(lambda: defaultdict(set))
    with open(ROOT / "results/audit/dup_groups.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            counts[r["dataset"]][r["cls"]] += 1
            groups[r["dataset"]][r["cls"]].add(r["group_t2"])

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(16.5, 3.9), sharey=True)
    for ax, (ds, title) in zip(axes, PANELS):
        cls = [c for c in ORDER]
        y = list(range(len(cls)))[::-1]
        for yi, c in zip(y, cls):
            n, d = counts[ds].get(c, 0), len(groups[ds].get(c, ()))
            if n == 0:
                continue
            dark, light = (BLUE, BLUE_LIGHT) if not c.startswith("x_") else (GREY, GREY_LIGHT)
            ax.barh(yi, d, height=0.62, color=dark, edgecolor="white", linewidth=2)
            ax.barh(yi, n - d, left=d, height=0.62, color=light, edgecolor="white", linewidth=2)
            ax.text(n, yi, f" {n:,}", va="center", ha="left", color=TEXT, fontsize=8)
        tot = sum(counts[ds].values())
        dist = sum(len(v) for v in groups[ds].values())
        ax.set_title(f"{title}\n{tot:,} images, {dist:,} distinct ({100 * (tot - dist) / tot:.0f}% copies)",
                     fontsize=9, color=TEXT, loc="left")
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[c] for c in cls])
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, max(counts[ds].values()) * 1.28)
        ax.set_xlabel("images")
    fig.legend(handles=[Patch(color=BLUE, label="distinct photos"), Patch(color=BLUE_LIGHT, label="extra copies (pHash distance <= 2, same class)"),
                        Patch(color=GREY, label="* class not modelled")],
               loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = ROOT / "figures/audit/class_counts.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
