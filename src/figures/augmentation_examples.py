"""Example images under each augmentation arm, for the biology check (ROADMAP Dec 11).

One training leaf per class (seed-7 pilot split, picked at random with a fixed seed,
not chosen by eye). Columns: the evaluation view, two random draws of basic, two of
policy, then one MixUp and one CutMix pair (mixed-sample arm) with the label weights.

  python -I src/figures/augmentation_examples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.cache import Cache, read_csv  # noqa: E402
from data.pipelines import MEAN, STD, eval_transform, train_transform  # noqa: E402

OUT = ROOT / "figures" / "augmentation"
NAMES = {"BLB": "Bacterial leaf blight", "BS": "Brown spot", "H": "Healthy", "LB": "Leaf blast",
         "LS": "Leaf scald", "NBS": "Narrow brown spot", "x_leaf_smut": "Leaf smut",
         "x_sheath_blight": "Sheath blight", "x_tungro": "Tungro"}
SETS = {"kaggle": ("kaggle", "Kaggle rice leaf disease (primary)"),
        "riceleafdiseasebd": ("munna", "RiceLeafDiseaseBD (second dataset)")}


def show(t):
    x = t * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    return x.clamp(0, 1).permute(1, 2, 0).numpy()


def make(split_folder, cache_name, title):
    rows = [r for r in read_csv(ROOT / "data" / "splits" / "pilot" / split_folder / "seed7.csv") if r["split"] == "train"]
    cache = Cache(cache_name)
    classes = sorted({r["cls"] for r in rows}, key=lambda c: NAMES[c])
    rng = np.random.default_rng(0)
    pick = {}
    for c in classes:
        cand = sorted((r for r in rows if r["cls"] == c), key=lambda r: r["relpath"])
        pick[c] = cand[rng.integers(len(cand))]
    imgs = {c: torch.from_numpy(cache.images[cache.rows_to_indices([pick[c]])[0]]).permute(2, 0, 1) for c in classes}

    cols = ["Evaluation view\n(none arm)", "Basic\n(draw 1)", "Basic\n(draw 2)", "Policy\n(draw 1)", "Policy\n(draw 2)",
            "Mixed-sample:\nMixUp", "Mixed-sample:\nCutMix"]
    fig, axes = plt.subplots(len(classes), len(cols), figsize=(1.75 * len(cols), 1.85 * len(classes)))
    torch.manual_seed(0)
    basic, policy, ev = train_transform("basic"), train_transform("policy"), eval_transform()
    for i, c in enumerate(classes):
        other = classes[(i + 1) % len(classes)]
        cells = [(ev(imgs[c]), ""), (basic(imgs[c]), ""), (basic(imgs[c]), ""), (policy(imgs[c]), ""), (policy(imgs[c]), "")]
        pair = torch.stack([basic(imgs[c]), basic(imgs[other])])
        y = torch.tensor([0, 1])
        for mixer in (v2.MixUp(alpha=0.2, num_classes=2), v2.CutMix(alpha=1.0, num_classes=2)):
            for _ in range(20):  # redraw until the mix is visible (weight between 0.25 and 0.75)
                xm, ym = mixer(pair, y)
                if 0.25 <= float(ym[0, 0]) <= 0.75:
                    break
            lam = float(ym[0, 0])
            cells.append((xm[0], f"{lam:.2f} {NAMES[c].split()[-1] if len(c) > 3 else c} + {1 - lam:.2f} {other if len(other) <= 3 else NAMES[other]}"))
        for j, (t, note) in enumerate(cells):
            ax = axes[i, j]
            ax.imshow(show(t))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], fontsize=9)
            if note:
                ax.set_xlabel(note, fontsize=7)
        axes[i, 0].set_ylabel(NAMES[c], fontsize=9)
    fig.suptitle(f"{title}: one training leaf per class under each augmentation arm", fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Biology check: is the diagnostic lesion still visible and is the label still correct in every cell? "
             f"Files: {', '.join(Path(pick[c]['relpath']).name for c in classes)}", fontsize=7, ha="left")
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"aug_examples_{split_folder}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    for folder, (cache_name, title) in SETS.items():
        make(folder, cache_name, title)
