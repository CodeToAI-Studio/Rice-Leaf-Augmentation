"""Figure 8, CC BY version: the Grad-CAM illustration on RiceLeafDiseaseBD (CC BY 4.0) images, so no
image from the primary Kaggle dataset (licence not stated) appears in the paper.

Same method as src/figures/gradcam.py (imported unchanged): one test leaf per class picked at random
with a fixed seed, seed-42 split, 100% training data, the A11 checkpoint of each arm (MobileNetV3-Large
trained on RiceLeafDiseaseBD), Grad-CAM on the last feature map for the predicted class.

  python -I tools/gradcam_cc.py     # writes figures/results/fig8_gradcam_riceleafdiseasebd.{png,svg}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "figures"))
import models  # noqa: E402
from data.cache import Cache, read_csv  # noqa: E402
from data.pipelines import eval_transform  # noqa: E402
from gradcam import OVERLAY, gradcam, show  # noqa: E402
from results_figures import ARMS, CLASS_NAME, SHORT, TEXT, TEXT2  # noqa: E402

SEED, FRACTION = 42, 1.0


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = read_csv(ROOT / "data" / "splits" / "riceleafdiseasebd" / f"seed{SEED}.csv")
    classes = sorted({r["cls"] for r in rows})  # the class order train.py uses for this dataset
    part = [r for r in rows if r["split"] == "test"]
    rng = np.random.default_rng(0)
    pick = []
    for c in classes:
        cand = sorted((r for r in part if r["cls"] == c), key=lambda r: r["relpath"])
        pick.append(cand[rng.integers(len(cand))])
    cache = Cache("munna")
    tf = eval_transform()
    xs = [tf(torch.from_numpy(cache.images[i]).permute(2, 0, 1)) for i in cache.rows_to_indices(pick)]

    nets = {}
    for arm in ARMS:
        m = models.build("mnv3", len(classes), pretrained=False)
        rid = f"mnv3_munna_{arm}_f{round(FRACTION * 100):03d}_s{SEED}"
        m.load_state_dict(torch.load(ROOT / "models" / f"a11__{rid}.pt", map_location="cpu"))
        nets[arm] = m.to(device).eval()

    fig, axes = plt.subplots(len(classes), 1 + len(ARMS), figsize=(1.45 * (1 + len(ARMS)), 1.9 * len(classes)))
    raw_max = []
    for i, (r, x) in enumerate(zip(pick, xs)):
        img = show(x)
        axes[i][0].imshow(img)
        axes[i][0].set_ylabel(CLASS_NAME[r["cls"]], fontsize=8.5)
        for j, arm in enumerate(ARMS, 1):
            cam, pred = gradcam(nets[arm], x.unsqueeze(0).to(device).requires_grad_(True))
            raw_max.append(float(cam.max()))
            rgba = np.zeros((*cam.shape, 4)); rgba[..., :3] = OVERLAY; rgba[..., 3] = 0.75 * cam
            axes[i][j].imshow(img); axes[i][j].imshow(rgba)
            ok = "correct" if classes[pred] == r["cls"] else "wrong"
            axes[i][j].set_xlabel(f"pred: {CLASS_NAME[classes[pred]]} ({ok})", fontsize=6.5,
                                  color=TEXT if ok == "correct" else "#b8302f")
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
    for j, title in enumerate(["Test image"] + [SHORT[a_] for a_ in ARMS]):
        axes[0][j].set_title(title, fontsize=9)
    fig.suptitle(f"Grad-CAM: image regions driving each model's prediction (RiceLeafDiseaseBD, {round(FRACTION * 100)}% data, seed {SEED})",
                 x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.text(0.01, 0.003, "Darker blue = stronger influence on the predicted class. Last feature map of MobileNetV3-Large.\n"
             "One image per class, picked at random (fixed seed). Illustration only. Images: Munna et al., RiceLeafDiseaseBD, CC BY 4.0.",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    out = ROOT / "figures" / "results"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig8_gradcam_riceleafdiseasebd.{ext}", dpi=250)
    print(out / "fig8_gradcam_riceleafdiseasebd.png", "| maps with signal:", sum(v > 0 for v in raw_max), "of", len(raw_max),
          "| files:", ", ".join(r["relpath"].split("/")[-1] for r in pick))


if __name__ == "__main__":
    main()
