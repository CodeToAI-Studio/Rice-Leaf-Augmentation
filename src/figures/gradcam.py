"""Figure 8: Grad-CAM illustration (where each arm's model looks), main block.

One test leaf per class (picked at random with a fixed seed, not by eye), seed 42 split,
100% training data, the best checkpoint of each arm. Grad-CAM on the last feature map
(`features[-1]`), for the predicted class. The overlay is one hue (blue), its opacity
proportional to the map, so the leaf stays visible.

  python -I src/figures/gradcam.py                 # after the main runs finish
  python -I src/figures/gradcam.py --code-check    # untrained models, pilot validation images
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "figures"))
import models  # noqa: E402
from data.cache import Cache, read_csv  # noqa: E402
from data.pipelines import MEAN, STD, eval_transform  # noqa: E402
from results_figures import ARMS, CLASS_NAME, SHORT, TEXT, TEXT2  # noqa: E402

CLASSES = ["BLB", "BS", "H", "LB", "LS", "NBS"]
OVERLAY = np.array([0x17, 0x57, 0xac]) / 255.0


def gradcam(model, x):
    acts, grads = {}, {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad(set_to_none=True)
    logits = model(x)
    pred = int(logits.argmax(1))
    logits[0, pred].backward()
    h1.remove(); h2.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max().clamp_min(1e-8)
    return cam.detach().cpu().numpy(), pred


def show(t):
    x = t * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    return x.clamp(0, 1).permute(1, 2, 0).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--code-check", action="store_true")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.code_check:
        rows = read_csv(ROOT / "data" / "splits" / "pilot" / "kaggle" / "seed7.csv")
        part, out_dir = [r for r in rows if r["split"] == "val"], ROOT / "figures" / "_synthetic_test"
    else:
        rows = read_csv(ROOT / "data" / "splits" / "kaggle" / f"seed{a.seed}.csv")
        part, out_dir = [r for r in rows if r["split"] == "test"], ROOT / "figures" / "results"
    rng = np.random.default_rng(0)
    pick = []
    for c in CLASSES:
        cand = sorted((r for r in part if r["cls"] == c), key=lambda r: r["relpath"])
        pick.append(cand[rng.integers(len(cand))])
    cache = Cache("kaggle")
    tf = eval_transform()
    xs = [tf(torch.from_numpy(cache.images[i]).permute(2, 0, 1)) for i in cache.rows_to_indices(pick)]

    torch.manual_seed(0)  # fixed random head in --code-check
    nets = {}
    for arm in ARMS:
        m = models.build("mnv3", len(CLASSES), pretrained=a.code_check)  # check: ImageNet backbone, random head
        if not a.code_check:
            rid = f"mnv3_kaggle_{arm}_f{round(a.fraction * 100):03d}_s{a.seed}"
            m.load_state_dict(torch.load(ROOT / "models" / f"main__{rid}.pt", map_location="cpu"))
        nets[arm] = m.to(device).eval()

    fig, axes = plt.subplots(len(CLASSES), 1 + len(ARMS), figsize=(1.45 * (1 + len(ARMS)), 1.9 * len(CLASSES)))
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
            ok = "correct" if CLASSES[pred] == r["cls"] else "wrong"
            axes[i][j].set_xlabel(f"pred: {CLASSES[pred]} ({ok})", fontsize=7, color=TEXT if ok == "correct" else "#b8302f")
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
    for j, title in enumerate(["Validation image" if a.code_check else "Test image"] + [SHORT[a_] for a_ in ARMS]):
        axes[0][j].set_title(title, fontsize=9)
    prefix = "CODE CHECK (ImageNet backbone, untrained head; not results).\n" if a.code_check else ""
    fig.suptitle(prefix + f"Grad-CAM: image regions driving each model's prediction ({round(a.fraction * 100)}% data, seed {a.seed})",
                 x=0.01, ha="left", fontsize=10, color="#b8302f" if a.code_check else TEXT)
    fig.text(0.01, 0.003, "Darker blue = stronger influence on the predicted class. Last feature map of MobileNetV3-Large.\n"
             "One image per class, picked at random (fixed seed). Illustration only, not a measurement.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95 if a.code_check else 0.965))
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig8_gradcam.{ext}", dpi=250)
    print(out_dir / "fig8_gradcam.png", "| maps with signal:", sum(v > 0 for v in raw_max), "of", len(raw_max))


if __name__ == "__main__":
    main()
