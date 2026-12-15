"""Classify every copy in the Kaggle dataset by how it differs from its original (configs/extension_duplicates.md).

For each copy group (group_t2 in results/audit/dup_groups.csv) the original is the first file name in sorted order,
the photo kept in the deduplicated dataset. Each other member is compared with it under all eight flips and
rotations, by perceptual hash and pixel by pixel at 128 x 128. Writes results/exploratory/duplicate_types.csv.

    python -I tools/duplicate_types.py
"""
import csv, collections, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "data/raw/rice_leaf_disease/_download/datasets/dedeikhsandwisaputra/rice-leafs-disease-dataset/versions/1/RiceLeafsDisease"
man = {r["relpath"]: r for r in csv.DictReader(open(ROOT/"results/audit/manifest.csv", encoding="utf-8")) if r["dataset"] == "kaggle"}
groups = collections.defaultdict(list)
for r in csv.DictReader(open(ROOT/"results/audit/dup_groups.csv", encoding="utf-8")):
    if r["dataset"] == "kaggle": groups[r["group_t2"]].append(r["relpath"])
NAMES = ["same orientation", "mirror left-right", "rotate 90", "rotate 90 + mirror", "rotate 180", "flip top-bottom", "rotate 270", "rotate 270 + mirror"]
def load(p):
    return np.asarray(Image.open(RAW / p).convert("RGB").resize((128, 128), Image.BILINEAR), dtype=np.float32)
def tf(a, i):
    a = np.rot90(a, i // 2, axes=(0, 1)); return np.fliplr(a) if i % 2 else a
out = []
for g, mem in groups.items():
    mem.sort(); rep = mem[0]
    if len(mem) == 1: continue
    A = load(rep)
    for c in mem[1:]:
        hc = int(man[c]["h0"], 16)
        d = [bin(hc ^ int(man[rep][f"h{i}"], 16)).count("1") for i in range(8)]
        B = load(c)
        # choose transform by pixels too (robust to pHash ties)
        errs = [np.abs(B - tf(A, i)).mean() for i in range(8)]
        i = int(np.argmin(errs)); T = tf(A, i)
        shift = (B - T).mean(axis=(0, 1))
        gB = B.mean(2) - B.mean(); gT = T.mean(2) - T.mean()
        corr = float((gB * gT).sum() / np.sqrt((gB**2).sum() * (gT**2).sum()))
        same_file = man[c]["sha256"] == man[rep]["sha256"]
        out.append(dict(relpath=c, cls=man[c]["cls"], group=g, original=rep, transform=NAMES[i],
            phash_transform=NAMES[int(np.argmin(d))], phash_dist=min(d), mean_abs_diff=round(float(errs[i]), 2),
            shift_r=round(float(shift[0]), 1), shift_g=round(float(shift[1]), 1), shift_b=round(float(shift[2]), 1),
            corr=round(corr, 4), identical_file=int(same_file)))
w = csv.DictWriter(open(ROOT/"results/exploratory/duplicate_types.csv", "w", newline="", encoding="utf-8"), fieldnames=list(out[0]))
w.writeheader(); w.writerows(out)
print("rows", len(out), "pixel vs phash transform disagree:", sum(o["transform"] != o["phash_transform"] for o in out))
