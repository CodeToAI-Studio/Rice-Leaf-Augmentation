"""Data audit for the rice-leaf datasets.

Step 1 (`manifest`): walk every dataset folder, read each image, and record
file hash (SHA-256), format, mode, size, EXIF orientation, readability, and
eight perceptual hashes (pHash of the image under the 8 flips/rotations).

Step 2 (`dups`): find exact duplicates (same SHA-256) and near-duplicates
(pHash Hamming distance, minimum over the 8 flips/rotations) within each
dataset and between every dataset and the Kaggle primary dataset.

Only reads data/raw; writes to results/audit and figures/audit.
Run: python -I src/audit/data_audit.py manifest|dups|sheets
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dct

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "audit"
FIG = ROOT / "figures" / "audit"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# dataset key -> image root (relative to data/raw)
DATASETS = {
    "kaggle": "rice_leaf_disease/_download/datasets/dedeikhsandwisaputra/rice-leafs-disease-dataset/versions/1/RiceLeafsDisease",
    "munna": "riceleafdiseasebd_munna2026/extracted/RiceLeafDiseaseBD/Original images",
    "rimi": "riceleafbd_rimi2025/extracted/Original Images",
    "bd5": "riceleafdisease_bd5/extracted/RiceLeafBD",
    "dhan": "dhan_shomadhan/extracted/Dhan-Shomadhan",
    "sethy": "sethy2020/extracted/Rice Leaf Disease Images",
}

# raw folder name (lower-case, '_' -> ' ', stripped) -> canonical class
CLASS_MAP = {
    "bacterial leaf blight": "BLB", "bacterialblight": "BLB", "brownspot": "BS", "brown spot": "BS", "browon spot": "BS",
    "healthy": "H", "healthy leaf": "H", "normal leaf": "H",
    "leaf blast": "LB", "blast": "LB", "rice blast": "LB",
    "leaf scald": "LS", "leaf scaled": "LS",
    "narrow brown spot": "NBS",
    "leaf smut": "x_leaf_smut", "rice tungro": "x_tungro", "tungro": "x_tungro",
    "tungro virus": "x_tungro", "rice turgro": "x_tungro",
    "sheath blight": "x_sheath_blight", "shath blight": "x_sheath_blight",
}
HASH_T = 6          # pre-stated near-duplicate threshold (bits of 64)
KEEP_T = 12         # pairs kept for threshold calibration


def norm(name: str) -> str:
    return " ".join(name.replace("_", " ").lower().split())


def phash_bits(a: np.ndarray) -> int:
    """pHash as in the imagehash library: 2-D DCT of a 32x32 grey image, top-left 8x8 > median."""
    d = dct(dct(a, axis=0), axis=1)[:8, :8]
    bits = (d > np.median(d)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dihedral(a: np.ndarray):
    for k in range(4):
        r = np.rot90(a, k)
        yield r
        yield np.fliplr(r)


def inspect(args):
    ds, root, path = args
    rel = os.path.relpath(path, root).replace("\\", "/")
    parts = rel.split("/")
    raw_class = parts[-2].strip() if len(parts) >= 2 else ""
    group = "/".join(p.strip() for p in parts[:-2])
    row = {"dataset": ds, "relpath": rel, "group": group, "raw_class": raw_class,
           "cls": CLASS_MAP.get(norm(raw_class), "UNMAPPED"), "bytes": os.path.getsize(path),
           "ext": os.path.splitext(path)[1].lower(), "sha256": "", "format": "", "mode": "",
           "width": "", "height": "", "exif_orient": "", "readable": 0, "error": ""}
    try:
        data = open(path, "rb").read()
        row["sha256"] = hashlib.sha256(data).hexdigest()
        im = Image.open(io.BytesIO(data))
        row["format"], row["mode"] = im.format, im.mode
        row["width"], row["height"] = im.size
        try:
            row["exif_orient"] = im.getexif().get(274, "")
        except Exception:
            pass
        im.load()  # raises on truncated/corrupt data
        g = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
        for i, t in enumerate(dihedral(g)):
            row[f"h{i}"] = f"{phash_bits(t):016x}"
        row["readable"] = 1
    except Exception as e:  # record, never skip silently
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    return row


def cmd_manifest(workers: int):
    jobs, other = [], Counter()
    for ds, sub in DATASETS.items():
        root = RAW / sub
        assert root.is_dir(), root
        for dp, _, fs in os.walk(root):
            for f in sorted(fs):
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    jobs.append((ds, str(root), os.path.join(dp, f)))
                else:
                    other[(ds, os.path.splitext(f)[1].lower())] += 1
    print(f"{len(jobs)} image files; non-image files: {dict(other)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "relpath", "group", "raw_class", "cls", "bytes", "ext", "sha256", "format",
              "mode", "width", "height", "exif_orient", "readable", "error"] + [f"h{i}" for i in range(8)]
    with ProcessPoolExecutor(workers) as ex, open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for n, row in enumerate(ex.map(inspect, jobs, chunksize=32), 1):
            w.writerow(row)
            if n % 2000 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    print("manifest written", flush=True)


def load_manifest():
    with open(OUT / "manifest.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def hamming_min(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """q: (m,8) uint64 (all 8 transforms), r: (n,) uint64 (identity). -> (m,n) min distance."""
    return np.bitwise_count(q[:, :, None] ^ r[None, None, :]).min(axis=1)


def near_pairs(Hq, Hr, same: bool, chunk=128):
    out = []
    for s in range(0, len(Hq), chunk):
        d = hamming_min(Hq[s:s + chunk], Hr[:, 0])
        ii, jj = np.nonzero(d <= KEEP_T)
        for i, j in zip(ii, jj):
            i += s
            if same and j <= i:
                continue
            out.append((int(i), int(j), int(d[i - s, j])))
    return out


def cmd_dups():
    rows = [r for r in load_manifest() if r["readable"] == "1"]
    by = defaultdict(list)
    for r in rows:
        by[r["dataset"]].append(r)
    H = {k: np.array([[int(r[f"h{i}"], 16) for i in range(8)] for r in v], dtype=np.uint64) for k, v in by.items()}
    sha_index = defaultdict(list)
    for r in rows:
        sha_index[r["sha256"]].append(r)

    out_rows = []
    for ds in by:
        comps = [(ds, ds, True)] + ([(ds, "kaggle", False)] if ds != "kaggle" else [])
        for a, b, same in comps:
            for i, j, d in near_pairs(H[a], H[b], same):
                ra, rb = by[a][i], by[b][j]
                out_rows.append({"scope": "within" if same else "cross", "ds_a": a, "path_a": ra["relpath"],
                                 "cls_a": ra["cls"], "group_a": ra["group"], "ds_b": b, "path_b": rb["relpath"],
                                 "cls_b": rb["cls"], "group_b": rb["group"], "dist": d,
                                 "exact": int(ra["sha256"] == rb["sha256"])})
            print(f"{a} vs {b}: {sum(1 for o in out_rows if o['ds_a'] == a and o['ds_b'] == b)} pairs <= {KEEP_T}", flush=True)
    with open(OUT / "near_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(out_rows, key=lambda o: (o["ds_a"], o["ds_b"], o["dist"])))
    # exact duplicates by file hash (catches pairs the pHash step already covers, plus cross-dataset ones)
    ex = [(k, v) for k, v in sha_index.items() if len(v) > 1]
    with open(OUT / "exact_duplicates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sha256", "n", "members"])
        for k, v in ex:
            w.writerow([k, len(v), " | ".join(f"{r['dataset']}:{r['relpath']}" for r in v)])
    print(f"exact-duplicate sets: {len(ex)}", flush=True)


def cmd_groups():
    """Union-find duplicate groups within each dataset (same class only).

    Calibrated by eye on Kaggle contact sheets (figures/audit/pairs_*):
    d=0 12/12 true copies; d=2 ~10/12; d=4 ~half overall but mostly true when the
    class matches; d=6 mostly false. Cross-class matches inspected were all false
    (thin-leaf-on-white images collide), so pairs are linked only within a class.
    T=2: duplicate counts for reporting. T=4: groups kept together when splitting
    (a false merge only moves an image into its partner's split; a missed copy leaks).
    Without the same-class rule, chaining at d<=6 merged 909 Kaggle images into one group.
    """
    rows = [r for r in load_manifest() if r["readable"] == "1"]
    with open(OUT / "near_pairs.csv", encoding="utf-8") as fh:
        pairs = [p for p in csv.DictReader(fh) if p["scope"] == "within"]
    sha_groups = defaultdict(list)
    for r in rows:
        sha_groups[(r["dataset"], r["sha256"])].append(r["relpath"])
    out = {}
    for T in (2, 4):
        par = {}

        def find(x):
            par.setdefault(x, x)
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        for p in pairs:
            if int(p["dist"]) <= T and p["cls_a"] == p["cls_b"]:
                par[find((p["ds_a"], p["path_a"]))] = find((p["ds_b"], p["path_b"]))
        for (ds, _), members in sha_groups.items():
            for m in members[1:]:
                par[find((ds, m))] = find((ds, members[0]))
        out[T] = {(r["dataset"], r["relpath"]): find((r["dataset"], r["relpath"])) for r in rows}
    ids = {T: {root: f"g{T}_{i:05d}" for i, root in enumerate(sorted(set(m.values())))} for T, m in out.items()}
    with open(OUT / "dup_groups.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "relpath", "group", "cls", "group_t2", "group_t4"])
        for r in rows:
            k = (r["dataset"], r["relpath"])
            w.writerow([r["dataset"], r["relpath"], r["group"], r["cls"], ids[2][out[2][k]], ids[4][out[4][k]]])
    for ds in DATASETS:
        rs = [r for r in rows if r["dataset"] == ds]
        line = [f"{ds}: {len(rs)} images"]
        for T in (2, 4):
            g = defaultdict(list)
            for r in rs:
                g[out[T][(ds, r["relpath"])]].append(r)
            multi = [v for v in g.values() if len(v) > 1]
            mixed = [v for v in multi if len({r["cls"] for r in v}) > 1]
            split = [v for v in multi if len({r["group"] for r in v}) > 1]
            line.append(f"T{T}: {len(g)} groups, {sum(len(v) for v in multi)} imgs in {len(multi)} dup groups, "
                        f"largest {max((len(v) for v in multi), default=1)}, mixed-class groups {len(mixed)}, "
                        f"groups spanning folders {len(split)}")
        print(" | ".join(line))


def thumb(path, size=200):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    c = Image.new("RGB", (size, size), (235, 235, 235))
    c.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return c


def cmd_sheets(spec: str, n: int, seed: int):
    """spec: ds_a,ds_b,dmin,dmax  -> contact sheet of n random pairs in that distance band."""
    a, b, lo, hi = spec.split(",")
    lo, hi = int(lo), int(hi)
    with open(OUT / "near_pairs.csv", encoding="utf-8") as fh:
        pr = [p for p in csv.DictReader(fh) if p["ds_a"] == a and p["ds_b"] == b and lo <= int(p["dist"]) <= hi]
    rng = np.random.default_rng(seed)
    pick = [pr[i] for i in rng.permutation(len(pr))[:n]]
    S, cols = 200, 2
    rows_n = (len(pick) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (2 * S + 20), rows_n * (S + 30)), "white")
    dr = ImageDraw.Draw(sheet)
    for k, p in enumerate(pick):
        x, y = (k % cols) * (2 * S + 20), (k // cols) * (S + 30)
        sheet.paste(thumb(RAW / DATASETS[a] / p["path_a"]), (x, y))
        sheet.paste(thumb(RAW / DATASETS[b] / p["path_b"]), (x + S, y))
        dr.text((x + 2, y + S + 2), f"d={p['dist']} {p['cls_a']}|{p['cls_b']} {p['group_a'][:8]}|{p['group_b'][:8]}", fill="black")
    FIG.mkdir(parents=True, exist_ok=True)
    f = FIG / f"pairs_{a}_{b}_d{lo}-{hi}.png"
    sheet.save(f)
    print(f, len(pr), "pairs in band;", len(pick), "shown")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["manifest", "dups", "groups", "sheets"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--spec", default="kaggle,kaggle,0,6")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"manifest": lambda: cmd_manifest(a.workers), "dups": cmd_dups, "groups": cmd_groups,
     "sheets": lambda: cmd_sheets(a.spec, a.n, a.seed)}[a.cmd]()
