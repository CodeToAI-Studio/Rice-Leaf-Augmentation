"""Decode every image once into a 256x256 RGB uint8 cache (spec v1.0 §4.4).

EXIF orientation is applied, then the whole image is resized to 256x256 (no crop,
aspect not preserved, PIL bilinear with antialiasing). Each file's SHA-256 is checked
against the audit manifest, so a changed raw file stops the build.

Caches (data/processed/cache/):
  kaggle    all 2,628 Kaggle files (covers the deduplicated splits and the D14 leaky splits)
  munna     every image used by the RiceLeafDiseaseBD splits
  external  the 2,401 external-test images

  python -I src/data/cache.py build kaggle munna external
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from audit.data_audit import DATASETS, RAW  # noqa: E402

CACHE = ROOT / "data" / "processed" / "cache"
SPLITS = ROOT / "data" / "splits"
SIZE = 256

# cache name -> split folders whose rows it must contain
SOURCES = {
    "kaggle": ["kaggle", "kaggle_leaky_d14", "pilot/kaggle"],
    "munna": ["riceleafdiseasebd", "pilot/riceleafdiseasebd"],
    "external": ["external"],
}
# split folder -> cache name
CACHE_OF = {"kaggle": "kaggle", "kaggle_leaky_d14": "kaggle", "pilot/kaggle": "kaggle",
            "riceleafdiseasebd": "munna", "pilot/riceleafdiseasebd": "munna", "external": "external"}


def read_csv(path: Path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_image(path: Path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = im.resize((SIZE, SIZE), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8), hashlib.sha256(data).hexdigest()


def wanted(name: str):
    """Unique (dataset, relpath, sha256) rows needed by a cache, sorted."""
    keys = {}
    for folder in SOURCES[name]:
        d = SPLITS / folder
        if not d.exists():
            continue
        for f in sorted(d.glob("*.csv")):
            for r in read_csv(f):
                keys[(r["dataset"], r["relpath"])] = r["sha256"]
    return sorted((ds, rel, sha) for (ds, rel), sha in keys.items())


def build(name: str):
    rows = wanted(name)
    arr = np.lib.format.open_memmap(CACHE / f"{name}.tmp.npy", mode="w+", dtype=np.uint8, shape=(len(rows), SIZE, SIZE, 3))
    for i, (ds, rel, sha) in enumerate(rows):
        img, got = load_image(RAW / DATASETS[ds] / rel)
        if got != sha:
            raise RuntimeError(f"SHA-256 mismatch for {ds}/{rel}")
        arr[i] = img
        if (i + 1) % 500 == 0:
            print(f"  {name}: {i + 1}/{len(rows)}", flush=True)
    arr.flush()
    del arr
    (CACHE / f"{name}.tmp.npy").replace(CACHE / f"{name}.npy")
    with open(CACHE / f"{name}_index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["i", "dataset", "relpath", "sha256"])
        for i, r in enumerate(rows):
            w.writerow([i, *r])
    print(f"{name}: {len(rows)} images -> {CACHE / (name + '.npy')}")


class Cache:
    """In-RAM image array plus (dataset, relpath) -> row lookup."""

    def __init__(self, name: str):
        self.name = name
        self.images = np.load(CACHE / f"{name}.npy")  # fully loaded into RAM
        self.index = {(r["dataset"], r["relpath"]): int(r["i"]) for r in read_csv(CACHE / f"{name}_index.csv")}
        self.sha = {(r["dataset"], r["relpath"]): r["sha256"] for r in read_csv(CACHE / f"{name}_index.csv")}

    def rows_to_indices(self, rows):
        idx = []
        for r in rows:
            key = (r["dataset"], r["relpath"])
            if self.sha[key] != r["sha256"]:
                raise RuntimeError(f"cache/split SHA mismatch for {key}")
            idx.append(self.index[key])
        return np.asarray(idx, dtype=np.int64)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("names", nargs="+", choices=sorted(SOURCES))
    args = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    for n in args.names:
        build(n)


if __name__ == "__main__":
    sys.exit(main())
