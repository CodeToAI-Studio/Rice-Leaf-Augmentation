"""Leak-safe, stratified, nested splits built from the data-audit outputs.

Inputs (from src/audit/data_audit.py): results/audit/manifest.csv,
dup_groups.csv, exact_duplicates.csv, near_pairs.csv.

Rules (see logs/data_audit_2026-12-09.md and configs/protocol_decisions.md):
- files that are byte-identical but sit in two class folders are excluded;
- optional deduplication keeps one file per same-class pHash<=2 group (D10);
- the split unit is the same-class pHash<=4 group, so near-copies never
  straddle train/val/test;
- splits are stratified by class; either one fixed split or a new split per
  seed (D11);
- training fractions are nested (10% within 25% within 50% within 100%),
  stratified by class, and drawn per seed (D8).

CLI examples
  python -I src/data/splits.py split --dataset kaggle --dedup --ratios 0.7 0.15 0.15 \
      --per-seed --seeds 42 123 456 789 2026 --out data/splits/draft_kaggle
  python -I src/data/splits.py external --out data/splits/draft_external
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "results" / "audit"
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
MODELLED = ("BLB", "BS", "H", "LB", "LS", "NBS")
FB_NAME = re.compile(r"^\d{6,}_\d{6,}_\d{6,}_n")  # Facebook-style download names (RiceLeafBD)


def _read(name):
    with open(AUDIT / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pool(dataset: str, classes=None, keep=None):
    """All usable images of one dataset, with group ids and file hash."""
    man = {(r["dataset"], r["relpath"]): r for r in _read("manifest.csv") if r["dataset"] == dataset}
    rows = []
    sha_cls = defaultdict(set)
    for (ds, rel), r in man.items():
        sha_cls[r["sha256"]].add(r["cls"])
    for g in _read("dup_groups.csv"):
        if g["dataset"] != dataset:
            continue
        m = man[(dataset, g["relpath"])]
        if m["readable"] != "1":
            continue
        if len(sha_cls[m["sha256"]]) > 1:      # identical file in two class folders
            continue
        if classes is not None and g["cls"] not in classes:
            continue
        row = {"dataset": dataset, "relpath": g["relpath"], "cls": g["cls"], "folder": g["group"],
               "group_t2": g["group_t2"], "group_t4": g["group_t4"], "sha256": m["sha256"]}
        if keep is None or keep(row):
            rows.append(row)
    return sorted(rows, key=lambda r: r["relpath"])


def dedup(rows):
    """One file per same-class pHash<=2 group (and per identical file): first relpath wins."""
    best = {}
    for r in rows:
        for key in (("g", r["group_t2"]),):
            if key not in best or r["relpath"] < best[key]["relpath"]:
                best[key] = r
    out, seen_sha = [], set()
    for r in sorted(best.values(), key=lambda r: r["relpath"]):
        if r["sha256"] in seen_sha:
            continue
        seen_sha.add(r["sha256"])
        out.append(r)
    return out


def _rng(*keys):
    h = hashlib.sha256("|".join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def assign_splits(rows, ratios, split_seed):
    """Group-aware stratified split. Groups never cross splits; per class, groups are
    shuffled and fill test, then val, then train, to the target image counts."""
    assert abs(sum(ratios) - 1) < 1e-9
    by_cls = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_cls[r["cls"]][r["group_t4"]].append(r)
    for cls in sorted(by_cls):
        groups = sorted(by_cls[cls])
        order = _rng("split", split_seed, cls).permutation(len(groups))
        n = sum(len(v) for v in by_cls[cls].values())
        targets = {"test": round(ratios[2] * n), "val": round(ratios[1] * n)}
        filled = {"test": 0, "val": 0}
        for gi in order:
            members = by_cls[cls][groups[gi]]
            dest = "train"
            for s in ("test", "val"):
                if filled[s] < targets[s]:
                    dest = s
                    break
            if dest != "train":
                filled[dest] += len(members)
            for r in members:
                r["split"] = dest
    return rows


def assign_fractions(rows, frac_seed, fractions=FRACTIONS):
    """Nested, class-stratified training fractions. frac_min = smallest fraction that
    contains the image (train only). At least one image per class at every fraction."""
    by_cls = defaultdict(list)
    for r in rows:
        r["frac_min"] = ""
        if r["split"] == "train":
            by_cls[r["cls"]].append(r)
    for cls in sorted(by_cls):
        items = sorted(by_cls[cls], key=lambda r: r["relpath"])
        order = _rng("frac", frac_seed, cls).permutation(len(items))
        n = len(items)
        cut = {f: max(1, math.ceil(f * n)) for f in fractions}
        for rank, i in enumerate(order):
            items[i]["frac_min"] = min(f for f in fractions if rank < cut[f])
    return rows


def build(dataset, dedup_on, ratios, seeds, per_seed, fixed_split_seed=2026, classes=None, leaky=False):
    """Returns {seed: rows}. Each seed's rows carry split and frac_min.
    leaky=True reproduces a plain stratified random split (each file is its own group;
    used only for the D14 leaky-protocol replication)."""
    base = load_pool(dataset, classes)
    if dedup_on:
        base = dedup(base)
    if leaky:
        base = [{**r, "group_t4": "file:" + r["relpath"]} for r in base]
    out = {}
    for s in seeds:
        rows = [dict(r) for r in base]
        assign_splits(rows, ratios, s if per_seed else fixed_split_seed)
        assign_fractions(rows, s)
        out[s] = rows
    return out


def external_pool():
    """External test set rules (decision D13, option b)."""
    use = {"sethy": {"BLB", "BS", "LB"}, "rimi": {"H"}, "bd5": {"H", "LB", "NBS"}, "dhan": {"BS", "LS", "LB"}}
    near = [p for p in _read("near_pairs.csv") if p["scope"] == "cross" and int(p["dist"]) <= 6]
    matched = {(p["ds_a"], p["path_a"]) for p in near}
    kaggle_sha = {r["sha256"] for r in _read("manifest.csv") if r["dataset"] == "kaggle"}
    rows = []
    for ds, cls in use.items():
        keep = None
        if ds == "rimi":
            keep = lambda r: not FB_NAME.match(r["relpath"].split("/")[-1])
        if ds == "dhan":
            keep = lambda r: r["folder"].startswith("Field")
        pool = load_pool(ds, cls, keep)
        bad = {r["group_t2"] for r in pool if (ds, r["relpath"]) in matched}
        pool = [r for r in pool if r["group_t2"] not in bad and r["sha256"] not in kaggle_sha]
        for r in dedup(pool):
            r["split"], r["frac_min"] = "external", ""
            rows.append(r)
    return rows


FIELDS = ["dataset", "relpath", "cls", "split", "frac_min", "group_t4", "group_t2", "sha256"]


def write(rows, path: Path, config: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["cls"], r["relpath"])))
    summary = {
        "config": config,
        "inputs_sha256": {n: file_sha(AUDIT / n) for n in ("manifest.csv", "dup_groups.csv", "exact_duplicates.csv", "near_pairs.csv")},
        "counts": {s: dict(sorted(Counter(r["cls"] for r in rows if r["split"] == s).items()))
                   for s in sorted({r["split"] for r in rows})},
        "train_by_fraction": {str(f): dict(sorted(Counter(r["cls"] for r in rows if r["split"] == "train"
                                                          and r["frac_min"] != "" and float(r["frac_min"]) <= f).items()))
                              for f in FRACTIONS} if any(r["split"] == "train" for r in rows) else {},
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("split")
    a.add_argument("--dataset", required=True)
    a.add_argument("--dedup", action="store_true")
    a.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    a.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 2026])
    a.add_argument("--per-seed", action="store_true")
    a.add_argument("--fixed-split-seed", type=int, default=2026)
    a.add_argument("--leaky", action="store_true", help="D14 only: ignore duplicate groups")
    a.add_argument("--out", required=True)
    e = sub.add_parser("external")
    e.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = ROOT / args.out
    if args.cmd == "split":
        cfg = {k: v for k, v in vars(args).items() if k not in ("cmd", "out")}
        for s, rows in build(args.dataset, args.dedup, args.ratios, args.seeds, args.per_seed, args.fixed_split_seed, leaky=args.leaky).items():
            sm = write(rows, out / f"seed{s}.csv", {**cfg, "seed": s})
            print(f"seed {s}: " + ", ".join(f"{k} {sum(v.values())}" for k, v in sm["counts"].items())
                  + f" | train@10% {sum(sm['train_by_fraction']['0.1'].values())}")
    else:
        rows = external_pool()
        sm = write(rows, out / "external.csv", {"rules": "D13 option b"})
        print("external:", {k: sum(v.values()) for k, v in sm["counts"].items()}, sm["counts"])


if __name__ == "__main__":
    sys.exit(main())
