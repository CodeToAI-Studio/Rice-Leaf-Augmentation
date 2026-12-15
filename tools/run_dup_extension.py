"""Exploratory extension (configs/extension_duplicates.md): add the dataset's own copies back, by augmentation group.

  python -I tools/run_dup_extension.py splits   # write split files under data/splits/kaggle_dup/ and check them
  python -I tools/run_dup_extension.py check    # retrain the registered none/100%/seed-42 run; logits must match
  python -I tools/run_dup_extension.py status
  python -I tools/run_dup_extension.py run      # all pending runs; resumes where it stopped
  python -I tools/run_dup_extension.py train ARGS...   # one run (used internally)

The training code is the unchanged src/train.py. This wrapper only registers the extension's split folders as
extra dataset keys (each reads the same Kaggle image cache) and moves each finished run out of results/runs/
into results/extension_duplicates/. Every training and evaluation setting is the registered one.

Groups (from results/exploratory/duplicate_types.csv): G1 flips, G2 rotations, G3 same image, G4 edited/near-copy.
A copy is added only if its original photo is in that seed's training split (no leakage). Validation and test
rows are copied unchanged from the registered split.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 456, 789, 2026)
GROUPS = ("G1", "G2", "G3", "G4")
GROUP_NAMES = {"G1": "flips", "G2": "rotations", "G3": "same image", "G4": "edited/near-copy"}
STEPS = (25, 50, 75, 100)
REG = ROOT / "data" / "splits" / "kaggle"
SPLITS = ROOT / "data" / "splits" / "kaggle_dup"
TYPES = ROOT / "results" / "exploratory" / "duplicate_types.csv"
MANIFEST = ROOT / "results" / "audit" / "manifest.csv"
GROUPS_CSV = ROOT / "results" / "audit" / "dup_groups.csv"
OUT = ROOT / "results" / "extension_duplicates"
MODELS_OUT = ROOT / "models" / "extension_duplicates"
LOG_FAILS = ROOT / "logs" / "dup_extension_failures.csv"
FIELDS = ["dataset", "relpath", "cls", "split", "frac_min", "group_t4", "group_t2", "sha256"]
CHECK = "kdup_check"


def group_of(r):
    if r["identical_file"] == "1":
        return "G3"
    if float(r["mean_abs_diff"]) >= 4:
        return "G4"
    t = r["transform"]
    if t == "same orientation":
        return "G3"
    if t in ("mirror left-right", "flip top-bottom"):
        return "G1"
    return "G2"


def conditions():
    c = [f"kdup_{g}_p{p:03d}" for g in GROUPS for p in STEPS] + ["kdup_all"] + [f"kdup_rep_{g}" for g in ("G1", "G2")]
    return c


def read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def nested_order(copies, seed, group):
    """Fixed random order, interleaved by class so every prefix keeps the group's class mix."""
    rng = random.Random(f"kdup-{seed}-{group}")
    by_cls = defaultdict(list)
    for r in sorted(copies, key=lambda r: r["relpath"]):
        by_cls[r["cls"]].append(r)
    keyed = []
    for cls in sorted(by_cls):
        items = by_cls[cls]
        rng.shuffle(items)
        n = len(items)
        keyed += [((i + 0.5) / n, cls, r["relpath"], r) for i, r in enumerate(items)]
    keyed.sort(key=lambda k: k[:3])
    return [k[3] for k in keyed]


def build_splits():
    types = read(TYPES)
    man = {r["relpath"]: r for r in read(MANIFEST) if r["dataset"] == "kaggle"}
    grp = {r["relpath"]: r for r in read(GROUPS_CSV) if r["dataset"] == "kaggle"}
    for t in types:
        t["group"] = group_of(t)
    summary = {}
    for seed in SEEDS:
        reg_path = REG / f"seed{seed}.csv"
        reg = read(reg_path)
        by_path = {r["relpath"]: r for r in reg}
        train_orig = {r["relpath"] for r in reg if r["split"] == "train"}
        usable = defaultdict(list)
        for t in types:
            if t["original"] in train_orig:
                usable[t["group"]].append(t)
        order = {g: nested_order(usable[g], seed, g) for g in GROUPS}

        def copy_row(t):
            m, o = man[t["relpath"]], by_path[t["original"]]
            return {"dataset": "kaggle", "relpath": t["relpath"], "cls": t["cls"], "split": "train",
                    "frac_min": o["frac_min"], "group_t4": grp[t["relpath"]]["group_t4"], "group_t2": grp[t["relpath"]]["group_t2"],
                    "sha256": m["sha256"]}

        def repeat_row(t):
            return dict(by_path[t["original"]])

        added = {}
        for g in GROUPS:
            n = len(order[g])
            for p in STEPS:
                added[f"kdup_{g}_p{p:03d}"] = [copy_row(t) for t in order[g][:math.ceil(p / 100 * n)]]
        added["kdup_all"] = [copy_row(t) for g in GROUPS for t in order[g]]
        for g in ("G1", "G2"):
            added[f"kdup_rep_{g}"] = [repeat_row(t) for t in order[g]]
        added[CHECK] = []

        for cond, rows in added.items():
            d = SPLITS / cond
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"seed{seed}.csv"
            with open(path, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows({k: r[k] for k in FIELDS} for r in reg + rows)
            info = {"condition": cond, "seed": seed, "registered_split": str(reg_path.relative_to(ROOT)).replace("\\", "/"),
                    "registered_sha256": hashlib.sha256(reg_path.read_bytes()).hexdigest(),
                    "added": len(rows), "added_by_class": dict(sorted(Counter(r["cls"] for r in rows).items())),
                    "usable_in_group": {g: len(order[g]) for g in GROUPS},
                    "order_seed": f"kdup-{seed}-<group>"}
            (d / f"seed{seed}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
            summary.setdefault(cond, {})[seed] = len(rows)
    check_splits()
    print("conditions x seeds (copies added):")
    for cond in conditions():
        print(f"  {cond:16s}", [summary[cond][s] for s in SEEDS])


def check_splits():
    """Leakage and integrity: registered rows unchanged; every added row is a training row whose original is in train."""
    types = {t["relpath"]: t for t in read(TYPES)}
    for seed in SEEDS:
        reg = read(REG / f"seed{seed}.csv")
        train_orig = {r["relpath"] for r in reg if r["split"] == "train"}
        heldout_groups = {r["group_t4"] for r in reg if r["split"] != "train"}
        for cond in conditions() + [CHECK]:
            rows = read(SPLITS / cond / f"seed{seed}.csv")
            assert rows[:len(reg)] == reg, f"{cond} seed{seed}: registered rows changed"
            extra = rows[len(reg):]
            for r in extra:
                assert r["split"] == "train", f"{cond}: added row not in train"
                src = types[r["relpath"]]["original"] if r["relpath"] in types else r["relpath"]
                assert src in train_orig, f"{cond} seed{seed}: {r['relpath']} has no original in train (leak)"
                assert r["group_t4"] not in heldout_groups, f"{cond} seed{seed}: {r['relpath']} shares a group with val/test"
            if cond.startswith("kdup_rep_"):
                assert all(r["relpath"] in train_orig for r in extra)
            elif cond != CHECK:
                assert all(r["relpath"] in types for r in extra)
    print("split check passed: registered rows unchanged; no added image has its original or group in validation or test")


def run_id(cond, seed):
    return f"mnv3_{cond}_none_f100_s{seed}"


def plan():
    rows = [(c, s) for s in SEEDS for c in conditions()]
    random.Random(20261215).shuffle(rows)
    return rows


def done(rid):
    return (OUT / "runs" / rid / "metrics.json").exists()


def train(argv):
    sys.path.insert(0, str(ROOT / "src"))
    import train as T  # the unchanged training module
    for d in sorted(p.name for p in SPLITS.iterdir() if p.is_dir()):
        T.DATA[d] = (f"kaggle_dup/{d}", "kaggle", True)
    return T.main(argv)


def move_out(rid):
    pairs = [(ROOT / "results" / "runs" / "main" / rid, OUT / "runs" / rid),
             (ROOT / "experiments" / "main" / rid, OUT / "experiments" / rid),
             (ROOT / "models" / f"main__{rid}.pt", MODELS_OUT / f"main__{rid}.pt")]
    for src, dst in pairs:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            shutil.move(str(src), str(dst))


def clear_partial(rid, attempt):
    park = OUT / "_failed" / f"{rid}_attempt{attempt}"
    for src in (ROOT / "results" / "runs" / "main" / rid, ROOT / "experiments" / "main" / rid):
        if src.exists():
            park.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(park / src.parent.parent.name))


def log_failure(rid, attempt, code, seconds):
    new = not LOG_FAILS.exists()
    with open(LOG_FAILS, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "run_id", "attempt", "exit_code", "seconds"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), rid, attempt, code, round(seconds)])


def one(cond, seed, retries=2):
    rid = run_id(cond, seed)
    if (ROOT / "results" / "runs" / "main" / rid).exists():
        clear_partial(rid, 0)
    cmd = [sys.executable, "-I", str(Path(__file__)), "train", "--block", "main", "--model", "mnv3", "--dataset",
           cond, "--arm", "none", "--fraction", "1.0", "--seed", str(seed), "--workers", "2"]
    for attempt in range(1, retries + 2):
        t = time.perf_counter()
        code = subprocess.call(cmd, cwd=ROOT)
        if code == 0 and (ROOT / "results" / "runs" / "main" / rid / "metrics.json").exists():
            move_out(rid)
            return
        log_failure(rid, attempt, code, time.perf_counter() - t)
        clear_partial(rid, attempt)
    sys.exit(f"{rid} failed {retries + 1} times; see {LOG_FAILS}")


def check():
    """Registered none/100%/seed 42 retrained through this wrapper must give byte-identical test logits."""
    rid = run_id(CHECK, 42)
    if not done(rid):
        one(CHECK, 42)
    reg = ROOT / "results" / "runs" / "main" / "mnv3_kaggle_none_f100_s42"
    new = OUT / "runs" / rid
    files = sorted(p.name for p in reg.iterdir() if "logit" in p.name)
    if not files:
        sys.exit(f"no logits files found in {reg}")
    bad = [f for f in files if (reg / f).read_bytes() != (new / f).read_bytes()]
    if bad:
        sys.exit(f"REPRODUCIBILITY CHECK FAILED: {bad} differ from the registered run; stop the extension")
    print(f"reproducibility check passed: {', '.join(files)} byte-identical to the registered run")


def run():
    if not done(run_id(CHECK, 42)):
        sys.exit("run the reproducibility check first: python -I tools/run_dup_extension.py check")
    rows = plan()
    total = len(rows)
    for cond, seed in rows:
        rid = run_id(cond, seed)
        if done(rid):
            continue
        n_done = sum(done(run_id(*r)) for r in rows)
        print(f"[{n_done + 1}/{total}] dup {rid}", flush=True)
        one(cond, seed)
    print(f"duplicate extension: {sum(done(run_id(*r)) for r in rows)}/{total} done")


def status():
    rows = plan()
    print(f"duplicate extension: {sum(done(run_id(*r)) for r in rows)}/{len(rows)} done; "
          f"check {'done' if done(run_id(CHECK, 42)) else 'pending'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "train":
        sys.exit(train(sys.argv[2:]))
    {"splits": build_splits, "check": check, "status": status, "run": run}[cmd]()
