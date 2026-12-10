"""The 250-run plan and a runner that executes it (spec v1.0 §8, §9).

Order: all runs are shuffled with seed 20261210. The runs that the fixed cut order
could drop (A12 and A11 at seeds 789 and 2026) are shuffled separately and placed
last, so a cut never leaves a block with unequal seeds.

  python -I src/run_plan.py make            # writes experiments/run_plan.csv (once)
  python -I src/run_plan.py status
  python -I src/run_plan.py run --limit 5   # next 5 pending runs, each in a fresh process
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments" / "run_plan.csv"
FAILS = ROOT / "logs" / "run_failures.csv"
ORDER_SEED = 20261210
SEEDS = (42, 123, 456, 789, 2026)
ARMS = ("none", "basic", "policy", "mixed")
FRACS = (0.10, 0.25, 0.50, 1.00)
CUT_SEEDS = (789, 2026)


def all_runs():
    runs = []
    for block, model, dataset in (("main", "mnv3", "kaggle"), ("a12", "effb0", "kaggle"), ("a11", "mnv3", "munna")):
        for arm in ARMS:
            for f in FRACS:
                for s in SEEDS:
                    runs.append(dict(block=block, model=model, dataset=dataset, arm=arm, fraction=f, seed=s))
    for arm in ("none", "basic"):
        for s in SEEDS:
            runs.append(dict(block="d14", model="mnv3", dataset="kaggle_leaky", arm=arm, fraction=1.0, seed=s))
    for r in runs:
        r["run_id"] = f"{r['model']}_{r['dataset']}_{r['arm']}_f{round(r['fraction'] * 100):03d}_s{r['seed']}"
        r["cuttable"] = int(r["block"] in ("a12", "a11") and r["seed"] in CUT_SEEDS)
    return runs


def make():
    if PLAN.exists():
        sys.exit(f"{PLAN} exists; the order is fixed once made")
    runs = all_runs()
    rng = np.random.default_rng(ORDER_SEED)
    core = [r for r in runs if not r["cuttable"]]
    tail = [r for r in runs if r["cuttable"]]
    ordered = [core[i] for i in rng.permutation(len(core))] + [tail[i] for i in rng.permutation(len(tail))]
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    with open(PLAN, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["order", "block", "model", "dataset", "arm", "fraction", "seed", "cuttable", "run_id"])
        w.writeheader()
        for i, r in enumerate(ordered, 1):
            w.writerow({"order": i, **r})
    print(f"{len(ordered)} runs -> {PLAN} ({len(tail)} cuttable runs last)")


def read_plan():
    with open(PLAN, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def done(r):
    return (ROOT / "results" / "runs" / r["block"] / r["run_id"] / "metrics.json").exists()


def status():
    plan = read_plan()
    tot, fin = Counter(r["block"] for r in plan), Counter(r["block"] for r in plan if done(r))
    for b in ("main", "d14", "a12", "a11"):
        print(f"{b:5s} {fin[b]:3d}/{tot[b]}")
    print(f"total {sum(fin.values())}/{len(plan)}")


def log_failure(r, attempt, code, seconds):
    new = not FAILS.exists()
    with open(FAILS, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "block", "run_id", "attempt", "exit_code", "seconds"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), r["block"], r["run_id"], attempt, code, round(seconds)])


def run(limit, block, workers, retries=2):
    pending = [r for r in read_plan() if not done(r) and (block is None or r["block"] == block)]
    for r in pending[:limit]:
        cmd = [sys.executable, "-I", str(ROOT / "src" / "train.py"), "--block", r["block"], "--model", r["model"],
               "--dataset", r["dataset"], "--arm", r["arm"], "--fraction", r["fraction"], "--seed", r["seed"],
               "--workers", str(workers)]
        for attempt in range(1, retries + 2):  # same seed and config on every attempt (spec §8)
            print(f"[{r['order']}/250] {r['block']} {r['run_id']} (attempt {attempt})", flush=True)
            t = time.perf_counter()
            code = subprocess.call(cmd, cwd=ROOT)
            if code == 0 and done(r):
                break
            log_failure(r, attempt, code, time.perf_counter() - t)
        else:
            sys.exit(f"{r['run_id']} failed {retries + 1} times; see {FAILS}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    sub.add_parser("status")
    r = sub.add_parser("run")
    r.add_argument("--limit", type=int, default=1)
    r.add_argument("--block", choices=["main", "d14", "a12", "a11"])
    r.add_argument("--workers", type=int, default=2)  # fixed by the pilot
    a = ap.parse_args(argv)
    {"make": make, "status": status}.get(a.cmd, lambda: run(a.limit, a.block, a.workers))()


if __name__ == "__main__":
    main()
