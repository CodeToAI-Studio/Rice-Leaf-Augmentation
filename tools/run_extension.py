"""Exploratory extension (configs/extension_ten_seeds.md): five more seeds for the main block.

  python -I tools/run_extension.py splits   # write split files for the new seeds (new files only)
  python -I tools/run_extension.py status
  python -I tools/run_extension.py run      # all pending runs; resumes where it stopped
  python -I tools/run_extension.py train ARGS...   # one run (used internally)

The training code is the unchanged src/train.py. This wrapper only widens its seed check to accept
the new seeds and moves each finished run out of results/runs/ into results/extension_ten_seeds/.
"""
from __future__ import annotations

import csv
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT_SEEDS = (101, 202, 303, 404, 505)
ARMS = ("none", "basic", "policy", "mixed")
FRACTIONS = ("0.1", "0.25", "0.5", "1.0")
OUT = ROOT / "results" / "extension_ten_seeds"
MODELS_OUT = ROOT / "models" / "extension_ten_seeds"
LOG_FAILS = ROOT / "logs" / "extension_failures.csv"


def run_id(arm, frac, seed):
    return f"mnv3_kaggle_{arm}_f{round(float(frac) * 100):03d}_s{seed}"


def plan():
    rows = [(a, f, s) for s in EXT_SEEDS for a in ARMS for f in FRACTIONS]
    random.Random(20261211).shuffle(rows)
    return rows


def done(rid):
    return (OUT / "runs" / "main" / rid / "metrics.json").exists()


def splits():
    target = ROOT / "data" / "splits" / "kaggle"
    tmp = OUT / "_splits_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    subprocess.run([sys.executable, "-I", "src/data/splits.py", "split", "--dataset", "kaggle", "--dedup", "--ratios",
                    "0.7", "0.15", "0.15", "--per-seed", "--seeds", *map(str, EXT_SEEDS),
                    "--out", str(tmp.relative_to(ROOT))], cwd=ROOT, check=True)
    for s in EXT_SEEDS:
        for ext in ("csv", "json"):
            dst = target / f"seed{s}.{ext}"
            if dst.exists():
                if dst.read_bytes() != (tmp / f"seed{s}.{ext}").read_bytes():
                    sys.exit(f"{dst} exists and differs; refusing to overwrite")
                continue
            shutil.copy2(tmp / f"seed{s}.{ext}", dst)
    shutil.rmtree(tmp)
    print("split files ready:", ", ".join(f"seed{s}" for s in EXT_SEEDS))


def train(argv):
    sys.path.insert(0, str(ROOT / "src"))
    import train as T  # the unchanged training module
    T.RUN_SEEDS = tuple(T.RUN_SEEDS) + EXT_SEEDS
    return T.main(argv)


def move_out(rid):
    pairs = [(ROOT / "results" / "runs" / "main" / rid, OUT / "runs" / "main" / rid),
             (ROOT / "experiments" / "main" / rid, OUT / "experiments" / "main" / rid),
             (ROOT / "models" / f"main__{rid}.pt", MODELS_OUT / f"main__{rid}.pt")]
    for src, dst in pairs:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            shutil.move(str(src), str(dst))


def clear_partial(rid, attempt):
    """A failed attempt leaves partial folders under results/runs/main: park them, never mix them in."""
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


def run(retries=2):
    rows = plan()
    pending = [r for r in rows if not done(run_id(*r))]
    for arm, frac, seed in pending:
        rid = run_id(arm, frac, seed)
        if (ROOT / "results" / "runs" / "main" / rid).exists():
            clear_partial(rid, 0)
        cmd = [sys.executable, "-I", str(Path(__file__)), "train", "--block", "main", "--model", "mnv3", "--dataset",
               "kaggle", "--arm", arm, "--fraction", frac, "--seed", str(seed), "--workers", "2"]
        for attempt in range(1, retries + 2):
            n_done = sum(done(run_id(*r)) for r in rows)
            print(f"[{n_done + 1}/80] ext {rid} (attempt {attempt})", flush=True)
            t = time.perf_counter()
            code = subprocess.call(cmd, cwd=ROOT)
            if code == 0 and (ROOT / "results" / "runs" / "main" / rid / "metrics.json").exists():
                move_out(rid)
                break
            log_failure(rid, attempt, code, time.perf_counter() - t)
            clear_partial(rid, attempt)
        else:
            sys.exit(f"{rid} failed {retries + 1} times; see {LOG_FAILS}")
    print(f"extension: {sum(done(run_id(*r)) for r in rows)}/80 done")


def status():
    rows = plan()
    print(f"extension: {sum(done(run_id(*r)) for r in rows)}/80 done")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "train":
        sys.exit(train(sys.argv[2:]))
    {"splits": splits, "status": status, "run": run}[cmd]()
