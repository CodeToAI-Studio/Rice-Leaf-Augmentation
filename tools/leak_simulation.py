"""How often a random 80/10/10 split of the Kaggle dataset puts a copy of a test image into training.

Reproduces the figure in the paper (Introduction and Section 3.2): across 200 simulated random splits,
about 65% of test images have a copy in the training set (stratified splits, as the paper reports:
mean 64.8%, range 54.5-72.7%; plain splits: mean 64.9%, range 55.9-72.6%). An earlier one-off
calculation, recorded in logs/data_audit_2026-12-09.md, gave a range of 56-72% with different random draws.

Input:  results/audit/dup_groups.csv (from src/audit/data_audit.py). Two files are copies when they share
        `group_t2`, the threshold that leaves 1,382 distinct photographs out of 2,628 files.
Output: results/audit/leak_simulation.csv, one row per simulated split, and a summary on screen.

Two split schemes are simulated, because papers rarely say which they used:
  plain       shuffle all 2,628 files, first 80% train, last 10% test;
  stratified  the same within each class.
Each split uses random.Random(seed) with seeds 0-199, so the output is identical on every run.

    python -I tools/leak_simulation.py
"""
import csv
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ROOT / "results" / "audit" / "dup_groups.csv"
OUT = ROOT / "results" / "audit" / "leak_simulation.csv"
N_SPLITS = 200
TRAIN, TEST_START = 0.8, 0.9  # 80/10/10: train is the first 80%, test the last 10%


def split(indices, rng):
    rng.shuffle(indices)
    n = len(indices)
    return indices[:int(TRAIN * n)], indices[int(TEST_START * n):]


def simulate(rows, scheme, seed):
    rng = random.Random(seed)
    if scheme == "plain":
        train, test = split(list(range(len(rows))), rng)
    else:
        by_cls = defaultdict(list)
        for i, r in enumerate(rows):
            by_cls[r["cls"]].append(i)
        train, test = [], []
        for cls in sorted(by_cls):
            tr, te = split(by_cls[cls], rng)
            train += tr
            test += te
    train_groups = {rows[i]["group_t2"] for i in train}
    leaked = sum(rows[i]["group_t2"] in train_groups for i in test)
    return len(test), leaked


def main():
    if not GROUPS.exists():
        sys.exit(f"missing {GROUPS}; run src/audit/data_audit.py first")
    with GROUPS.open(encoding="utf-8", newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["dataset"] == "kaggle"), key=lambda r: r["relpath"])
    distinct = len({r["group_t2"] for r in rows})
    print(f"Kaggle files: {len(rows)}; distinct photographs: {distinct}; "
          f"copies: {len(rows) - distinct} ({(len(rows) - distinct) / len(rows):.1%})")

    out = []
    for scheme in ("plain", "stratified"):
        shares = []
        for seed in range(N_SPLITS):
            n_test, leaked = simulate(rows, scheme, seed)
            shares.append(leaked / n_test)
            out.append({"scheme": scheme, "seed": seed, "n_test": n_test, "n_leaked": leaked,
                        "share_leaked": f"{leaked / n_test:.4f}"})
        print(f"{scheme:>10}: test images with a copy in training: mean {statistics.mean(shares):.1%}, "
              f"range {min(shares):.1%}-{max(shares):.1%} over {N_SPLITS} splits")

    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
