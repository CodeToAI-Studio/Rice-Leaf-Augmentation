"""Exploratory ten-seed analysis (configs/extension_ten_seeds.md).

Runs the unchanged src/analysis/analyze.py on the 160 main-block runs: the 80 registered ones in
results/runs/main/ and the 80 extension runs in results/extension_ten_seeds/runs/main/. Only the seed
list is widened and the two result folders are read together; every statistic is computed as
pre-registered.

  python -I tools/analyze_extension.py          # -> results/extension_ten_seeds/analysis/
  python -I tools/analyze_extension.py --check  # registered runs only, into a scratch folder: must
                                                # reproduce results/analysis/contrasts.csv for main
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "analysis"))
sys.path.insert(0, str(ROOT / "src"))
import analyze as A  # noqa: E402  (unchanged)

EXT_SEEDS = (101, 202, 303, 404, 505)
EXT = ROOT / "results" / "extension_ten_seeds"


def main(argv=None):
    check = "--check" in (argv if argv is not None else sys.argv[1:])
    roots = [ROOT / "results" / "runs"] + ([] if check else [EXT / "runs"])
    original = A.load_runs

    def load_both(_):
        runs = {}
        for r in roots:
            runs.update({k: v for k, v in original(r).items() if k[0] == "main"})
        return runs

    A.load_runs = load_both
    A.SEEDS = tuple(A.SEEDS) + (() if check else EXT_SEEDS)
    out = (EXT / "_check") if check else (EXT / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    plan = out / "plan_main_ten_seeds.csv"
    with open(plan, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "arm", "fraction", "seed"])
        for s in A.SEEDS:
            for arm in ("none", "basic", "policy", "mixed"):
                for f in (0.1, 0.25, 0.5, 1.0):
                    w.writerow(["main", arm, f, s])
    A.main(["--results", str(ROOT / "results" / "runs"), "--out", str(out), "--plan", str(plan)])
    if check:
        def main_rows(p):
            return [r for r in csv.DictReader(open(p, encoding="utf-8")) if r["block"] == "main"]
        same = main_rows(out / "contrasts.csv") == main_rows(ROOT / "results" / "analysis" / "contrasts.csv")
        print("check: main contrasts identical to the registered analysis:", same)
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
