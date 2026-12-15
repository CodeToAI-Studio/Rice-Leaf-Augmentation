"""Analysis of the duplicate-augmentation extension (configs/extension_duplicates.md, section Analysis).

Every statistic comes from the unchanged src/analysis/analyze.py (paired t-interval, two-level
bootstrap, Holm), so the numbers are computed exactly as in the registered study.

  python -I tools/analyze_dup_extension.py            # all 95 runs must exist -> results/extension_duplicates/analysis/
  python -I tools/analyze_dup_extension.py --selftest # pipeline check on kdup_check vs the registered run:
                                                      # every difference must be exactly 0

Baseline for every comparison: the registered `none` run at 100% with the same seed
(results/runs/main/mnv3_kaggle_none_f100_s{seed}).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "analysis"))
sys.path.insert(0, str(ROOT / "src"))
import analyze as A  # noqa: E402  (unchanged)

SEEDS = (42, 123, 456, 789, 2026)
GROUPS = ("G1", "G2", "G3", "G4")
STEPS = (25, 50, 75, 100)
GROUP_NAME = {"G1": "Flips", "G2": "Rotations", "G3": "Same image", "G4": "Edited/near-copy", "all": "All copies"}
EXT = ROOT / "results" / "extension_duplicates"
SPLITS = ROOT / "data" / "splits" / "kaggle_dup"
B = A.B
RNG_SEED = 20261215


def conditions():
    out = [(f"kdup_{g}_p{p:03d}", g, p, "A") for g in GROUPS for p in STEPS]
    out.append(("kdup_all", "all", 100, "A"))
    out += [(f"kdup_rep_{g}", g, 100, "B") for g in ("G1", "G2")]
    return out


def load(run_dir: Path):
    m = json.loads((run_dir / "metrics.json").read_text())
    return {"m": m, "dir": run_dir}


def baseline(seed):
    return load(ROOT / "results" / "runs" / "main" / f"mnv3_kaggle_none_f100_s{seed}")


def ext_run(cond, seed):
    d = EXT / "runs" / f"mnv3_{cond}_none_f100_s{seed}"
    return load(d) if (d / "metrics.json").exists() else None


def added(cond, seed):
    p = SPLITS / cond / f"seed{seed}.json"
    return json.loads(p.read_text())["added"] if p.exists() else 0


def compare(runs_a, runs_b, rng, boot=True):
    """runs_a, runs_b: lists over SEEDS. Returns test and external paired summaries (points)."""
    d_test = [100 * (a["m"]["test"]["macro_f1"] - b["m"]["test"]["macro_f1"]) for a, b in zip(runs_a, runs_b)]
    d_ext = [100 * (a["m"]["external"]["macro_f1"] - b["m"]["external"]["macro_f1"]) for a, b in zip(runs_a, runs_b)]
    row = {f"test_{k}": v for k, v in A.paired_summary(d_test).items()}
    row["test_seed_diffs"] = " ".join(f"{d:.2f}" for d in d_test)
    if boot:
        pairs = []
        for a, b in zip(runs_a, runs_b):
            pa, ya = A.preds(a)
            pb, yb = A.preds(b)
            assert np.array_equal(ya, yb), "test sets differ: pairing broken"
            pairs.append((pa, pb, ya))
        k = len(runs_a[0]["m"]["config"]["classes"])
        row["test_boot_low"], row["test_boot_high"] = A.bootstrap_diff(pairs, k, rng, B)
    ext = A.paired_summary(d_ext)
    row.update({"ext_mean_diff": ext["mean_diff"], "ext_ci_low": ext["ci_low"], "ext_ci_high": ext["ci_high"], "ext_p": ext["p"]})
    return row


def per_class(runs_a, runs_b):
    classes = runs_a[0]["m"]["config"]["classes"]
    out = {}
    for i, c in enumerate(classes):
        d = [100 * (a["m"]["test"]["per_class_f1"][i] - b["m"]["test"]["per_class_f1"][i]) for a, b in zip(runs_a, runs_b)]
        out[c] = float(np.mean(d))
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def f2(v, nd=2, sign=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def selftest():
    rng = np.random.default_rng(RNG_SEED)
    a = [load(EXT / "runs" / "mnv3_kdup_check_none_f100_s42")]
    b = [baseline(42)]
    pa, _ = A.preds(a[0])
    pb, _ = A.preds(b[0])
    d = 100 * (a[0]["m"]["test"]["macro_f1"] - b[0]["m"]["test"]["macro_f1"])
    lo, hi = A.bootstrap_diff([(pa, pb, A.preds(b[0])[1])], 6, rng, 1000)
    ok = d == 0 and lo == 0 and hi == 0 and np.array_equal(pa, pb)
    print("selftest:", "passed (difference 0, bootstrap [0, 0])" if ok else f"FAILED d={d} boot=({lo},{hi})")
    return 0 if ok else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--selftest" in argv:
        return selftest()
    missing = [(c, s) for c, *_ in conditions() for s in SEEDS if ext_run(c, s) is None]
    if missing:
        print(f"{len(missing)} of {len(conditions()) * len(SEEDS)} runs missing; analysis waits until all have finished.")
        return 1

    rng = np.random.default_rng(RNG_SEED)
    out = EXT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    base = [baseline(s) for s in SEEDS]

    # one row per run
    flat = []
    for c, g, p, study in [("baseline", "none", 0, "-")] + conditions():
        for i, s in enumerate(SEEDS):
            r = base[i] if c == "baseline" else ext_run(c, s)
            row = A.flat_row(("main", "none", 1.0, s), r)
            row.update({"condition": c, "group": g, "step": p, "study": study, "added": 0 if c == "baseline" else added(c, s)})
            flat.append(row)
    write_csv(out / "all_runs.csv", flat)

    # each condition vs the baseline
    con = []
    for c, g, p, study in conditions():
        runs = [ext_run(c, s) for s in SEEDS]
        row = {"condition": c, "study": study, "group": g, "group_name": GROUP_NAME[g], "step": p,
               "added_mean": float(np.mean([added(c, s) for s in SEEDS])),
               **compare(runs, base, rng),
               "epochs_mean": float(np.mean([r["m"]["training"]["epochs"] for r in runs])),
               "train_seconds_mean": float(np.mean([r["m"]["training"]["train_seconds"] for r in runs]))}
        row.update({f"f1_{k}": v for k, v in per_class(runs, base).items()})
        con.append(row)
    fam = [r for r in con if r["study"] == "A" and r["step"] == 100]
    for r, q in zip(fam, A.holm([r["test_p"] for r in fam])):
        r["test_p_holm"] = float(q)
    write_csv(out / "vs_baseline.csv", con)

    # Study A - Study B: flip/rotation vs exact repeat, same originals and counts
    ab = []
    for g in ("G1", "G2"):
        ra = [ext_run(f"kdup_{g}_p100", s) for s in SEEDS]
        rb = [ext_run(f"kdup_rep_{g}", s) for s in SEEDS]
        ab.append({"comparison": f"{g} copies - repeats", "group_name": GROUP_NAME[g], **compare(ra, rb, rng)})
    for r, q in zip(ab, A.holm([r["test_p"] for r in ab])):
        r["test_p_holm"] = float(q)
    write_csv(out / "copies_vs_repeats.csv", ab)

    bm = np.mean([r["m"]["test"]["macro_f1"] for r in base]) * 100
    be = np.mean([r["m"]["external"]["macro_f1"] for r in base]) * 100
    L = ["# Duplicate-augmentation extension: results", "",
         "Exploratory (configs/extension_duplicates.md). MobileNetV3-Large, `none` arm, 100% of distinct training photos plus copies; "
         "five registered seeds. Differences are in macro-F1 points against the registered `none` 100% run of the same seed "
         f"(baseline mean: test {bm:.2f}, external {be:.2f}). 95% t-interval (4 df) and two-level bootstrap ({B:,} resamples) for test; "
         "t-interval for external. Holm over the five 100% conditions of Study A, and separately over the two A − B comparisons.", "",
         "## Study A and B against the baseline", "",
         "| Condition | Group | Step | Added (mean) | Test Δ | t 95% CI | Bootstrap 95% CI | p | p Holm | External Δ | Ext 95% CI | Epochs |",
         "|---|---|---:|---:|---:|---|---|---:|---:|---:|---|---:|"]
    for r in con:
        name = r["condition"].replace("kdup_", "")
        L.append(f"| {name} | {r['group_name']} | {r['step']}% | {r['added_mean']:.0f} | {f2(r['test_mean_diff'])} | "
                 f"[{f2(r['test_ci_low'])}, {f2(r['test_ci_high'])}] | [{f2(r['test_boot_low'])}, {f2(r['test_boot_high'])}] | "
                 f"{f2(r['test_p'], 3, False)} | {f2(r.get('test_p_holm'), 3, False)} | {f2(r['ext_mean_diff'])} | "
                 f"[{f2(r['ext_ci_low'])}, {f2(r['ext_ci_high'])}] | {r['epochs_mean']:.1f} |")
    L += ["", "## Copies against exact repeats (A − B)", "",
          "| Comparison | Test Δ | t 95% CI | Bootstrap 95% CI | p | p Holm | External Δ | Ext 95% CI |",
          "|---|---:|---|---|---:|---:|---:|---|"]
    for r in ab:
        L.append(f"| {r['comparison']} | {f2(r['test_mean_diff'])} | [{f2(r['test_ci_low'])}, {f2(r['test_ci_high'])}] | "
                 f"[{f2(r['test_boot_low'])}, {f2(r['test_boot_high'])}] | {f2(r['test_p'], 3, False)} | "
                 f"{f2(r['test_p_holm'], 3, False)} | {f2(r['ext_mean_diff'])} | [{f2(r['ext_ci_low'])}, {f2(r['ext_ci_high'])}] |")
    classes = base[0]["m"]["config"]["classes"]
    L += ["", "## Per-class test F1 change (mean over seeds, points)", "",
          "| Condition | " + " | ".join(classes) + " |", "|---|" + "---:|" * len(classes)]
    for r in con:
        L.append(f"| {r['condition'].replace('kdup_', '')} | " + " | ".join(f2(r[f'f1_{c}'], 1) for c in classes) + " |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
