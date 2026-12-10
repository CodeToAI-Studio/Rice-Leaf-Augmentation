"""Pre-registered analysis (spec v1.0 §11-§12). Written before any result exists.

  python -I src/analysis/analyze.py            # reads results/runs, writes results/analysis/

Outputs: all_runs.csv, contrasts.csv (16 primary contrasts per block), h1.csv, h2.csv,
exchange_rate.csv, secondary.csv, d14.csv, report.md.
Inferential tests (p, Holm) only for the main block; other blocks are descriptive.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("none", "basic", "policy", "mixed")
FRACS = (0.10, 0.25, 0.50, 1.00)
SEEDS = (42, 123, 456, 789, 2026)
CONTRASTS = (("basic", "none"), ("policy", "basic"), ("mixed", "basic"), ("policy", "mixed"))
DELTA = 2.0          # H1 non-inferiority margin, macro-F1 points
B = 10_000           # bootstrap resamples
BLOCKS = ("main", "a12", "a11")


# ------------------------------------------------------------------ loading

def load_runs(res_root: Path):
    runs = {}
    for f in sorted(res_root.glob("*/*/metrics.json")):
        m = json.loads(f.read_text())
        c = m["config"]
        key = (c["block"], c["arm"], float(c["fraction"]), int(c["seed"]))
        runs[key] = {"m": m, "dir": f.parent}
    return runs


def flat_row(key, r):
    m, (block, arm, frac, seed) = r["m"], key
    t, te = m["training"], m.get("test", {})
    row = {"block": block, "model": m["config"]["model"], "dataset": m["config"]["dataset"], "arm": arm,
           "fraction": frac, "seed": seed, "n_train": m["config"]["n_train"],
           "test_macro_f1": te.get("macro_f1"), "test_accuracy": te.get("accuracy"), "test_auc": te.get("roc_auc"),
           "test_ece": te.get("ece"), "test_ece_ts": te.get("ece_ts"), "test_nll": te.get("nll"), "test_nll_ts": te.get("nll_ts"),
           "test_brier": te.get("brier"), "temperature": te.get("temperature"),
           "train_seconds": t["train_seconds"], "energy_wh": t["energy_wh"], "epochs": t["epochs"],
           "best_epoch": t["best_epoch"], "stopped": t["stopped"], "inference_ms": m.get("inference_ms_bs1_fp32")}
    if "external" in m:
        row["external_macro_f1"] = m["external"]["macro_f1"]
        row["external_accuracy"] = m["external"]["accuracy"]
    if "corruption" in m:
        cor = m["corruption"]
        row["unseen_corr_macro_f1"] = float(np.mean([v["macro_f1"] for k, v in cor.items() if k.split("_")[0] in ("blur", "noise", "jpeg")]))
        row["seen_corr_macro_f1"] = float(np.mean([v["macro_f1"] for k, v in cor.items() if k.startswith("brightness")]))
    for i, v in enumerate(te.get("per_class_f1", [])):
        row[f"test_f1_{m['config']['classes'][i]}"] = v
    return row


# ------------------------------------------------------------------ statistics

def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_summary(diffs):
    d = np.asarray(diffs, float)
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1) if n > 1 else float("nan")
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    p = float(stats.ttest_1samp(d, 0.0).pvalue) if n > 1 and sd > 0 else (1.0 if n > 1 else float("nan"))
    return {"n_seeds": n, "mean_diff": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half,
            "d_z": mean / sd if sd and sd > 0 else float("nan"), "p": p}


def macro_f1_batch(pred, y, k):
    """Macro-F1 for many resamples at once. pred, y: (B, n) int arrays."""
    Bn = pred.shape[0]
    off = (np.arange(Bn) * k)[:, None]
    tp = np.bincount((off + y)[pred == y].ravel(), minlength=Bn * k).reshape(Bn, k)
    pc = np.bincount((off + pred).ravel(), minlength=Bn * k).reshape(Bn, k)
    tc = np.bincount((off + y).ravel(), minlength=Bn * k).reshape(Bn, k)
    denom = pc + tc
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return f1.mean(1)


def bootstrap_diff(pairs, k, rng, b=B):
    """Two-level bootstrap of the mean paired macro-F1 difference, in points.
    Level 1: draw S seeds with replacement. Level 2: for every drawn seed, resample its
    test images with replacement (the same images for both arms, so the pairing holds).
    pairs: list over seeds of (pred_a, pred_b, y)."""
    S = len(pairs)
    seed_pick = rng.integers(0, S, size=(b, S))
    total = np.zeros(b)
    for j in range(S):
        for s in range(S):
            rows = np.flatnonzero(seed_pick[:, j] == s)
            if not len(rows):
                continue
            pa, pb, y = pairs[s]
            idx = rng.integers(0, len(y), size=(len(rows), len(y)))
            total[rows] += macro_f1_batch(pa[idx], y[idx], k) - macro_f1_batch(pb[idx], y[idx], k)
    est = 100 * total / S
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def preds(r, split="test"):
    z = np.load(r["dir"] / "logits.npz")
    return z[f"{split}_logits"].argmax(1), z[f"{split}_y"]


# ------------------------------------------------------------------ analyses

def contrasts(runs, block, rng, b=B):
    rows = []
    for f in FRACS:
        for a, c in CONTRASTS:
            seeds = [s for s in SEEDS if (block, a, f, s) in runs and (block, c, f, s) in runs]
            if not seeds:
                continue
            diffs, pairs = [], []
            for s in seeds:
                ra, rc = runs[(block, a, f, s)], runs[(block, c, f, s)]
                diffs.append(100 * (ra["m"]["test"]["macro_f1"] - rc["m"]["test"]["macro_f1"]))
                pa, ya = preds(ra)
                pc, yc = preds(rc)
                assert np.array_equal(ya, yc), f"test sets differ for seed {s}: pairing broken"
                pairs.append((pa, pc, ya))
            k = len(ra["m"]["config"]["classes"])
            row = {"block": block, "fraction": f, "contrast": f"{a} - {c}", **paired_summary(diffs)}
            row["boot_low"], row["boot_high"] = bootstrap_diff(pairs, k, rng, b)
            row["seed_diffs"] = " ".join(f"{d:.2f}" for d in diffs)
            rows.append(row)
    if block == "main":
        adj = holm([r["p"] for r in rows])
        for r, q in zip(rows, adj):
            r["p_holm"] = float(q)
    else:  # descriptive only (spec §11)
        for r in rows:
            r["p"] = r["p_holm"] = None
    return rows


def h1(con, runs, block):
    if not con:
        return []
    out = []
    for f in (0.10, 0.25, 0.50):
        res = {"block": block, "fraction": f}
        ok_all = True
        for adv in ("policy", "mixed"):
            r = next((x for x in con if x["fraction"] == f and x["contrast"] == f"{adv} - basic"), None)
            seeds = [s for s in SEEDS if (block, "basic", f, s) in runs and (block, adv, f, s) in runs]
            if r is None or not seeds:
                ok_all = False
                continue
            lo = -r["ci_high"]  # lower bound of (basic - adv)
            ni = lo > -DELTA
            tb = [runs[(block, "basic", f, s)]["m"]["training"] for s in seeds]
            ta = [runs[(block, adv, f, s)]["m"]["training"] for s in seeds]
            time_ratio = [x["train_seconds"] / y["train_seconds"] for x, y in zip(tb, ta)]
            e_ok = all(x["energy_wh"] is not None and y["energy_wh"] is not None for x, y in zip(tb, ta))
            energy_ratio = [x["energy_wh"] / y["energy_wh"] for x, y in zip(tb, ta)] if e_ok else []
            cheaper = (np.median([x["train_seconds"] for x in tb]) < np.median([y["train_seconds"] for y in ta])
                       and (not e_ok or np.median([x["energy_wh"] for x in tb]) < np.median([y["energy_wh"] for y in ta])))
            res |= {f"{adv}_basic_minus_adv_ci_low": lo, f"{adv}_noninferior": ni, f"{adv}_basic_cheaper": bool(cheaper),
                    f"{adv}_time_ratio_median": float(np.median(time_ratio)),
                    f"{adv}_time_ratio_range": f"{min(time_ratio):.2f}-{max(time_ratio):.2f}",
                    f"{adv}_energy_ratio_median": float(np.median(energy_ratio)) if energy_ratio else None}
            ok_all &= ni and cheaper
        res["h1_holds"] = ok_all
        out.append(res)
    return out


def h2(con, block):
    rows = sorted((x for x in con if x["contrast"] == "policy - mixed"), key=lambda x: x["fraction"])
    if not rows:
        return []
    first = np.sign(rows[0]["mean_diff"])
    change = next((r["fraction"] for r in rows[1:] if np.sign(r["mean_diff"]) != first), None)
    return [{"block": block, "fraction": r["fraction"], "policy_minus_mixed": r["mean_diff"], "ci_low": r["ci_low"],
             "ci_high": r["ci_high"], "sign_change_at": change} for r in rows]


def cell_means(runs, block, metric="macro_f1"):
    out = {}
    for a in ARMS:
        for f in FRACS:
            v = [runs[(block, a, f, s)]["m"]["test"][metric] for s in SEEDS if (block, a, f, s) in runs]
            if v:
                out[(a, f)] = float(np.mean(v))
    return out


def exchange_rate(runs, block):
    """Fraction 'none' needs to match each arm's mean macro-F1 (linear in log fraction)."""
    m = cell_means(runs, block)
    xs = [math.log(f) for f in FRACS if ("none", f) in m]
    ys = [m[("none", f)] for f in FRACS if ("none", f) in m]
    rows = []
    if len(xs) < 2:
        return rows
    for a in ARMS[1:]:
        for f in FRACS:
            if (a, f) not in m:
                continue
            target, need = m[(a, f)], None
            if target <= ys[0]:
                need = "<=10%"
            else:
                for i in range(len(xs) - 1):
                    if ys[i] < target <= ys[i + 1]:
                        x = xs[i] + (target - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
                        need = f"{100 * math.exp(x):.0f}%"
                        break
                need = need or "not reached"
            rows.append({"block": block, "arm": a, "fraction": f, "arm_macro_f1": target, "none_fraction_needed": need})
    return rows


SECONDARY = ("test_macro_f1", "test_accuracy", "test_auc", "test_ece", "test_ece_ts", "test_nll", "test_nll_ts",
             "external_macro_f1", "unseen_corr_macro_f1", "seen_corr_macro_f1", "train_seconds", "energy_wh", "epochs")


def secondary(flat):
    groups = defaultdict(list)
    for r in flat:
        groups[(r["block"], r["arm"], r["fraction"])].append(r)
    out = []
    for (block, arm, f), rs in sorted(groups.items()):
        row = {"block": block, "arm": arm, "fraction": f, "n_seeds": len(rs)}
        for k in SECONDARY:
            v = [r[k] for r in rs if r.get(k) is not None]
            row[f"{k}_mean"] = float(np.mean(v)) if v else None
            row[f"{k}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
        out.append(row)
    return out


def d14(runs):
    out = []
    for a in ("none", "basic"):
        for s in SEEDS:
            lk, dk = ("d14", a, 1.0, s), ("main", a, 1.0, s)
            if lk in runs and dk in runs:
                L, D = runs[lk]["m"]["test"], runs[dk]["m"]["test"]
                out.append({"arm": a, "seed": s, "leaky_accuracy": L["accuracy"], "dedup_accuracy": D["accuracy"],
                            "leaky_macro_f1": L["macro_f1"], "dedup_macro_f1": D["macro_f1"],
                            "inflation_accuracy_points": 100 * (L["accuracy"] - D["accuracy"])})
    return out


def completeness(runs, plan_path):
    if not plan_path.exists():
        return [], []
    with open(plan_path, encoding="utf-8") as fh:
        plan = list(csv.DictReader(fh))
    want = {(p["block"], p["arm"], float(p["fraction"]), int(p["seed"])) for p in plan}
    return sorted(want - set(runs)), sorted(set(runs) - want)


# ------------------------------------------------------------------ output

def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def md_table(rows, cols, heads):
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c)) if c != "p" and c != "p_holm" else fmt(r.get(c), 4) for c in cols) + " |")
    return out


def report(out_dir, con_all, h1_all, h2_all, ex_all, d14_rows, missing, extra, n_runs):
    L = ["# Analysis report (generated)", "",
         f"Runs found: {n_runs}. Missing from the plan: {len(missing)}. Not in the plan: {len(extra)}.", ""]
    if missing:
        L += ["Missing: " + ", ".join(f"{b}/{a}/{f}/{s}" for b, a, f, s in missing[:40]) + (" …" if len(missing) > 40 else ""), ""]
    for block in BLOCKS:
        rows = [r for r in con_all if r["block"] == block]
        if not rows:
            continue
        title = "Primary contrasts (inferential, Holm over 16)" if block == "main" else "Contrasts (descriptive only)"
        L += [f"## {block}: {title}", "", "Differences in test macro-F1 points, paired by seed.", ""]
        L += md_table(rows, ["fraction", "contrast", "n_seeds", "mean_diff", "ci_low", "ci_high", "boot_low", "boot_high", "d_z", "p", "p_holm"],
                      ["Fraction", "Contrast", "Seeds", "Mean", "95% CI low", "95% CI high", "Boot low", "Boot high", "d_z", "p", "p (Holm)"])
        L.append("")
        hr = [r for r in h1_all if r["block"] == block]
        if hr:
            L += [f"### {block}: H1 (non-inferiority, δ = {DELTA:g} points; basic must also be cheaper)", ""]
            L += md_table(hr, ["fraction", "policy_basic_minus_adv_ci_low", "policy_noninferior", "policy_basic_cheaper", "policy_time_ratio_median",
                               "mixed_basic_minus_adv_ci_low", "mixed_noninferior", "mixed_basic_cheaper", "mixed_time_ratio_median", "h1_holds"],
                          ["Fraction", "basic−policy CI low", "NI vs policy", "Cheaper", "Time ratio", "basic−mixed CI low", "NI vs mixed", "Cheaper", "Time ratio", "H1 holds"])
            L.append("")
        h2r = [r for r in h2_all if r["block"] == block]
        if h2r:
            L += [f"### {block}: H2 (policy − mixed)", ""]
            L += md_table(h2r, ["fraction", "policy_minus_mixed", "ci_low", "ci_high", "sign_change_at"],
                          ["Fraction", "policy − mixed", "CI low", "CI high", "Sign changes at"])
            L.append("")
        exr = [r for r in ex_all if r["block"] == block]
        if exr:
            L += [f"### {block}: exchange rate", ""]
            L += md_table(exr, ["arm", "fraction", "arm_macro_f1", "none_fraction_needed"], ["Arm", "Fraction", "Arm macro-F1", "'none' needs"])
            L.append("")
    if d14_rows:
        L += ["## D14: leaky protocol vs deduplicated protocol (100%)", ""]
        L += md_table(d14_rows, ["arm", "seed", "leaky_accuracy", "dedup_accuracy", "inflation_accuracy_points"],
                      ["Arm", "Seed", "Leaky acc.", "Dedup acc.", "Inflation (points)"])
        L.append("")
    (out_dir / "report.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis"))
    ap.add_argument("--plan", default=str(ROOT / "experiments" / "run_plan.csv"))
    ap.add_argument("--boot", type=int, default=B)
    a = ap.parse_args(argv)
    runs = load_runs(Path(a.results))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261210)
    flat = [flat_row(k, r) for k, r in sorted(runs.items())]
    con_all, h1_all, h2_all, ex_all = [], [], [], []
    for block in BLOCKS:
        con = contrasts(runs, block, rng, a.boot)
        con_all += con
        h1_all += h1(con, runs, block)
        h2_all += h2(con, block)
        ex_all += exchange_rate(runs, block)
    d14_rows = d14(runs)
    missing, extra = completeness(runs, Path(a.plan))
    for name, rows in (("all_runs", flat), ("contrasts", con_all), ("h1", h1_all), ("h2", h2_all),
                       ("exchange_rate", ex_all), ("secondary", secondary(flat)), ("d14", d14_rows)):
        write_csv(out / f"{name}.csv", rows)
    report(out, con_all, h1_all, h2_all, ex_all, d14_rows, missing, extra, len(runs))
    print(f"{len(runs)} runs analysed -> {out}")


if __name__ == "__main__":
    sys.exit(main())
