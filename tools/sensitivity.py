"""Sensitivity analysis for the primary contrasts (configs/extension_ten_seeds.md; no new runs).

  python -I tools/sensitivity.py      # reads results/analysis/contrasts.csv, writes results/exploratory/

For each main-block contrast, from the observed standard deviation of the paired differences (sd):
  - half-width of the 95% t-interval with n seeds: t(0.975, n-1) * sd / sqrt(n)
  - minimum detectable difference (MDD): the smallest true mean difference a two-sided paired t-test
    (alpha 0.05) detects with 80% power, from the noncentral t distribution
  - the largest true difference in the advanced arm's favour for which the H1 non-inferiority test
    (lower 95% bound of basic - advanced above -2) still succeeds with 80% power
for n = 5 (the registered design) and n = 10 (the extension). These use the observed sd as if it were
the true sd, so they are approximate design figures, not results.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
DELTA = 2.0
NS = (5, 10)


def power_two_sided(diff, sd, n, alpha=0.05):
    df, nc = n - 1, diff / (sd / np.sqrt(n))
    t = stats.t.ppf(1 - alpha / 2, df)
    lower = stats.nct.cdf(-t, df, nc)  # negligible for large nc, where scipy can return nan
    return stats.nct.sf(t, df, nc) + (0.0 if np.isnan(lower) else lower)


def mdd(sd, n, power=0.8):
    return optimize.brentq(lambda d: power_two_sided(d, sd, n) - power, 1e-6, 4 * sd)


def ni_power(true_diff, sd, n, alpha=0.05):
    """P(lower bound of a two-sided 95% CI of basic - advanced > -DELTA), true basic - advanced = true_diff."""
    df, se = n - 1, sd / np.sqrt(n)
    t = stats.t.ppf(1 - alpha / 2, df)
    return stats.nct.sf(t, df, (true_diff + DELTA) / se)


def ni_margin_ok(sd, n, power=0.8):
    """Most negative true basic - advanced for which non-inferiority still passes with 80% power."""
    if ni_power(0.0, sd, n) < power:
        return None
    return optimize.brentq(lambda d: ni_power(d, sd, n) - power, -DELTA, 0.0)


def main():
    rows = [r for r in csv.DictReader(open(ROOT / "results" / "analysis" / "contrasts.csv", encoding="utf-8"))
            if r["block"] == "main"]
    out = []
    for r in rows:
        sd = float(r["sd"])
        rec = {"fraction": r["fraction"], "contrast": r["contrast"], "observed_mean": round(float(r["mean_diff"]), 3),
               "sd_paired": round(sd, 3)}
        for n in NS:
            rec[f"ci_halfwidth_n{n}"] = round(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n), 3)
            rec[f"mdd80_n{n}"] = round(mdd(sd, n), 3)
            m = ni_margin_ok(sd, n)
            rec[f"ni_ok_down_to_n{n}"] = "not reachable" if m is None else round(m, 3)
        out.append(rec)
    dest = ROOT / "results" / "exploratory"
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "sensitivity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} contrasts -> {dest / 'sensitivity.csv'}")
    for rec in out:
        print(rec)


if __name__ == "__main__":
    main()
