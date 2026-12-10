"""Fill result tokens in the manuscript from results/analysis/, so no number is copied by hand.

  python -I tools/fill_results.py                     # real analysis -> paper/draft/manuscript_filled.md
  python -I tools/fill_results.py --analysis results/_synthetic_pipeline/analysis   # code test
  python -I tools/fill_results.py --list              # print every available key

The source manuscript is never modified. Every token must resolve, or the script stops
and lists the ones that did not. It refuses to run unless tools/make_results.py wrote a
MANIFEST.md (so the preflight passed), and output made from synthetic results is written
next to them with a SYNTHETIC banner, never into paper/.

Token syntax (inside the manuscript):
  {{KEY}} or {{KEY|FMT}}      one value. FMT: a Python format such as .1f; pct (x100, 1 dp);
                              p (p-value: "< 0.001" or 3 dp); yn (yes/no)
  {{ci:contrast.B.A-C.fNNN}}  "+1.2 points (95% CI -0.3 to 2.7)" for a primary contrast
  {{ci:h2.B.fNNN}}            the same for policy - mixed
  {{table:NAME:BLOCK}}        a markdown table. NAME: summary, contrasts, h1, h2, exchange;
                              {{table:d14}} for the leaky-protocol comparison

Keys (B = block main/a12/a11, fNNN = fraction x100 as 010/025/050/100):
  contrast.B.A-C.fNNN.COL     contrasts.csv  (mean_diff, ci_low, ci_high, d_z, p, p_holm, boot_low, boot_high, sd, n_seeds)
  h1.B.fNNN.COL               h1.csv
  h2.B.fNNN.COL               h2.csv
  xr.B.ARM.fNNN.COL           exchange_rate.csv (arm_macro_f1, none_fraction_needed)
  sec.B.ARM.fNNN.COL          secondary.csv  (e.g. test_macro_f1_mean, external_macro_f1_mean, train_seconds_mean)
  d14.ARM.COL.mean|min|max    d14.csv summarised over seeds; d14.ARM.sSEED.COL per seed
  runs.n                      number of analysed runs
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MINUS = re.compile(r"(?<![\w.])-(?=\d)")
TOKEN = re.compile(r"\{\{([a-z][^{}]*)\}\}")  # starts with a letter, so {{...}} in prose is skipped
ARM_NAME = {"none": "None", "basic": "Basic", "policy": "Policy", "mixed": "Mixed-sample"}


def fkey(f) -> str:
    return f"f{round(float(f) * 100):03d}"


def parse(v: str):
    if v in ("", "None", "nan"):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def read(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, encoding="utf-8") as fh:
        return [{k: parse(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def load(ana: Path):
    """Flat key -> value dictionary, plus the raw tables."""
    T = {n: read(ana / f"{n}.csv") for n in ("all_runs", "contrasts", "h1", "h2", "exchange_rate", "secondary", "d14")}
    V = {"runs.n": len(T["all_runs"])}
    for r in T["contrasts"]:
        a, c = [s.strip() for s in r["contrast"].split("-")]
        for k, v in r.items():
            V[f"contrast.{r['block']}.{a}-{c}.{fkey(r['fraction'])}.{k}"] = v
    for name, short in (("h1", "h1"), ("h2", "h2")):
        for r in T[name]:
            for k, v in r.items():
                V[f"{short}.{r['block']}.{fkey(r['fraction'])}.{k}"] = v
    for name, short in (("exchange_rate", "xr"), ("secondary", "sec")):
        for r in T[name]:
            for k, v in r.items():
                V[f"{short}.{r['block']}.{r['arm']}.{fkey(r['fraction'])}.{k}"] = v
    by_arm = defaultdict(list)
    for r in T["d14"]:
        by_arm[r["arm"]].append(r)
        for k, v in r.items():
            V[f"d14.{r['arm']}.s{int(r['seed'])}.{k}"] = v
    for arm, rows in by_arm.items():
        for k in ("leaky_accuracy", "dedup_accuracy", "leaky_macro_f1", "dedup_macro_f1", "inflation_accuracy_points"):
            vals = [r[k] for r in rows if isinstance(r.get(k), float)]
            if vals:
                V[f"d14.{arm}.{k}.mean"], V[f"d14.{arm}.{k}.min"], V[f"d14.{arm}.{k}.max"] = float(np.mean(vals)), min(vals), max(vals)
    return V, T


def fmt(v, spec=None):
    if v is None:
        return "–"
    if spec == "yn" or isinstance(v, bool):
        return "yes" if v else "no"
    if spec == "p":
        return "< 0.001" if v < 0.001 else f"{v:.3f}"
    if spec == "pct":
        return f"{100 * v:.1f}"
    if spec:
        return format(v, spec)
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def ci_text(mean, lo, hi):
    return f"{mean:+.1f} points (95% CI {lo:.1f} to {hi:.1f})"


def pm(mean, sd, pct=True):
    if mean is None:
        return "–"
    s = 100 if pct else 1
    return f"{s * mean:.1f} ± {s * sd:.1f}" if sd is not None else f"{s * mean:.1f}"


def table(name, block, T):
    pct = lambda f: f"{round(float(f) * 100)}%"
    if name == "summary":
        rows = [r for r in T["secondary"] if r["block"] == block]
        if not rows:
            return []
        fr = sorted({r["fraction"] for r in rows})
        L = ["| Arm | " + " | ".join(pct(f) for f in fr) + " |", "|---|" + "---:|" * len(fr)]
        for arm in ARM_NAME:
            cells = {r["fraction"]: pm(r["test_macro_f1_mean"], r["test_macro_f1_sd"]) for r in rows if r["arm"] == arm}
            if cells:
                L.append(f"| {ARM_NAME[arm]} | " + " | ".join(cells.get(f, "–") for f in fr) + " |")
        return L + ["", "Test macro-F1 (%), mean ± SD over seeds."]
    if name == "contrasts":
        rows = [r for r in T["contrasts"] if r["block"] == block]
        if not rows:
            return []
        inferential = block == "main"
        head = "| Fraction | Contrast | Mean (points) | 95% CI | Bootstrap 95% CI | d_z |" + (" p | p (Holm) |" if inferential else "")
        L = [head, "|---|---|---:|---|---|---:|" + ("---:|---:|" if inferential else "")]
        for r in rows:
            line = (f"| {pct(r['fraction'])} | {r['contrast'].replace(' - ', ' − ')} | {r['mean_diff']:+.1f} | {r['ci_low']:.1f} to {r['ci_high']:.1f} "
                    f"| {r['boot_low']:.1f} to {r['boot_high']:.1f} | {fmt(r['d_z'])} |")
            if inferential:
                line += f" {fmt(r['p'], 'p')} | {fmt(r['p_holm'], 'p')} |"
            L.append(line)
        return L
    if name == "h1":
        rows = [r for r in T["h1"] if r["block"] == block]
        if not rows:
            return []
        L = ["| Fraction | basic − policy, CI low | Non-inferior | Cheaper | Time ratio | basic − mixed, CI low | Non-inferior | Cheaper | Time ratio | H1 holds |",
             "|---|---:|---|---|---:|---:|---|---|---:|---|"]
        for r in rows:
            L.append(f"| {pct(r['fraction'])} | {r['policy_basic_minus_adv_ci_low']:.1f} | {fmt(r['policy_noninferior'])} | {fmt(r['policy_basic_cheaper'])} "
                     f"| {fmt(r['policy_time_ratio_median'])} ({r['policy_time_ratio_range'].replace('-', '–')}) | {r['mixed_basic_minus_adv_ci_low']:.1f} | {fmt(r['mixed_noninferior'])} "
                     f"| {fmt(r['mixed_basic_cheaper'])} | {fmt(r['mixed_time_ratio_median'])} ({r['mixed_time_ratio_range'].replace('-', '–')}) | {fmt(r['h1_holds'])} |")
        return L + ["", "Non-inferior: lower 95% CI bound of basic − advanced above −2 points. Time ratio: basic / advanced training time, median (range) over seeds."]
    if name == "h2":
        rows = [r for r in T["h2"] if r["block"] == block]
        if not rows:
            return []
        L = ["| Fraction | policy − mixed (points) | 95% CI |", "|---|---:|---|"]
        L += [f"| {pct(r['fraction'])} | {r['policy_minus_mixed']:+.1f} | {r['ci_low']:.1f} to {r['ci_high']:.1f} |" for r in rows]
        change = rows[0]["sign_change_at"] if rows else None
        return L + ["", "Sign change at: " + (pct(change) if change else "none") + "."]
    if name == "exchange":
        rows = [r for r in T["exchange_rate"] if r["block"] == block]
        if not rows:
            return []
        fr = sorted({r["fraction"] for r in rows})
        L = ["| Arm | " + " | ".join(pct(f) for f in fr) + " |", "|---|" + "---:|" * len(fr)]
        for arm in ("basic", "policy", "mixed"):
            cells = {r["fraction"]: str(r["none_fraction_needed"]) for r in rows if r["arm"] == arm}
            if cells:
                L.append(f"| {ARM_NAME[arm]} | " + " | ".join(cells.get(f, "–") for f in fr) + " |")
        return L + ["", "Training fraction the none arm would need to match each arm's mean test macro-F1 (interpolated in log fraction)."]
    if name == "d14":
        rows = T["d14"]
        if not rows:
            return []
        L = ["| Arm | Seed | Leaky protocol accuracy (%) | Deduplicated accuracy (%) | Inflation (points) |", "|---|---:|---:|---:|---:|"]
        L += [f"| {ARM_NAME[r['arm']]} | {int(r['seed'])} | {100 * r['leaky_accuracy']:.1f} | {100 * r['dedup_accuracy']:.1f} | {r['inflation_accuracy_points']:+.1f} |" for r in rows]
        return L
    raise KeyError(f"unknown table {name!r}")


def resolve(tok, V, T):
    tok = tok.strip()
    if tok.startswith("table:"):
        parts = tok.split(":")
        if parts[1] != "d14" and len(parts) != 3:
            raise KeyError(tok)
        rows = table(parts[1], parts[2] if len(parts) == 3 else None, T)
        if not rows:
            raise KeyError(f"{tok} (no rows)")
        return "\n".join(rows)
    if tok.startswith("ci:"):
        base = tok[3:]
        col = "policy_minus_mixed" if base.startswith("h2.") else "mean_diff"
        keys = [f"{base}.{col}", f"{base}.ci_low", f"{base}.ci_high"]
        missing = [k for k in keys if V.get(k) is None]
        if missing:
            raise KeyError(", ".join(missing))
        return ci_text(*(V[k] for k in keys))
    key, _, spec = tok.partition("|")
    if key not in V:
        raise KeyError(key)
    return fmt(V[key], spec or None)


def fill(text, V, T):
    missing = []

    def sub(m):
        try:
            return MINUS.sub("\u2212", resolve(m.group(1), V, T))  # typographic minus for negative numbers
        except KeyError as e:
            missing.append(f"{m.group(0)} -> {e.args[0]}")
            return m.group(0)

    return TOKEN.sub(sub, text), missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default=str(ROOT / "results" / "analysis"))
    ap.add_argument("--manuscript", default=str(ROOT / "paper" / "draft" / "manuscript.md"))
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true", help="print every key and value, then stop")
    a = ap.parse_args(argv)
    ana = Path(a.analysis)
    manifest = ana / "MANIFEST.md"
    if not manifest.exists():
        sys.exit(f"no {manifest}: run tools/make_results.py first (its preflight must pass)")
    synthetic = "(SYNTHETIC)" in manifest.read_text(encoding="utf-8")
    V, T = load(ana)
    if a.list:
        for k in sorted(V):
            print(k, "=", fmt(V[k]))
        return 0
    src = Path(a.manuscript)
    text = src.read_text(encoding="utf-8")
    filled, missing = fill(text, V, T)
    n_tokens = len(TOKEN.findall(text))
    if missing:
        sys.exit(f"{len(missing)} of {n_tokens} tokens did not resolve:\n  " + "\n  ".join(missing))
    out = Path(a.out) if a.out else (ana.parent / "manuscript_filled.md" if synthetic else src.with_name(src.stem + "_filled.md"))
    if synthetic and out.resolve().is_relative_to((ROOT / "paper").resolve()):
        sys.exit("refusing to write a manuscript filled from SYNTHETIC results into paper/")
    banner = ("> **SYNTHETIC DATA: code test only. These numbers are not results.**\n\n" if synthetic else
              f"> Filled by tools/fill_results.py from `{ana.relative_to(ROOT) if ana.is_relative_to(ROOT) else ana}` "
              f"({n_tokens} tokens). Edit `{src.name}`, not this file.\n\n")
    out.write_text(banner + filled, encoding="utf-8")
    left = len(re.findall(r"\[RESULT", filled))
    print(f"{n_tokens} tokens filled -> {out}" + (f"  ({left} free-text [RESULT] placeholders remain for the author)" if left else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
