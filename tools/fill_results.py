"""Fill result tokens in the manuscript from results/analysis/, so no number is copied by hand.

  python -I tools/fill_results.py                     # real analysis -> paper/draft/manuscript_filled.md
  python -I tools/fill_results.py --analysis results/_synthetic_pipeline/analysis   # code test
  python -I tools/fill_results.py --list              # print every available key

The source manuscript is never modified. Every token must resolve, or the script stops
and lists the ones that did not. It refuses to run unless tools/make_results.py wrote a
a manifest (MANIFEST_REAL_RESULTS.md, so the preflight passed), and output made from synthetic results is written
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
  run.B.ARM.fNNN.COL.mean|median|sd   all_runs.csv over seeds (e.g. test_f1_BS, train_seconds, epochs)
  vsnone.B.ARM.fNNN.COL       difference of means from the none arm, in points (score columns)
  ext.B.ARM.fNNN.SRC.COL      external accuracy/macro_f1 per source; ext.B.ARM.fNNN.all.f1_CLASS per class
  extconf.B.ARM.fNNN.T.P      share of external class-T images predicted as P (pooled over seeds)
  sens.main.A-C.fNNN.COL      sensitivity analysis (results/exploratory/sensitivity.csv)
  x10.KEY, {{table:N:B:x10}}  the exploratory ten-seed analysis (results/extension_ten_seeds/analysis/)
  dup.COND.COL, dup.ab.G.COL  the exploratory duplicate extension (results/extension_duplicates/analysis/):
                              COND as in vs_baseline.csv without "kdup_" (G1_p100, all, rep_G1); G = G1/G2 for
                              copies - repeats; dup.base.test|ext = baseline mean macro-F1 (%);
                              {{ci:dup.COND}} / {{ci:dup.ab.G}} on test macro-F1; {{table:dup}} the full table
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


def load(ana: Path, exploratory: bool = True):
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
    add_run_keys(V, T["all_runs"])
    add_external_keys(V, ana.parent / "runs")
    if exploratory:
        add_exploratory_keys(V, T, ana.parent)
    return V, T


def add_exploratory_keys(V, T, results: Path):
    """Exploratory analyses (configs/extension_ten_seeds.md), only when their files exist:
      sens.main.A-C.fNNN.COL     results/exploratory/sensitivity.csv
      x10.<any key above>        the ten-seed analysis in results/extension_ten_seeds/analysis/
    Tables of the ten-seed analysis: {{table:NAME:BLOCK:x10}}."""
    for r in read(results / "exploratory" / "sensitivity.csv"):
        a, c = [s.strip() for s in r["contrast"].split("-")]
        for k, v in r.items():
            V[f"sens.main.{a}-{c}.{fkey(r['fraction'])}.{k}"] = v
    dup = results / "extension_duplicates" / "analysis"
    if (dup / "vs_baseline.csv").exists():
        T["dup"] = read(dup / "vs_baseline.csv")
        for r in T["dup"]:
            for k, v in r.items():
                V[f"dup.{r['condition'].replace('kdup_', '')}.{k}"] = v
        for r in read(dup / "copies_vs_repeats.csv"):
            for k, v in r.items():
                V[f"dup.ab.{r['comparison'].split()[0]}.{k}"] = v
        base = [r for r in read(dup / "all_runs.csv") if r["condition"] == "baseline"]
        V["dup.base.test"] = 100 * float(np.mean([r["test_macro_f1"] for r in base]))
        V["dup.base.ext"] = 100 * float(np.mean([r["external_macro_f1"] for r in base]))
    ext = results / "extension_ten_seeds" / "analysis"
    if (ext / "contrasts.csv").exists():
        V10, T10 = load(ext, exploratory=False)
        V.update({f"x10.{k}": v for k, v in V10.items()})
        T["x10"] = T10


def add_run_keys(V, rows):
    """run.B.ARM.fNNN.COL.mean|median|sd over seeds, from all_runs.csv; vsnone.B.ARM.fNNN.COL is the
    difference of means from the none arm in points (x100), for score columns."""
    cells = defaultdict(list)
    for r in rows:
        if r.get("block") and r.get("arm") and r.get("fraction") is not None:
            cells[(r["block"], r["arm"], fkey(r["fraction"]))].append(r)
    for (b, arm, f), rs in cells.items():
        for col in rs[0]:
            vals = [r[col] for r in rs if isinstance(r.get(col), float) and not isinstance(r.get(col), bool)]
            if col in ("fraction", "seed", "n_train") or len(vals) != len(rs) or not vals or any(np.isnan(vals)):
                continue
            base = f"run.{b}.{arm}.{f}.{col}"
            V[base + ".mean"], V[base + ".median"] = float(np.mean(vals)), float(np.median(vals))
            V[base + ".sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    for (b, arm, f) in cells:
        for k in [k for k in V if k.startswith(f"run.{b}.{arm}.{f}.") and k.endswith(".mean")]:
            col = k[len(f"run.{b}.{arm}.{f}."):-len(".mean")]
            ref = V.get(f"run.{b}.none.{f}.{col}.mean")
            if ref is not None and (col.startswith(("test_f1", "test_macro", "test_acc", "external_", "unseen_", "seen_"))):
                V[f"vsnone.{b}.{arm}.{f}.{col}"] = 100 * (V[k] - ref)


def add_external_keys(V, runs_root: Path):
    """From each run's metrics.json (external set, primary-dataset models), means over seeds:
      ext.B.ARM.fNNN.SOURCE.accuracy|macro_f1   per source (bd5, dhan, rimi, sethy)
      ext.B.ARM.fNNN.all.f1_CLASS               per-class F1 on the whole external set
      extconf.B.ARM.fNNN.TRUE.PRED              share of TRUE-class images predicted as PRED (pooled over seeds)
    Missing fields (e.g. synthetic results) just leave the keys out."""
    import json
    groups = defaultdict(list)
    for p in sorted(runs_root.glob("*/*/metrics.json")) if runs_root.exists() else []:
        m = json.loads(p.read_text(encoding="utf-8"))
        c = m.get("config", {})
        if "external" not in m or not c.get("arm"):
            continue
        groups[(c.get("block"), c["arm"], fkey(c["fraction"]), tuple(c.get("classes", [])))].append(m)
    for (b, arm, f, classes), ms in groups.items():
        for s in sorted({s for m in ms for s in m.get("external_by_source", {})}):
            for col in ("accuracy", "macro_f1"):
                vals = [m["external_by_source"][s][col] for m in ms if s in m.get("external_by_source", {})]
                if len(vals) == len(ms):
                    V[f"ext.{b}.{arm}.{f}.{s}.{col}"] = float(np.mean(vals))
        if classes and all("per_class_f1" in m["external"] for m in ms):
            pc = np.mean([m["external"]["per_class_f1"] for m in ms], axis=0)
            for cls, v in zip(classes, pc):
                V[f"ext.{b}.{arm}.{f}.all.f1_{cls}"] = float(v)
        if classes and all("confusion" in m["external"] for m in ms):
            cm = np.sum([m["external"]["confusion"] for m in ms], axis=0).astype(float)
            rows = cm.sum(axis=1, keepdims=True)
            share = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
            for i, t in enumerate(classes):
                for j, pr in enumerate(classes):
                    V[f"extconf.{b}.{arm}.{f}.{t}.{pr}"] = float(share[i, j])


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
    m = f"{mean:+.1f}"
    if m in ("+0.0", "-0.0"):  # a mean that rounds to zero prints as 0.0, never -0.0 or +0.0
        m = "0.0"
    return f"{m} points (95% CI {lo:.1f} to {hi:.1f})"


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


def dup_table(rows):
    """Every condition of the duplicate extension against the baseline (points of macro-F1)."""
    def d1(x, sign=False):  # one decimal; a value that rounds to zero prints as 0.0, never -0.0
        x = round(x, 1) + 0.0
        return "0.0" if x == 0 else (f"{x:+.1f}" if sign else f"{x:.1f}")

    out = ["| Group | Added | Images | Test change (95% CI) | Bootstrap 95% CI | Holm p | External change (95% CI) |",
           "|---|---|---:|---|---|---:|---|"]
    for r in rows:
        added = "all copies" if r["condition"] == "kdup_all" else (
            "repeats" if r["study"] == "B" else f"{int(r['step'])}%")
        holm = fmt(r.get("test_p_holm"), "p") if r.get("test_p_holm") is not None else ""
        out.append(f"| {r['group_name']} | {added} | {r['added_mean']:.0f} | "
                   f"{d1(r['test_mean_diff'], True)} ({d1(r['test_ci_low'])} to {d1(r['test_ci_high'])}) | "
                   f"{d1(r['test_boot_low'])} to {d1(r['test_boot_high'])} | {holm} | "
                   f"{d1(r['ext_mean_diff'], True)} ({d1(r['ext_ci_low'])} to {d1(r['ext_ci_high'])}) |")
    return out


def resolve(tok, V, T):
    tok = tok.strip()
    if tok == "table:dup":
        if "dup" not in T:
            raise KeyError(f"{tok} (no duplicate-extension analysis)")
        return "\n".join(dup_table(T["dup"]))
    if tok.startswith("table:"):
        parts = tok.split(":")
        if parts[1] != "d14" and len(parts) not in (3, 4):
            raise KeyError(tok)
        src = T
        if len(parts) == 4:
            if parts[3] != "x10" or "x10" not in T:
                raise KeyError(f"{tok} (no ten-seed analysis)")
            src = T["x10"]
        rows = table(parts[1], parts[2] if len(parts) >= 3 else None, src)
        if not rows:
            raise KeyError(f"{tok} (no rows)")
        return "\n".join(rows)
    if tok.startswith("ci:"):
        base = tok[3:]
        col = "policy_minus_mixed" if base.startswith(("h2.", "x10.h2.")) else "mean_diff"
        keys = [f"{base}.{col}", f"{base}.ci_low", f"{base}.ci_high"]
        if base.startswith("dup."):
            keys = [f"{base}.test_mean_diff", f"{base}.test_ci_low", f"{base}.test_ci_high"]
        missing = [k for k in keys if V.get(k) is None]
        if missing:
            raise KeyError(", ".join(missing))
        return ci_text(*(V[k] for k in keys))
    key, _, spec = tok.partition("|")
    if key not in V:
        raise KeyError(key)
    return fmt(V[key], spec or None)


def exploratory_token(tok):
    """Tokens of the exploratory analyses (sensitivity, ten seeds), which a synthetic code test does not have."""
    tok = tok.strip()
    return (tok.startswith(("x10.", "sens.", "ci:x10.", "dup.", "ci:dup.")) or tok == "table:dup"
            or (tok.startswith("table:") and tok.endswith(":x10")))


def fill(text, V, T, skip_exploratory=False):
    missing = []

    def sub(m):
        try:
            return MINUS.sub("\u2212", resolve(m.group(1), V, T))  # typographic minus for negative numbers
        except KeyError as e:
            if skip_exploratory and exploratory_token(m.group(1)):
                return "[exploratory: not in the code test]"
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
    found = [ana / n for n in ("MANIFEST_REAL_RESULTS.md", "MANIFEST_SYNTHETIC_CODE_TEST.md", "MANIFEST.md") if (ana / n).exists()]
    if not found:
        sys.exit(f"no manifest in {ana}: run tools/make_results.py first (its preflight must pass)")
    manifest = found[0]
    synthetic = manifest.name == "MANIFEST_SYNTHETIC_CODE_TEST.md" or "(SYNTHETIC)" in manifest.read_text(encoding="utf-8")
    V, T = load(ana)
    if a.list:
        for k in sorted(V):
            print(k, "=", fmt(V[k]))
        return 0
    src = Path(a.manuscript)
    text = src.read_text(encoding="utf-8")
    filled, missing = fill(text, V, T, skip_exploratory=synthetic)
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
