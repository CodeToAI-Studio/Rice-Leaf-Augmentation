"""One command from finished runs to every table and figure.

  python -I tools/make_results.py                       # real results, after all 250 runs
  python -I tools/make_results.py --accept-cut          # if the pre-registered cut was used
  python -I tools/make_results.py --synthetic           # code test on fake results

Steps:
  1. Preflight: every planned run is present and complete, configs match the plan, logits
     are finite, checkpoints exist, split files match their recorded hashes, and the training
     code is unchanged since the `prereg-v1.0` tag. Writes preflight.md.
  2. Pre-registered analysis (src/analysis/analyze.py).
  3. Figures 1-7 (src/figures/results_figures.py).
  4. Figure 8, Grad-CAM (src/figures/gradcam.py; needs the 100% seed-42 main checkpoints).
  5. The manifest: git commit, timings, and the SHA-256 of every output file. Real results:
     MANIFEST_REAL_RESULTS.md; the synthetic code test: MANIFEST_SYNTHETIC_CODE_TEST.md.
  6. Manuscript numbers (tools/fill_results.py): a filled copy of the draft; the draft itself
     is not modified.

Pre-registration guard: on real results the pipeline stops at the preflight unless every
planned run is present. The only allowed gap is the pre-registered cut (runs marked
cuttable in the plan), and only with --accept-cut. Test-set numbers are first computed in
step 2, so nothing is read early.

This file lives in tools/, not src/, because each run fingerprints src/ (code_sha256).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments" / "run_plan.csv"
TAG = "prereg-v1.0"
TRAINING_CODE = ["src/train.py", "src/models.py", "src/metrics.py", "src/data", "src/run_plan.py"]
N_CORRUPTION, N_EXT_SOURCES = 12, 4
EXTERNAL_DATASETS = {"kaggle", "kaggle_leaky"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else f"(git error: {r.stderr.strip()})"


def read_plan(path: Path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def add_synthetic_d14(res: Path):
    """Synthetic mode only: D14 runs made from the synthetic main none/basic 100% runs, with the
    leaky protocol's (fake) higher accuracy, so the D14 code path is exercised. Lives here, not
    in src/, so the per-run code fingerprint does not change while the real runs are going."""
    import shutil
    for src in sorted((res / "main").glob("mnv3_kaggle_*_f100_s*")):
        arm = src.name.split("_")[2]
        if arm not in ("none", "basic"):
            continue
        dst = res / "d14" / src.name.replace("mnv3_kaggle_", "mnv3_kaggle_leaky_")
        if dst.exists():
            continue
        shutil.copytree(src, dst)
        m = json.loads((dst / "metrics.json").read_text())
        m["config"] |= {"block": "d14", "dataset": "kaggle_leaky", "run_id": dst.name}
        m["test"]["accuracy"] = min(1.0, m["test"]["accuracy"] + 0.06)
        (dst / "metrics.json").write_text(json.dumps(m))


def plan_from_results(res: Path):
    """Synthetic mode: the 'plan' is whatever the synthetic generator wrote."""
    rows = []
    for f in sorted(res.glob("*/*/metrics.json")):
        c = json.loads(f.read_text())["config"]
        rows.append({k: str(c[k]) for k in ("block", "model", "dataset", "arm", "fraction", "seed", "run_id")} | {"cuttable": "0"})
    return rows


# ------------------------------------------------------------------ preflight

def check_run(p, res: Path, synthetic: bool):
    """Problems for one planned run (empty list = fine). Reads structure, never prints metric values."""
    d = res / p["block"] / p["run_id"]
    f = d / "metrics.json"
    if not f.exists():
        return ["missing"]
    probs = []
    m = json.loads(f.read_text())
    c = m.get("config", {})
    for k in ("block", "model", "dataset", "arm", "run_id"):
        if str(c.get(k)) != p[k]:
            probs.append(f"config {k}={c.get(k)!r}, plan says {p[k]!r}")
    if float(c.get("fraction", -1)) != float(p["fraction"]) or int(c.get("seed", -1)) != int(p["seed"]):
        probs.append("fraction/seed differ from plan")
    if c.get("pilot") or c.get("smoke"):
        probs.append("pilot/smoke run in results")
    need = ["training", "test", "corruption", "inference_ms_bs1_fp32"] + ([] if synthetic else ["val", "finished"])
    if p["dataset"] in EXTERNAL_DATASETS:
        need += ["external", "external_by_source"]
    probs += [f"no '{k}' section" for k in need if k not in m]
    if "corruption" in m and len(m["corruption"]) != N_CORRUPTION:
        probs.append(f"{len(m['corruption'])} corruption cells, expected {N_CORRUPTION}")
    if "external_by_source" in m and len(m["external_by_source"]) != N_EXT_SOURCES:
        probs.append(f"{len(m['external_by_source'])} external sources, expected {N_EXT_SOURCES}")
    t = m.get("training", {})
    if not t.get("epochs") or t.get("stopped") not in ("early_stopping", "max_epochs", "stage2_max"):
        probs.append(f"training ended oddly (epochs={t.get('epochs')}, stopped={t.get('stopped')})")
    z_path = d / "logits.npz"
    if not z_path.exists():
        probs.append("no logits.npz")
    else:
        z = np.load(z_path)
        bad = [k for k in z.files if not np.isfinite(z[k]).all()]
        if bad:
            probs.append("non-finite values in " + ", ".join(bad))
        if "test_logits" in z.files and "test_y" in z.files and len(z["test_logits"]) != len(z["test_y"]):
            probs.append("test logits and labels differ in length")
        if "test" in m and "test_y" in z.files and m["test"].get("n") not in (None, len(z["test_y"])):
            probs.append("test n in metrics.json differs from logits")
    if not synthetic:
        if not (ROOT / "models" / f"{p['block']}__{p['run_id']}.pt").exists():
            probs.append("no checkpoint")
        sf = c.get("split_file")
        if not sf or not (ROOT / sf).exists():
            probs.append(f"split file {sf!r} not found")
        elif sha256(ROOT / sf) != c.get("split_sha256"):
            probs.append("split file changed since the run")
    return probs


def training_code_check():
    """Training code must be byte-identical to the pre-registration tag (committed and on disk)."""
    if git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").startswith("(git error"):
        return [f"tag {TAG} not found"], []
    changed = git("diff", "--name-status", TAG, "--", *TRAINING_CODE)
    probs = [f"training code differs from {TAG}: {line}" for line in changed.splitlines() if line]
    other = [line for line in git("diff", "--name-status", TAG, "--", "src").splitlines() if line]
    untracked = git("ls-files", "--others", "--exclude-standard", "--", *TRAINING_CODE)
    probs += [f"untracked file in training code: {u}" for u in untracked.splitlines() if u]
    return probs, other


def preflight(res: Path, plan, synthetic: bool, accept_cut: bool):
    per_run = {p["run_id"]: check_run(p, res, synthetic) for p in plan}
    missing = [p for p in plan if per_run[p["run_id"]] == ["missing"]]
    broken = {rid: pr for rid, pr in per_run.items() if pr and pr != ["missing"]}
    planned = {(p["block"], p["run_id"]) for p in plan}
    extra = sorted(f"{f.parent.parent.name}/{f.parent.name}" for f in res.glob("*/*/metrics.json")
                   if (f.parent.parent.name, f.parent.name) not in planned)
    code_probs, src_changes = ([], []) if synthetic else training_code_check()

    cut_ok = bool(missing) and accept_cut and all(p["cuttable"] == "1" for p in missing)
    errors = []
    if missing and not cut_ok:
        why = " (some are not cuttable)" if accept_cut else ""
        errors.append(f"{len(missing)} planned runs missing{why}")
    if broken:
        errors.append(f"{len(broken)} runs incomplete or inconsistent")
    if extra:
        errors.append(f"{len(extra)} result folders not in the plan")
    errors += code_probs

    meta = {}
    if not synthetic:
        cfgs = [json.loads((res / p["block"] / p["run_id"] / "metrics.json").read_text())["config"]
                for p in plan if per_run[p["run_id"]] != ["missing"] and p["run_id"] not in broken]
        for key in ("gpu", "host"):
            meta[key] = sorted({c.get(key) for c in cfgs})
        meta["versions"] = sorted({json.dumps(c.get("versions"), sort_keys=True) for c in cfgs})
        meta["code_sha256 values"] = len({c.get("code_sha256") for c in cfgs})
        if len(meta["gpu"]) > 1:
            errors.append("runs used more than one GPU")
        if len(meta["versions"]) > 1:
            errors.append("runs used more than one software version set")

    fails = ROOT / "logs" / "run_failures.csv"
    n_fail = max(0, sum(1 for _ in open(fails, encoding="utf-8")) - 1) if fails.exists() else 0

    L = ["# Preflight (generated by tools/make_results.py)", "",
         f"Results folder: `{res.relative_to(ROOT) if res.is_relative_to(ROOT) else res}`" + ("  (SYNTHETIC)" if synthetic else ""),
         f"Planned runs: {len(plan)}. Present and complete: {len(plan) - len(missing) - len(broken)}. "
         f"Missing: {len(missing)}{' (pre-registered cut accepted)' if cut_ok else ''}. Broken: {len(broken)}. Not in plan: {len(extra)}.",
         f"Failed attempts logged (later retried): {n_fail}.", ""]
    if not synthetic:
        L += [f"Training code vs `{TAG}`: " + ("identical." if not code_probs else "**CHANGED**"),
              "Other changes in `src/` since the tag (do not affect training): " + (", ".join(f"{s.split(chr(9))[-1]} ({ {'A': 'added', 'M': 'modified', 'D': 'deleted'}.get(s[0], s[0]) })" for s in src_changes) or "none") + ".",
              f"Distinct `code_sha256` values across runs: {meta['code_sha256 values']} "
              "(the fingerprint covers all of `src/`, so new figure/analysis files change it; training code is checked above).",
              f"GPU: {', '.join(map(str, meta['gpu']))}. Host: {', '.join(map(str, meta['host']))}. Software version sets: {len(meta['versions'])}.", ""]
    if missing:
        L += ["## Missing runs", ""] + [f"- {p['block']}/{p['run_id']} (cuttable={p['cuttable']})" for p in missing[:300]] + [""]
    if broken:
        L += ["## Broken runs", ""] + [f"- {rid}: {'; '.join(pr)}" for rid, pr in sorted(broken.items())] + [""]
    if extra:
        L += ["## Not in the plan", ""] + [f"- {e}" for e in extra] + [""]
    L += ["## Verdict", "", "PASS" if not errors else "FAIL: " + "; ".join(errors), ""]
    return errors, "\n".join(L)


# ------------------------------------------------------------------ steps

def step(name, cmd, timings):
    print(f"\n== {name}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-I", *cmd], cwd=ROOT)
    timings.append((name, time.time() - t0, r.returncode))
    if r.returncode != 0:
        sys.exit(f"step failed: {name} (exit {r.returncode})")


REAL_NAME, SYNTH_NAME = "MANIFEST_REAL_RESULTS.md", "MANIFEST_SYNTHETIC_CODE_TEST.md"


def manifest(out_dirs, timings, res, synthetic, started):
    title = ("# SYNTHETIC CODE-TEST MANIFEST: fake numbers made to test the code. NOT RESULTS; never use in the paper."
             if synthetic else "# Manifest of the REAL results (generated by tools/make_results.py)")
    L = [title, "",
         f"Started {started}, finished {time.strftime('%Y-%m-%dT%H:%M:%S')}.",
         f"Git commit: {git('rev-parse', 'HEAD')}" + (" (working tree has uncommitted changes)" if git("status", "--porcelain") else ""),
         f"Results: `{res}`" + (" (SYNTHETIC)" if synthetic else ""), "",
         "| Step | Seconds | Exit |", "|---|---|---|"]
    L += [f"| {n} | {s:.0f} | {c} |" for n, s, c in timings]
    L += ["", "| File | SHA-256 |", "|---|---|"]
    for d in out_dirs:
        for f in sorted(p for p in d.rglob("*") if p.is_file() and not p.name.startswith("MANIFEST")):
            L.append(f"| `{f.relative_to(ROOT) if f.is_relative_to(ROOT) else f}` | `{sha256(f)[:16]}` |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="make fake results and run everything on them")
    ap.add_argument("--accept-cut", action="store_true", help="allow missing runs if all are pre-registered cuttable runs")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--no-gradcam", action="store_true")
    a = ap.parse_args(argv)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    if a.synthetic:
        base = ROOT / "results" / "_synthetic_pipeline"
        res, ana, fig = base / "runs", base / "analysis", base / "figures"
        if not (res / "SYNTHETIC").exists():
            subprocess.run([sys.executable, "-I", "src/analysis/synthetic.py", str(res)], cwd=ROOT, check=True)
        add_synthetic_d14(res)
        plan = plan_from_results(res)
        plan_path = None
    else:
        res, ana, fig = ROOT / "results" / "runs", ROOT / "results" / "analysis", ROOT / "figures" / "results"
        if (res / "SYNTHETIC").exists():
            sys.exit("results/runs contains a SYNTHETIC marker; refusing to treat it as real results")
        plan, plan_path = read_plan(PLAN), PLAN

    ana.mkdir(parents=True, exist_ok=True)
    errors, text = preflight(res, plan, a.synthetic, a.accept_cut)
    (ana / "preflight.md").write_text(text, encoding="utf-8")
    print(next(line for line in text.splitlines() if line.startswith("Planned runs")))
    if errors:
        sys.exit("preflight FAIL: " + "; ".join(errors) + f"\n(details: {ana / 'preflight.md'})")
    print("preflight PASS")
    if a.preflight_only:
        return 0

    timings = []
    cmd = ["src/analysis/analyze.py", "--results", str(res), "--out", str(ana), "--boot", str(a.boot)]
    if plan_path:
        cmd += ["--plan", str(plan_path)]
    else:
        cmd += ["--plan", str(ana / "_no_plan.csv")]
    step("analysis", cmd, timings)
    step("figures 1-7", ["src/figures/results_figures.py", "--results", str(res), "--out", str(fig)], timings)
    if a.synthetic or a.no_gradcam:
        print("\n== figure 8 (Grad-CAM): skipped" + (" (synthetic results have no checkpoints)" if a.synthetic else ""))
    else:
        step("figure 8 (Grad-CAM)", ["src/figures/gradcam.py"], timings)
    mname = SYNTH_NAME if a.synthetic else REAL_NAME
    for old in ("MANIFEST.md", REAL_NAME, SYNTH_NAME):  # never leave a manifest of another kind next to this one
        (ana / old).unlink(missing_ok=True)
    (ana / mname).write_text(manifest([ana, fig], timings, res, a.synthetic, started), encoding="utf-8")
    if (ROOT / "paper" / "draft" / "manuscript.md").exists():
        step("manuscript numbers", ["tools/fill_results.py", "--analysis", str(ana)], timings)
    else:  # e.g. a public copy made before the manuscript is published
        print("\n== manuscript numbers: skipped (no paper/draft/manuscript.md)")
    print(f"\ndone: {ana / 'report.md'}, figures in {fig}, manifest {ana / mname}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
