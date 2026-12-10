"""Dec 11 pilot (spec v1.0 §8): seed 7, pilot splits, full schedule, no test data.

Measures time per run for the slowest and fastest conditions, picks the DataLoader
worker count, and repeats one run to measure rerun variation.

  python -I src/pilot.py run        # all pilot runs, sequentially
  python -I src/pilot.py summary    # table -> logs/pilot_2026-12-10.md
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "pilot"
EXP = ROOT / "experiments" / "pilot"

# (tag, model, dataset, arm, fraction, workers)
RUNS = [
    ("w2", "mnv3", "kaggle", "policy", 1.0, 2),
    ("w4", "mnv3", "kaggle", "policy", 1.0, 4),
    ("w6", "mnv3", "kaggle", "policy", 1.0, 6),
    ("rep1", "mnv3", "kaggle", "mixed", 1.0, 4),
    ("rep2", "mnv3", "kaggle", "mixed", 1.0, 4),
    ("small", "mnv3", "kaggle", "none", 0.10, 4),
    ("effb0", "effb0", "kaggle", "mixed", 1.0, 4),
    ("munna_small", "mnv3", "munna", "none", 0.10, 4),
    ("munna_full", "mnv3", "munna", "mixed", 1.0, 4),
]


def rid(model, dataset, arm, frac):
    return f"{model}_{dataset}_{arm}_f{round(frac * 100):03d}_s7"


def run():
    for tag, model, ds, arm, frac, w in RUNS:
        r = rid(model, ds, arm, frac)
        dst = RES / f"{r}__{tag}"
        if (dst / "metrics.json").exists():
            print(f"skip {tag} (done)")
            continue
        print(f"=== pilot {tag}: {r} workers {w} ({time.strftime('%H:%M:%S')})", flush=True)
        cmd = [sys.executable, "-I", str(ROOT / "src" / "train.py"), "--pilot", "--model", model, "--dataset", ds,
               "--arm", arm, "--fraction", str(frac), "--seed", "7", "--workers", str(w)]
        t = time.perf_counter()
        code = subprocess.call(cmd, cwd=ROOT)
        wall = time.perf_counter() - t
        if code != 0:
            print(f"!!! {tag} failed with exit code {code}", flush=True)
            continue
        for base in (RES, EXP):
            src, out = base / r, base / f"{r}__{tag}"
            if out.exists():
                shutil.rmtree(out)
            src.rename(out)
        (RES / f"{r}__{tag}" / "process_seconds.txt").write_text(f"{wall:.1f}\n")
    print("pilot finished", time.strftime("%H:%M:%S"), flush=True)


def summary():
    lines = ["| Tag | Run | Workers | Epochs (stop) | Best epoch | Train s | s/epoch | img/s | Wh | Val macro-F1 | Process s |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, model, ds, arm, frac, w in RUNS:
        d = RES / f"{rid(model, ds, arm, frac)}__{tag}"
        if not (d / "metrics.json").exists():
            lines.append(f"| {tag} | {rid(model, ds, arm, frac)} | {w} | not run | | | | | | | |")
            continue
        m = json.loads((d / "metrics.json").read_text())
        t = m["training"]
        ps = (d / "process_seconds.txt").read_text().strip()
        wh = f"{t['energy_wh']:.2f}" if t["energy_wh"] is not None else "n/a"
        lines.append(f"| {tag} | {rid(model, ds, arm, frac)} | {w} | {t['epochs']} ({t['stopped']}) | {t['best_epoch']} | "
                     f"{t['train_seconds']:.0f} | {t['train_seconds'] / t['epochs']:.1f} | {t['images_per_second']:.0f} | {wh} | "
                     f"{m['val']['macro_f1']:.3f} | {ps} |")
    print("\n".join(lines))
    return lines


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
