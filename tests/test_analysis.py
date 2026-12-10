"""The analysis script on synthetic results with a known effect (no real results used).

    python -I -m pytest tests/test_analysis.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analysis import analyze as A  # noqa: E402

ERR = {"none": 0.40, "basic": 0.20, "policy": 0.20, "mixed": 0.25}  # error rate by arm (all fractions)


def fake_results(root: Path, n=120, k=6):
    rng = np.random.default_rng(1)
    for s in A.SEEDS:
        y = rng.integers(0, k, n)
        for arm in A.ARMS:
            for f in A.FRACS:
                wrong = rng.random(n) < ERR[arm] * (1.2 - f)  # more data, fewer errors
                pred = np.where(wrong, (y + rng.integers(1, k, n)) % k, y)
                logits = np.eye(k)[pred] * 3.0
                d = root / "main" / f"x_{arm}_{f}_{s}"
                d.mkdir(parents=True)
                np.savez(d / "logits.npz", test_logits=logits, test_y=y, val_logits=logits, val_y=y)
                m = {"config": {"block": "main", "model": "mnv3", "dataset": "kaggle", "arm": arm, "fraction": f, "seed": s,
                                "n_train": 100, "classes": list("ABCDEF")},
                     "training": {"train_seconds": {"none": 50, "basic": 60, "policy": 80, "mixed": 90}[arm] + s % 7,
                                  "energy_wh": {"none": 0.5, "basic": 0.6, "policy": 0.8, "mixed": 0.9}[arm], "epochs": 20, "best_epoch": 10, "stopped": "early_stopping"},
                     "test": {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float((pred == y).mean()),
                              "roc_auc": None, "per_class_f1": [0.0] * k}}
                (d / "metrics.json").write_text(json.dumps(m))


def test_holm_known_values():
    assert np.allclose(A.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_fast_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, (20, 50))
    p = np.where(rng.random((20, 50)) < 0.3, rng.integers(0, 6, (20, 50)), y)
    want = [f1_score(y[i], p[i], labels=range(6), average="macro", zero_division=0) for i in range(20)]
    assert np.allclose(A.macro_f1_batch(p, y, 6), want)


def test_paired_summary():
    r = A.paired_summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert r["mean_diff"] == 3.0 and abs(r["ci_low"] - (3 - 2.776 * np.sqrt(2.5) / np.sqrt(5))) < 1e-3


def test_full_analysis_on_synthetic(tmp_path):
    fake_results(tmp_path / "runs")
    A.main(["--results", str(tmp_path / "runs"), "--out", str(tmp_path / "out"), "--plan", str(tmp_path / "none.csv"), "--boot", "300"])
    import csv
    con = list(csv.DictReader(open(tmp_path / "out" / "contrasts.csv")))
    assert len(con) == 16
    bn = [r for r in con if r["contrast"] == "basic - none"]
    assert all(float(r["mean_diff"]) > 0 for r in bn)                  # built-in effect is found
    assert all(float(r["p_holm"]) >= float(r["p"]) for r in con)
    assert all(float(r["boot_low"]) < float(r["mean_diff"]) < float(r["boot_high"]) for r in con)
    h1 = list(csv.DictReader(open(tmp_path / "out" / "h1.csv")))
    assert len(h1) == 3 and all(r["policy_basic_cheaper"] == "True" for r in h1)
    assert (tmp_path / "out" / "report.md").read_text(encoding="utf-8").startswith("# Analysis report")
