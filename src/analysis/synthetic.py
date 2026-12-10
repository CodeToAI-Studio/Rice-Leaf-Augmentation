"""Synthetic results with the same files and fields as real runs, for testing the
analysis and figure code before any real result is read. Never mixed with real
results: the output folder gets a SYNTHETIC marker file, and figures made from it
are labelled "SYNTHETIC DATA" in the title.

  python -I src/analysis/synthetic.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("none", "basic", "policy", "mixed")
FRACS = (0.10, 0.25, 0.50, 1.00)
SEEDS = (42, 123, 456, 789, 2026)
BLOCKS = {"main": ("mnv3", "kaggle", ["BLB", "BS", "H", "LB", "LS", "NBS"]),
          "a12": ("effb0", "kaggle", ["BLB", "BS", "H", "LB", "LS", "NBS"]),
          "a11": ("mnv3", "munna", ["BS", "H", "LB", "x_leaf_smut", "x_sheath_blight", "x_tungro"])}
ERR = {"none": 0.30, "basic": 0.18, "policy": 0.17, "mixed": 0.20}
COST = {"none": 40, "basic": 55, "policy": 70, "mixed": 85}
EXT_SOURCES = ("bd5", "dhan", "rimi", "sethy")


def _logits(y, err, k, rng, conf=3.0):
    wrong = rng.random(len(y)) < err
    pred = np.where(wrong, (y + rng.integers(1, k, len(y))) % k, y)
    z = rng.normal(0, 0.6, (len(y), k))
    z[np.arange(len(y)), pred] += conf
    return z, pred


def _metrics(z, y, k):
    from sklearn.metrics import confusion_matrix, f1_score
    pred = z.argmax(1)
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, labels=range(k), average="macro", zero_division=0)),
            "per_class_f1": [float(v) for v in f1_score(y, pred, labels=range(k), average=None, zero_division=0)],
            "confusion": confusion_matrix(y, pred, labels=range(k)).tolist(),
            "ece": 0.05, "ece_ts": 0.03, "nll": 0.5, "nll_ts": 0.45, "brier": 0.2, "brier_ts": 0.18,
            "temperature": 1.3, "roc_auc": None}


def make(out: Path, n_test=200, n_ext=300, k=6):
    rng = np.random.default_rng(7)
    out.mkdir(parents=True, exist_ok=True)
    (out / "SYNTHETIC").write_text("synthetic results; not real experiments\n")
    for block, (model, ds, classes) in BLOCKS.items():
        for s in SEEDS:
            y = rng.integers(0, k, n_test)
            ye = rng.integers(0, k, n_ext)
            src = np.array(EXT_SOURCES)[rng.integers(0, len(EXT_SOURCES), n_ext)]
            for arm in ARMS:
                for f in FRACS:
                    err = ERR[arm] * (1.25 - f) + rng.normal(0, 0.01)
                    z, _ = _logits(y, max(err, 0.01), k, rng)
                    ze, _ = _logits(ye, min(err + 0.25, 0.9), k, rng)
                    m = {"config": {"run_id": f"{model}_{ds}_{arm}_f{round(f * 100):03d}_s{s}", "block": block, "model": model,
                                    "dataset": ds, "arm": arm, "fraction": f, "seed": s, "n_train": int(965 * f), "classes": classes},
                         "training": {"train_seconds": COST[arm] * (0.3 + f) + rng.normal(0, 2), "energy_wh": COST[arm] * (0.3 + f) / 100,
                                      "epochs": 25, "best_epoch": 15, "stopped": "early_stopping"},
                         "test": _metrics(z, y, k), "inference_ms_bs1_fp32": 7.0}
                    m["corruption"] = {}
                    for kind in ("blur", "noise", "jpeg", "brightness"):
                        for sev in (1, 2, 3):
                            zc, _ = _logits(y, min(err + 0.07 * sev * (0.5 if arm != "none" else 1), 0.9), k, rng)
                            mc = _metrics(zc, y, k)
                            m["corruption"][f"{kind}_{sev}"] = {kk: mc[kk] for kk in ("accuracy", "macro_f1", "ece", "ece_ts", "nll")}
                    arrays = {"test_logits": z, "test_y": y, "val_logits": z, "val_y": y}
                    if ds == "kaggle":
                        m["external"] = _metrics(ze, ye, k)
                        m["external_by_source"] = {s_: _metrics(ze[src == s_], ye[src == s_], k) for s_ in EXT_SOURCES}
                        arrays |= {"external_logits": ze, "external_y": ye}
                    d = out / block / m["config"]["run_id"]
                    d.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(d / "logits.npz", **arrays)
                    (d / "metrics.json").write_text(json.dumps(m))
    return out


if __name__ == "__main__":
    print(make(Path(sys.argv[1])))
