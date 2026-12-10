"""The results pipeline's preflight catches missing, broken and out-of-plan runs."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analysis.synthetic import make  # noqa: E402

spec = importlib.util.spec_from_file_location("make_results", ROOT / "tools" / "make_results.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def test_preflight(tmp_path):
    res = make(tmp_path / "runs", n_test=12, n_ext=16)
    plan = mr.plan_from_results(res)
    assert mr.preflight(res, plan, synthetic=True, accept_cut=False)[0] == []

    # a missing run fails, unless it is a pre-registered cuttable run and the cut is accepted
    gone = plan[0]
    shutil.rmtree(res / gone["block"] / gone["run_id"])
    assert any("missing" in e for e in mr.preflight(res, plan, True, False)[0])
    assert any("not cuttable" in e for e in mr.preflight(res, plan, True, True)[0])
    plan[0] = gone | {"cuttable": "1"}
    assert mr.preflight(res, plan, True, True)[0] == []
    assert mr.preflight(res, plan, True, False)[0] != []

    # non-finite logits and a config that disagrees with the plan are caught
    r1 = res / plan[1]["block"] / plan[1]["run_id"]
    z = dict(np.load(r1 / "logits.npz")); z["test_logits"][0, 0] = np.nan
    np.savez_compressed(r1 / "logits.npz", **z)
    r2 = res / plan[2]["block"] / plan[2]["run_id"]
    m = json.loads((r2 / "metrics.json").read_text()); m["config"]["arm"] = "other"
    (r2 / "metrics.json").write_text(json.dumps(m))
    errors, text = mr.preflight(res, plan, True, True)
    assert any("2 runs incomplete" in e for e in errors)
    assert "non-finite" in text and "config arm" in text

    # a result folder that is not in the plan is caught
    shutil.copytree(res / plan[3]["block"] / plan[3]["run_id"], res / "main" / "unplanned_run")
    assert any("not in the plan" in e for e in mr.preflight(res, plan, True, True)[0])
