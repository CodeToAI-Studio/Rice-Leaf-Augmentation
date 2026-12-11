"""The manuscript filler: exact values, typography, strictness, and the synthetic guard."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fill_results", ROOT / "tools" / "fill_results.py")
fr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fr)


def analysis(tmp, synthetic=False):
    ana = tmp / "analysis"
    ana.mkdir()
    (ana / "contrasts.csv").write_text(
        "block,fraction,contrast,n_seeds,mean_diff,sd,ci_low,ci_high,d_z,p,boot_low,boot_high,seed_diffs,p_holm\n"
        "main,0.1,basic - none,5,-1.25,1,-3.5,1.04,-0.5,0.0004,-3.0,0.9,x,0.02\n", encoding="utf-8")
    (ana / "all_runs.csv").write_text("block\nmain\nmain\n", encoding="utf-8")
    name = "MANIFEST_SYNTHETIC_CODE_TEST.md" if synthetic else "MANIFEST_REAL_RESULTS.md"
    (ana / name).write_text("# Manifest\nResults: x" + (" (SYNTHETIC)" if synthetic else "") + "\n", encoding="utf-8")
    return ana


def test_fill_values_and_strictness(tmp_path):
    ana = analysis(tmp_path)
    V, T = fr.load(ana)
    text = ("A {{contrast.main.basic-none.f010.mean_diff|.1f}} B {{ci:contrast.main.basic-none.f010}} "
            "C {{contrast.main.basic-none.f010.p|p}} D {{runs.n|.0f}} E {{...}} in prose stays.\n{{table:contrasts:main}}")
    out, missing = fr.fill(text, V, T)
    assert not missing
    assert "A −1.2 B −1.2 points (95% CI −3.5 to 1.0)" in out
    assert "C < 0.001 D 2 E {{...}} in prose stays." in out
    assert "| 10% | basic − none | −1.2 |" in out and "| 0.020 |" in out

    _, missing = fr.fill("{{contrast.main.policy-basic.f010.mean_diff}} {{table:h1:main}}", V, T)
    assert len(missing) == 2  # an unknown key and an empty table both fail


def test_main_guards(tmp_path):
    ms = tmp_path / "paper" / "m.md"
    ms.parent.mkdir()
    ms.write_text("x {{runs.n|.0f}}", encoding="utf-8")
    ana = analysis(tmp_path, synthetic=True)
    assert fr.main(["--analysis", str(ana), "--manuscript", str(ms)]) == 0
    filled = (ana.parent / "manuscript_filled.md").read_text(encoding="utf-8")
    assert filled.startswith("> **SYNTHETIC DATA") and filled.endswith("x 2")
    assert ms.read_text(encoding="utf-8") == "x {{runs.n|.0f}}"  # source untouched
    with pytest.raises(SystemExit):  # synthetic numbers never go into paper/
        fr.main(["--analysis", str(ana), "--manuscript", str(ms), "--out", str(ROOT / "paper" / "x.md")])
    (ana / "MANIFEST_SYNTHETIC_CODE_TEST.md").unlink()
    with pytest.raises(SystemExit):  # no manifest = preflight never passed
        fr.main(["--analysis", str(ana), "--manuscript", str(ms)])


def test_exploratory_tokens_only_skipped_in_code_test(tmp_path):
    ana = analysis(tmp_path)
    V, T = fr.load(ana)
    text = "{{x10.h1.main.f010.mixed_basic_minus_adv_ci_low|.1f}} {{ci:x10.h2.main.f010}} {{table:summary:main:x10}} {{sens.main.basic-none.f010.mdd5}}"
    _, missing = fr.fill(text, V, T)
    assert len(missing) == 4  # real results: a missing exploratory number is an error
    out, missing = fr.fill(text, V, T, skip_exploratory=True)
    assert not missing and out.count("[exploratory: not in the code test]") == 4
    _, missing = fr.fill("{{contrast.main.policy-basic.f010.mean_diff}}", V, T, skip_exploratory=True)
    assert len(missing) == 1  # registered numbers are never skipped
