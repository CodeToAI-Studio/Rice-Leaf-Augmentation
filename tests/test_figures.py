"""Figures 1-7 render from synthetic results and are labelled as synthetic."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "figures"))
from analysis import synthetic  # noqa: E402
import results_figures as RF  # noqa: E402


def test_all_figures_render(tmp_path):
    res = synthetic.make(tmp_path / "syn", n_test=60, n_ext=80)
    RF.main(["--results", str(res), "--out", str(tmp_path / "fig")])
    made = sorted(p.name for p in (tmp_path / "fig").glob("*.png"))
    assert made == ["fig1_macro_f1_vs_fraction.png", "fig2_per_class_f1_change.png", "fig3_cost.png", "fig4_confusion.png",
                    "fig5_reliability.png", "fig6_corruption.png", "fig7_external.png"]
    assert len(list((tmp_path / "fig").glob("*.svg"))) == 7
    assert "SYNTHETIC DATA" in (tmp_path / "fig" / "fig1_macro_f1_vs_fraction.svg").read_text(encoding="utf-8")
