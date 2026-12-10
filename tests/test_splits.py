"""Invariant checks for src/data/splits.py, run on the real audit outputs.

    python -I -m pytest tests/test_splits.py -q   (from the project root)
"""
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))
import splits  # noqa: E402

SEEDS = [42, 123, 456, 789, 2026]
RATIOS = (0.70, 0.15, 0.15)


@pytest.fixture(scope="module")
def kaggle():
    return splits.build("kaggle", True, RATIOS, SEEDS, per_seed=True)


@pytest.fixture(scope="module")
def kaggle_pairs():
    return [p for p in splits._read("near_pairs.csv")
            if p["scope"] == "within" and p["ds_a"] == "kaggle" and p["ds_b"] == "kaggle"]


@pytest.fixture(scope="module")
def external():
    return splits.external_pool()


def test_dedup_counts_match_audit(kaggle):
    rows = kaggle[42]
    assert len(rows) == 1382
    assert Counter(r["cls"] for r in rows) == {"BLB": 182, "BS": 250, "H": 375, "LB": 252, "LS": 148, "NBS": 175}
    assert len({r["sha256"] for r in rows}) == len(rows)
    assert len({r["group_t2"] for r in rows}) == len(rows)


def test_groups_never_straddle_splits(kaggle):
    for s, rows in kaggle.items():
        where = {}
        for r in rows:
            assert where.setdefault(r["group_t4"], r["split"]) == r["split"], (s, r["relpath"])


def test_no_same_class_near_copy_across_splits(kaggle, kaggle_pairs):
    for s, rows in kaggle.items():
        split_of = {r["relpath"]: r["split"] for r in rows}
        bad = [p for p in kaggle_pairs
               if p["cls_a"] == p["cls_b"] and int(p["dist"]) <= 4
               and p["path_a"] in split_of and p["path_b"] in split_of
               and split_of[p["path_a"]] != split_of[p["path_b"]]]
        assert not bad, (s, bad[:3])


def test_split_sizes_close_to_ratios(kaggle):
    largest = Counter(r["group_t4"] for r in kaggle[42]).most_common(1)[0][1]
    for s, rows in kaggle.items():
        for cls, n in Counter(r["cls"] for r in rows).items():
            got = Counter(r["split"] for r in rows if r["cls"] == cls)
            for name, ratio in (("val", RATIOS[1]), ("test", RATIOS[2])):
                assert abs(got[name] - ratio * n) <= largest, (s, cls, name, got)


def test_fractions_are_nested_and_stratified(kaggle):
    for s, rows in kaggle.items():
        train = [r for r in rows if r["split"] == "train"]
        prev = set()
        for f in splits.FRACTIONS:
            cur = {r["relpath"] for r in train if r["frac_min"] <= f}
            assert prev <= cur
            per_cls = Counter(r["cls"] for r in train if r["frac_min"] <= f)
            for cls, n in Counter(r["cls"] for r in train).items():
                import math
                assert per_cls[cls] == max(1, math.ceil(f * n)), (s, f, cls)
            prev = cur
        assert prev == {r["relpath"] for r in train}
        assert all(r["frac_min"] == "" for r in rows if r["split"] != "train")


def test_deterministic_and_seed_dependent():
    a = splits.build("kaggle", True, RATIOS, [42, 123], per_seed=True)
    b = splits.build("kaggle", True, RATIOS, [42, 123], per_seed=True)
    key = lambda rows: sorted((r["relpath"], r["split"], str(r["frac_min"])) for r in rows)
    assert key(a[42]) == key(b[42])
    assert key(a[42]) != key(a[123])


def test_fixed_split_mode_keeps_test_set():
    out = splits.build("kaggle", True, RATIOS, [42, 123], per_seed=False)
    test = lambda rows: {r["relpath"] for r in rows if r["split"] == "test"}
    assert test(out[42]) == test(out[123])


def test_external_matches_d13_and_is_disjoint_from_kaggle(external):
    assert len(external) == 2401
    assert Counter(r["cls"] for r in external) == {"BLB": 75, "BS": 149, "H": 970, "LB": 735, "LS": 74, "NBS": 398}
    kaggle_sha = {r["sha256"] for r in splits._read("manifest.csv") if r["dataset"] == "kaggle"}
    assert not ({r["sha256"] for r in external} & kaggle_sha)
    near = {(p["ds_a"], p["path_a"]) for p in splits._read("near_pairs.csv")
            if p["scope"] == "cross" and int(p["dist"]) <= 6}
    assert not [r for r in external if (r["dataset"], r["relpath"]) in near]
    rimi = [r for r in external if r["dataset"] == "rimi"]
    assert rimi and not [r for r in rimi if splits.FB_NAME.match(r["relpath"].split("/")[-1])]
    assert all(r["folder"].startswith("Field") for r in external if r["dataset"] == "dhan")


def test_cross_class_identical_files_excluded(external, kaggle):
    man = splits._read("manifest.csv")
    classes = {}
    for r in man:
        classes.setdefault(r["sha256"], set()).add(r["cls"])
    for r in external + kaggle[42]:
        assert len(classes[r["sha256"]]) == 1


def test_second_dataset_groups_never_straddle():
    out = splits.build("munna", True, RATIOS, [42, 2026], per_seed=True)
    for s, rows in out.items():
        assert len(rows) == 9161
        where = {}
        for r in rows:
            assert where.setdefault(r["group_t4"], r["split"]) == r["split"], (s, r["relpath"])


def test_leaky_mode_reproduces_random_split():
    rows = splits.build("kaggle", False, (0.8, 0.1, 0.1), [42], per_seed=True, leaky=True)[42]
    assert len(rows) == 2628
    assert Counter(r["split"] for r in rows) == {"train": 2100, "val": 264, "test": 264}
