"""Checks for the training code: no augmentation at evaluation, no leakage into the
training subset, the freezing scheme, batch mixing, metrics and corruptions.

    python -I -m pytest tests/test_pipeline.py -q
"""
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import metrics as M  # noqa: E402
import models  # noqa: E402
import train  # noqa: E402
from data.pipelines import batch_mixer, eval_transform, train_transform  # noqa: E402


def img(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8, generator=g)


def test_eval_transform_is_deterministic():
    x = img()
    a, b = eval_transform()(x), eval_transform()(x)
    assert a.shape == (3, 224, 224) and torch.equal(a, b)


def test_none_arm_equals_eval_transform():
    x = img(1)
    torch.manual_seed(0)
    assert torch.equal(train_transform("none")(x), eval_transform()(x))


@pytest.mark.parametrize("arm", ["basic", "policy", "mixed"])
def test_augmenting_arms_are_random_and_sized(arm):
    x = img(2)
    torch.manual_seed(0)
    a = train_transform(arm)(x)
    b = train_transform(arm)(x)
    assert a.shape == (3, 224, 224) and not torch.equal(a, b)


def test_mixer_gives_soft_labels():
    torch.manual_seed(0)
    mix = batch_mixer("mixed", 6)
    x, y = torch.rand(8, 3, 224, 224), torch.arange(8) % 6
    xm, ym = mix(x, y)
    assert ym.shape == (8, 6) and torch.allclose(ym.sum(1), torch.ones(8))
    assert batch_mixer("basic", 6) is None


@pytest.mark.parametrize("seed", [42, 2026])
@pytest.mark.parametrize("fraction", [0.10, 1.00])
def test_training_subset_has_no_val_or_test_images(seed, fraction):
    a = Namespace(dataset="kaggle", pilot=False, seed=seed, fraction=fraction)
    _, classes, part, _, _ = train.load_split(a)
    tr = {r["sha256"] for r in part["train"]}
    held = {r["sha256"] for r in part["val"] + part["test"]}
    assert tr and not tr & held
    groups = {r["group_t4"] for r in part["train"]}
    assert not groups & {r["group_t4"] for r in part["val"] + part["test"]}
    assert {r["cls"] for r in part["train"]} == set(classes)


def test_pilot_split_is_separate_from_seed_runs():
    a = Namespace(dataset="kaggle", pilot=True, seed=7, fraction=1.0)
    path, *_ = train.load_split(a)
    assert "pilot" in path.as_posix()


@pytest.mark.parametrize("name", ["mnv3", "effb0"])
def test_freezing_scheme(name):
    m = models.build(name, 6, pretrained=False)
    models.set_stage(m, 1)
    assert not any(p.requires_grad for p in m.features.parameters())
    assert all(p.requires_grad for p in m.classifier.parameters())
    models.set_stage(m, 2)
    for i, block in enumerate(m.features):
        for mod in block.modules():
            is_bn = isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)
            for p in mod.parameters(recurse=False):
                assert p.requires_grad == (i >= m.unfreeze_from and not is_bn)
    models.train_mode(m)
    for mod in m.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            assert not mod.training
    assert m.features[m.unfreeze_from].training and not m.features[0].training
    assert m.classifier[-1].out_features == 6


def test_calibration_metrics():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    assert M.ece(perfect, y) == 0 and M.brier(perfect, y) == 0
    rng = np.random.default_rng(0)
    yy = rng.integers(0, 3, 2000)
    logits = rng.normal(size=(2000, 3))
    logits[np.arange(2000), yy] += 1.0
    over = logits * 5  # overconfident
    T = M.fit_temperature(over, yy)
    assert 3 < T < 7
    assert M.nll(M.softmax(over, T), yy) < M.nll(M.softmax(over), yy)


def test_classification_metrics_basic():
    logits = np.eye(3)[[0, 1, 2, 0]] * 5
    out = M.classification_metrics(logits, np.array([0, 1, 2, 0]), 3)
    assert out["accuracy"] == 1 and out["macro_f1"] == 1 and out["roc_auc"] == 1


@pytest.mark.parametrize("kind", list(M.CORRUPTIONS))
def test_corruption_severity_increases(kind):
    g = torch.Generator().manual_seed(0)
    x = torch.stack([eval_transform().transforms[0](img(3))])
    clean = x.float() / 255
    d = [float((M.corrupt(x, kind, lv, g) - clean).abs().mean()) for lv in M.CORRUPTIONS[kind]]
    assert d[0] > 0 and d[0] < d[1] < d[2], d
