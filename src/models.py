"""Models and the two-stage freezing scheme (spec v1.0 §6, §7).

Stage 1: whole backbone (`features`) frozen; the classifier trains.
Stage 2: `features[UNFREEZE_FROM:]` and the classifier train.
BatchNorm is frozen in both stages (eval mode, no gradient). Frozen feature
modules are also kept in eval mode, so they behave exactly as pretrained.
"""
from __future__ import annotations

import torch.nn as nn
from torchvision.models import (EfficientNet_B0_Weights, MobileNet_V3_Large_Weights,
                                efficientnet_b0, mobilenet_v3_large)

MODELS = {
    "mnv3": (mobilenet_v3_large, MobileNet_V3_Large_Weights.IMAGENET1K_V2, 11),
    "effb0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1, 6),
}


def build(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    fn, weights, start = MODELS[name]
    m = fn(weights=weights if pretrained else None)
    last = m.classifier[-1]
    m.classifier[-1] = nn.Linear(last.in_features, num_classes)
    m.unfreeze_from = start
    m.weights_name = f"{type(weights).__name__}.{weights.name}"
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            for p in mod.parameters():
                p.requires_grad_(False)
    return m


def _is_bn(mod):
    return isinstance(mod, nn.modules.batchnorm._BatchNorm)


def set_stage(m: nn.Module, stage: int):
    """Set requires_grad for a stage. BatchNorm parameters always stay frozen."""
    n = len(m.features)
    for i, block in enumerate(m.features):
        trainable = stage == 2 and i >= m.unfreeze_from
        for mod in block.modules():
            for p in mod.parameters(recurse=False):
                p.requires_grad_(trainable and not _is_bn(mod))
    for mod in m.classifier.modules():
        for p in mod.parameters(recurse=False):
            p.requires_grad_(True)
    m.stage = stage
    assert 0 <= m.unfreeze_from < n


def train_mode(m: nn.Module):
    """model.train() for the trainable parts only; frozen blocks and all BatchNorm in eval."""
    m.train()
    for i, block in enumerate(m.features):
        if not (m.stage == 2 and i >= m.unfreeze_from):
            block.eval()
    for mod in m.modules():
        if _is_bn(mod):
            mod.eval()


def trainable_params(m: nn.Module):
    return [p for p in m.parameters() if p.requires_grad]
