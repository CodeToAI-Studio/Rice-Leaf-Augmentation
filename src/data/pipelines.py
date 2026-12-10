"""The four augmentation arms and the evaluation transform (spec v1.0 §4.4, §5).

Inputs are uint8 CHW tensors from the 256x256 cache. Every pipeline ends with
float conversion and ImageNet normalization. Interpolation is bilinear; rotation
corners are filled with 0.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, v2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ARMS = ("none", "basic", "policy", "mixed")
BIL = InterpolationMode.BILINEAR
CROP = dict(size=224, scale=(0.70, 1.00), ratio=(3 / 4, 4 / 3), interpolation=BIL, antialias=True)


def _finish():
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]


def resize224():
    return v2.Resize((224, 224), interpolation=BIL, antialias=True)


def eval_transform():
    """Validation, test, external: whole-image resize to 224, no crop (D9)."""
    return v2.Compose([resize224(), *_finish()])


def basic_ops():
    return [
        v2.RandomRotation(degrees=20, interpolation=BIL, fill=0),
        v2.RandomResizedCrop(**CROP),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    ]


def train_transform(arm: str):
    if arm == "none":
        ops = [resize224()]
    elif arm in ("basic", "mixed"):  # mixed = basic per image + batch mixing (batch_mixer)
        ops = basic_ops()
    elif arm == "policy":
        ops = [v2.RandomResizedCrop(**CROP), v2.RandomHorizontalFlip(p=0.5), v2.RandomVerticalFlip(p=0.5),
               v2.AutoAugment(v2.AutoAugmentPolicy.IMAGENET, interpolation=BIL)]
    else:
        raise ValueError(arm)
    return v2.Compose([*ops, *_finish()])


def batch_mixer(arm: str, num_classes: int):
    """Mixed-sample arm: per batch, MixUp(alpha 0.2) or CutMix(alpha 1.0), 50/50.
    Returns None for the other arms. Output labels are soft (rows sum to 1)."""
    if arm != "mixed":
        return None
    return v2.RandomChoice([v2.MixUp(alpha=0.2, num_classes=num_classes),
                            v2.CutMix(alpha=1.0, num_classes=num_classes)], p=[0.5, 0.5])


class CachedImages(Dataset):
    """Images from a shared uint8 array (N, 256, 256, 3) selected by index."""

    def __init__(self, images: torch.Tensor, indices: np.ndarray, labels: np.ndarray, transform):
        self.images = images          # torch uint8, shared memory
        self.indices = torch.as_tensor(indices)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img = self.images[self.indices[i]].permute(2, 0, 1)  # HWC -> CHW
        return self.transform(img), self.labels[i]
