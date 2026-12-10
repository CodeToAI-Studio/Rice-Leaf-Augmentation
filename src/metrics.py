"""Evaluation metrics, temperature scaling and corruptions (spec v1.0 §10)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms.v2 import functional as TF

# ---------------------------------------------------------------- metrics

def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error, equal-width confidence bins."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def nll(probs, y):
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))))


def brier(probs, y):
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """One temperature minimizing NLL on the given (validation) logits."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def classification_metrics(logits: np.ndarray, y: np.ndarray, num_classes: int, T: float | None = None) -> dict:
    p = softmax(logits)
    pred = p.argmax(1)
    labels = list(range(num_classes))
    out = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "per_class_f1": [float(v) for v in f1_score(y, pred, labels=labels, average=None, zero_division=0)],
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
        "ece": ece(p, y), "nll": nll(p, y), "brier": brier(p, y),
    }
    present = np.unique(y)
    if len(present) == num_classes:
        out["roc_auc"] = float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=labels))
    else:
        out["roc_auc"] = None  # undefined when a class is absent
    if T is not None:
        pt = softmax(logits, T)
        out.update({"temperature": T, "ece_ts": ece(pt, y), "nll_ts": nll(pt, y), "brier_ts": brier(pt, y)})
    return out

# ---------------------------------------------------------------- corruptions

CORRUPTIONS = {
    "blur": (1.0, 2.0, 3.0),          # Gaussian sigma, px at 224
    "noise": (0.04, 0.08, 0.12),      # Gaussian std, pixel scale 0-1
    "jpeg": (50, 25, 10),             # JPEG quality
    "brightness": (1.4, 1.8, 2.2),    # brightness factor
}
UNSEEN = ("blur", "noise", "jpeg")
SEEN = ("brightness",)


def corrupt(batch_u8: torch.Tensor, kind: str, level: float, gen: torch.Generator) -> torch.Tensor:
    """uint8 (B,3,224,224) on CPU -> float in [0,1]. Applied after the eval resize, before normalization."""
    if kind == "jpeg":
        out = torch.stack([decode_jpeg(encode_jpeg(img, quality=int(level))) for img in batch_u8])
        return out.float() / 255
    x = batch_u8.float() / 255
    if kind == "blur":
        k = 2 * math.ceil(3 * level) + 1
        return TF.gaussian_blur(x, kernel_size=[k, k], sigma=[level, level]).clamp(0, 1)
    if kind == "noise":
        return (x + level * torch.randn(x.shape, generator=gen)).clamp(0, 1)
    if kind == "brightness":
        return TF.adjust_brightness(x, level).clamp(0, 1)
    raise ValueError(kind)
