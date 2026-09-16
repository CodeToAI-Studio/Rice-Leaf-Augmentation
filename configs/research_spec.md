# Research Specification (Frozen)

**Status:** LOCKED — do not modify to chase better numbers  
**Last updated:** 2026-09-16  
**Study:** Augmentation × training-data fraction for rice leaf disease classification

> This document is the contract for all experiments and for any AI agent working on this project.  
> If a proposed change is not listed here, it is **out of scope** until the researcher explicitly revises this file.

---

## 1. Research objective

Measure how **none**, **basic**, and **advanced** data augmentation affect MobileNetV3-Large performance on RiceLeafDiseaseBD when training uses **10%, 25%, 50%, or 100%** of the training split.

---

## 2. Dataset

| Item | Specification |
|------|---------------|
| Dataset | **RiceLeafDiseaseBD** (Mendeley Data, DOI: [10.17632/86s4jzj2m4](https://doi.org/10.17632/86s4jzj2m4)) |
| Task | Multi-class **classification** (image-level labels from class folders) |
| Classes | 6: Healthy, Blast, Brown Spot, Leaf Smut, Rice Tungro, Sheath Blight |
| Input size | 224 × 224 pixels |
| Normalization | ImageNet mean/std |

---

## 3. Data split (fixed)

| Split | Fraction | Notes |
|-------|----------|-------|
| Train | 80% | Subset for 10/25/50/100% conditions drawn from here |
| Validation | 10% | Fixed across all runs; used for early stopping |
| Test | 10% | Fixed across all runs; **touched once** for final evaluation |

- Split method: **stratified** by class label  
- Random seeds for split: derived from run seed (see §8)  
- **No test-set augmentation** — ever  
- **No data leakage**: test images never appear in train/val; augmentation never applied to val/test

---

## 4. Training-data fraction conditions

After the 80/10/10 split, sample from the **training split only**:

| Condition | Fraction of training split used |
|-----------|--------------------------------|
| Small | 10% |
| Medium-low | 25% |
| Medium-high | 50% |
| Full | 100% |

- Subsampling: **stratified** by class  
- Validation and test sets are **never** subsampled  
- Same base split indices saved to disk for reproducibility

**Total experimental cells:** 3 augmentation × 4 data fractions × 3 seeds = **36 training runs**

---

## 5. Augmentation conditions (training only)

### 5.1 None

- Resize to 224 × 224  
- ImageNet normalization  
- **No** random geometric or color transforms

### 5.2 Basic

All of **none**, plus (applied randomly during training):

- Horizontal flip (p = 0.5)  
- Random rotation ±15°  
- Random brightness/contrast adjustment ±10%

### 5.3 Advanced

All of **basic**, plus:

- Random affine translation ±5%  
- Random scale 0.9–1.1  
- Color jitter (hue ±0.05, saturation ±0.2)  
- Gaussian blur (p = 0.1, kernel 3)  
- Random erasing (p = 0.1, area 2–10%)

**Prohibited:** MixUp, CutMix, test-time augmentation, or any augmentation on val/test.

---

## 6. Model

| Item | Specification |
|------|---------------|
| Architecture | **MobileNetV3-Large** |
| Weights | ImageNet pretrained |
| Head | Replace classifier for 6 output classes |
| Framework | PyTorch (torchvision) unless otherwise noted in `src/` |

Do **not** swap architectures (e.g., EfficientNet, ResNet) without revising this document.

---

## 7. Training hyperparameters (fixed)

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Max epochs | 20 |
| Early stopping | Monitor validation loss; **patience = 5** |
| Batch size | 32 (if GPU memory fails, log OOM and stop — do not change batch size silently) |

---

## 8. Reproducibility

| Run seeds | 42, 123, 456 |
|-----------|--------------|
| Requirement | Set Python, NumPy, and PyTorch seeds at start of each run |
| Logging | Record seed, git hash, and this spec version in every experiment log |

Report metrics as **mean ± std** across the three seeds for each (augmentation, data-fraction) pair.

---

## 9. Evaluation metrics (test set)

| Metric | Definition |
|--------|------------|
| **Accuracy** | Correct predictions / total test samples |
| **Macro F1** | Unweighted mean of per-class F1 scores |
| **ROC-AUC** | One-vs-rest macro average |
| **Inference time** | Mean milliseconds per image (batch size 1, same device class across runs) |

- Evaluate the **best validation-checkpoint** model on the test set  
- Test set is evaluated **once per run** after training completes

---

## 10. Integrity rules (non-negotiable)

1. **No test-set augmentation**  
2. **No data leakage** between train, validation, and test  
3. **No changing experimental conditions** to obtain better results (architecture, splits, augmentation definitions, hyperparameters, metrics)  
4. **No tuning on the test set** — hyperparameter decisions use validation only  
5. **No excluding hard classes or outliers** post hoc  
6. **No reporting only the best seed** — report all three  
7. If a run fails, **re-run with the same seed**; do not substitute a luckier seed

---

## 11. AI agent instructions

When implementing or running experiments:

1. Read this file before writing any training code.  
2. If results are poor, **do not** propose changing the spec — report results as-is.  
3. Log every run to `experiments/` and `logs/`.  
4. Save checkpoints to `models/` with naming: `{aug}_{fraction}pct_seed{seed}/`.  
5. Save figures to `figures/` and numeric results to `results/`.  
6. Flag any ambiguity to the researcher rather than guessing.

---

## 12. Hypothesis (for interpretation only — not a tunable parameter)

Data augmentation improves performance most when training data is scarce (10–25%). Advanced augmentation outperforms basic and none at low data fractions; gaps shrink at 50% and 100%.

Contradicting evidence: no difference across augmentation levels at 10%/25%, or advanced augmentation consistently underperforming basic/none.
