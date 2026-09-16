# Research Specification (Frozen)

**Status:** LOCKED — do not modify to chase better numbers  
**Last updated:** 2026-09-16  
**Title:** Evaluating Data Augmentation Strategies for Image Classification Under Limited Training Data: A Controlled Study of Basic vs. Advanced Augmentation

> This document is the contract for all experiments and for any AI agent working on this project.  
> If a proposed change is not listed here, it is **out of scope** until the researcher explicitly revises this file.

---

## 1. Research question

How does data augmentation strategy (none, basic, advanced) affect image classification accuracy under limited training data (10%, 25%, 50%, 100%), and does basic augmentation achieve comparable or better performance than advanced augmentation with lower computational cost?

---

## 2. Research objective

Systematically evaluate how **none**, **basic**, and **advanced** data augmentation affect MobileNetV3-Large performance on the Rice Leaf Disease dataset when training uses **10%, 25%, 50%, or 100%** of the training split.

---

## 3. Dataset

| Item | Specification |
|------|---------------|
| Dataset | **Rice Leaf Disease** (Kaggle; ~2,628 images, 6 classes, balanced) |
| Task | Multi-class **classification** |
| Classes | Bacterial Leaf Blight, Brown Spot, Healthy, Leaf Blast, Leaf Scald, Narrow Brown Spot |
| Input size | 224 × 224 pixels |
| Normalization | ImageNet mean/std |

Place raw files in: `data/raw/rice_leaf_disease/`

**Backup dataset (only if primary is unusable):** Plant Insect (BAU-Insectv2, ~5k images, 10 classes).

---

## 4. Data split (fixed)

| Split | Fraction | Notes |
|-------|----------|-------|
| Train | 80% | Subset for 10/25/50/100% conditions drawn from here |
| Validation | 10% | Fixed across all runs; used for early stopping / tuning |
| Test | 10% | Fixed across all runs; **touched once** for final evaluation |

- Split method: **stratified** by class label  
- **No test-set augmentation** — ever  
- **No data leakage**: test images never appear in train/val; augmentation never applied to val/test

---

## 5. Training-data fraction conditions

After the 80/10/10 split, sample from the **training split only**:

| Condition | Fraction of training split used |
|-----------|--------------------------------|
| Small | 10% |
| Medium-low | 25% |
| Medium-high | 50% |
| Full | 100% |

- Subsampling: **stratified** by class  
- Validation and test sets are **never** subsampled  

**Total experimental cells:** 3 augmentation × 4 data fractions × 3 seeds = **36 training runs**

---

## 6. Augmentation conditions (training only)

### 6.1 None

- Resize to 224 × 224  
- ImageNet normalization  
- **No** random geometric or color transforms

### 6.2 Basic

All of **none**, plus (applied randomly during training):

- Horizontal / vertical flip  
- Random crop (with resize back to 224 × 224)  
- Random rotation ±20°  
- Random brightness / contrast  
- Color jitter

### 6.3 Advanced

- **MixUp**  
- **CutMix**  
- **AutoAugment**

**Prohibited:** test-time augmentation; any augmentation on val/test.

---

## 7. Model

| Item | Specification |
|------|---------------|
| Architecture | **MobileNetV3-Large** |
| Weights | ImageNet pretrained |
| Head | Replace classifier for 6 output classes |
| Framework | TensorFlow / Keras (primary); PyTorch acceptable if documented |

Do **not** swap architectures without revising this document.  
**Backup models (out of scope unless primary fails):** EfficientNet-B0, ResNet18.

---

## 8. Training hyperparameters (fixed)

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Max epochs | 20 |
| Early stopping | Monitor validation loss; **patience = 5** |
| Batch size | 32 |
| Hardware target | Colab Free GPU (Tesla T4 class) |

---

## 9. Reproducibility

| Run seeds | 42, 123, 456 |
|-----------|--------------|
| Requirement | Set Python, NumPy, and framework seeds at start of each run |
| Reporting | mean ± std (and 95% CI where reported) across three seeds |

---

## 10. Evaluation metrics (test set)

| Metric | Definition |
|--------|------------|
| **Accuracy** | Correct predictions / total test samples |
| **Macro F1** | Unweighted mean of per-class F1 scores |
| **ROC-AUC** | One-vs-rest macro average |
| **Inference time** | Mean milliseconds per image (batch size 1, same device class across runs) |

Secondary (optional tables): precision, recall, confusion matrix, model size (MB).

Statistical tests: paired t-test (p < 0.05) between augmentation strategies; Cohen's d effect size.

---

## 11. Hypotheses

**H0:** No significant difference in accuracy between none / basic / advanced across data fractions.

**H1:** Basic augmentation achieves **comparable or better** accuracy than advanced augmentation under limited training data (10%, 25%, 50%), with **lower computational cost**.

---

## 12. Integrity rules (non-negotiable)

1. **No test-set augmentation**  
2. **No data leakage** between train, validation, and test  
3. **No changing experimental conditions** to obtain better results  
4. **No tuning on the test set**  
5. **No reporting only the best seed** — report all three  
6. If a run fails, **re-run with the same seed**; do not substitute a luckier seed  

---

## 13. AI agent instructions

1. Read this file before writing any training code.  
2. If results are poor, **do not** propose changing the spec — report results as-is.  
3. Log every run to `experiments/` and `logs/`.  
4. Save checkpoints to `models/` with naming: `{aug}_{fraction}pct_seed{seed}/`.  
5. Save figures to `figures/` and numeric results to `results/`.  
6. Flag any ambiguity to the researcher rather than guessing.
