# Research Specification (Frozen)

**Status:** Protocol draft; implementation decisions are required before the first run
**Version:** 0.3, 2026-12-08: advanced arm split into a policy arm and a mixed-sample arm (see §15); no experiment results exist
**Title:** Evaluating Data Augmentation Strategies for Image Classification Under Limited Training Data: A Controlled Study of Basic vs. Advanced Augmentation
**Candidate title (preferred, not yet adopted):** How Much Does Data Augmentation Help with Limited Data? A Controlled Comparison of Basic, Policy-Based and Mixed-Sample Augmentation for Rice Leaf Disease Classification

> Lock the unresolved settings below in a dated version before training. Do not revise that version after examining validation or test results.

---

## 1. Research question

How does augmentation strategy (none, basic, policy-based, mixed-sample) affect image-classification performance under limited training data (10%, 25%, 50%, 100%), and how do the strategies differ in measured training-time cost?

"Advanced augmentation" is studied as two separately tested families, policy-based (AutoAugment) and mixed-sample (MixUp/CutMix), because prior limited-data work reports that they rank differently at small and large sample sizes (Ravindran & Tomasi, 2023).

---

## 2. Research objective

Systematically evaluate how **none**, **basic**, **policy-based**, and **mixed-sample** data augmentation affect MobileNetV3-Large performance on the Rice Leaf Disease dataset when training uses **10%, 25%, 50%, or 100%** of the training split.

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

**Total experimental cells:** 4 augmentation × 4 data fractions × 3 seeds = **48 training runs**

---

## 6. Augmentation conditions (training only)

### 6.1 None

- Resize to 224 × 224  
- ImageNet normalization  
- **No** random geometric or color transforms

### 6.2 Basic (operation families; exact values pending)

All of **none**, plus (applied randomly during training):

- Horizontal / vertical flip  
- Random crop (with resize back to 224 × 224)  
- Random rotation ±20°  
- Random brightness / contrast  
- Color jitter

### 6.3 Policy-based (proposed defaults; confirm when locking)

- Random resized crop (same scale/aspect range as basic) + horizontal flip
- **AutoAugment** with the published **ImageNet policy** (`torchvision.transforms.AutoAugmentPolicy.IMAGENET` or the Keras/KerasCV equivalent)
- Order: crop → flip → AutoAugment → normalize
- No policy search is run on this dataset. The policy is fixed in advance, so the validation set is used only for early stopping and there is no search cost to account for.
- Rotation and colour jitter from the basic arm are **not** added, because the AutoAugment policy already contains rotate, colour, brightness and contrast operations. Stacking both would double-apply them.

### 6.4 Mixed-sample (proposed defaults; confirm when locking)

- The full **basic** pipeline (§6.2) per image, then, at batch level:
- **MixUp** (α = 0.2) or **CutMix** (α = 1.0), one chosen per batch with probability 0.5 each
- Labels become soft targets; use cross-entropy on soft labels
- α values follow the original papers' ImageNet settings (Zhang et al., 2018; Yun et al., 2019)
- Training accuracy is not comparable to the other arms (soft labels); compare on validation/test only

### 6.5 Why the advanced arm is split

The earlier single "advanced" arm (MixUp + CutMix + AutoAugment) could not show which component caused an effect. Policy methods and mixed-sample methods are reported to behave differently at low data. Mixed-sample methods may also cut out or blend away small lesions (brown spot, leaf blast). Testing them separately makes each contrast interpretable. See `references/literature_review_top5.md` §3.2.

Each advanced arm contains basic geometric transforms (crop, horizontal flip), so **basic vs policy** and **basic vs mixed-sample** estimate what the advanced component adds on top of standard practice.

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
| Hardware target | One documented environment for all comparable runs |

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
| **Inference time** | Mean milliseconds per image (batch size 1, same environment across runs) |
| **Training-time cost** | Wall-clock training time, epochs completed, and images/second; measured consistently for every run |

Secondary (optional tables): precision, recall, confusion matrix, model size (MB).

Secondary (required since v0.3): per-class F1 and a confusion matrix for every arm × fraction cell.

Statistical tests: paired t-test (p < 0.05) between augmentation strategies; Cohen's d effect size.

Planned contrasts at each fraction (v0.3): basic vs none; policy vs basic; mixed-sample vs basic; policy vs mixed-sample. That is 4 contrasts × 4 fractions = 16 tests per metric. Apply Holm correction within each metric and report uncorrected p-values alongside. With three seeds and a 264-image test set, treat tests as descriptive and lead with effect sizes, seed-level values and bootstrap CIs over test images.

---

## 11. Hypotheses

**H0:** No significant difference in accuracy between none / basic / policy / mixed-sample across data fractions.

**H1:** Under the final pre-specified pipelines, basic augmentation achieves comparable or better performance than **each** advanced arm (policy, mixed-sample) at 10%, 25%, or 50% of the training split, with lower measured training-time cost.

**H2 (directional, from Ravindran & Tomasi, 2023):** At 10% of the training split the policy arm outperforms the mixed-sample arm, and this gap shrinks or reverses as the fraction rises to 100%. A crossover, or its absence, is reported either way.

"Comparable" for H1 must be given a numeric margin when the protocol is locked (for example, a macro-F1 difference within ±2 points, roughly the test-set resolution), before any results are seen.

---

## 12. Integrity rules (non-negotiable)

1. **No test-set augmentation**  
2. **No data leakage** between train, validation, and test  
3. **No changing experimental conditions** to obtain better results  
4. **No tuning on the test set**  
5. **No reporting only the best seed** — report all three  
6. If a run fails, **re-run with the same seed**; do not substitute a luckier seed  

---

## 13. Protocol decisions to lock before training

1. Confirm the exact dataset source, version, licence, class counts, and exclusion criteria after download.
2. Choose one framework and record its version, the CUDA environment, and deterministic-operation settings.
3. Specify the complete basic pipeline: operation probabilities, crop scale/aspect range, colour-jitter magnitudes, and whether vertical flips are biologically plausible for this dataset.
4. Confirm or revise the proposed policy (§6.3) and mixed-sample (§6.4) defaults: AutoAugment ImageNet policy; MixUp α = 0.2 / CutMix α = 1.0 with per-batch 50/50 switching; transform order. Set the numeric "comparable" margin for H1 (§11).
5. Specify the transfer-learning procedure: trainable layers, initialization, and any learning-rate schedule. Note: Abiyyu & Rahardi (2026), on this same dataset and model, used a frozen head at lr 1e-4, then partial fine-tuning of the last 30% of the backbone at lr 1e-5 (BatchNorm frozen), reaching 95.8% accuracy. Fine-tuning the full backbone at the §8 rate of 1e-3 may damage pretrained features. Either adopt a staged schedule (and revise §8) or justify 1e-3.
6. Define checkpoint selection, run-failure handling, and the unit used to time training. Keep a machine-readable configuration snapshot with every run.
7. Define the analysis plan before results are visible. Three seed-level runs are too few for strong distributional claims, so report effect sizes and uncertainty alongside any p-values.

## 14. Operating rules after the protocol is locked

1. Do not revise a condition to improve a result. Log deviations and rerun the affected condition only under the same configuration.
2. Save split indices, configuration snapshots, run logs, checkpoints, figures, and seed-level metrics in the designated directories.
3. Do not substitute a successful seed for a failed one or omit a failed run from the record.

## 15. Change log

| Version | Date | Change | Reason |
|---|---|---|---|
| 0.2 | 2026-09-22 | Clarified open protocol decisions | — |
| 0.3 | 2026-12-08 | Split the single "advanced" arm (MixUp + CutMix + AutoAugment) into a **policy** arm (AutoAugment, ImageNet policy) and a **mixed-sample** arm (MixUp/CutMix). Runs 36 → 48. Added H2, planned contrasts with Holm correction, required per-class F1/confusion matrices, and a fine-tuning note. | The bundled arm could not attribute effects. Prior work reports that policy and mixed-sample methods rank differently at low vs high data. See `references/literature_review_top5.md`. Decided before any data download or training. |