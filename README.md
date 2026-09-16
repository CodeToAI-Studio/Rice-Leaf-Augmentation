# Evaluating Data Augmentation Strategies for Image Classification Under Limited Training Data: A Controlled Study of Basic vs. Advanced Augmentation

Systematic 3×4 factorial study of **none / basic / advanced** augmentation under **10% / 25% / 50% / 100%** training data on the Rice Leaf Disease dataset with MobileNetV3-Large.

---

## Research Title

**Evaluating Data Augmentation Strategies for Image Classification Under Limited Training Data: A Controlled Study of Basic vs. Advanced Augmentation**

## Research Question

How does data augmentation strategy (none, basic, advanced) affect image classification accuracy under limited training data (10%, 25%, 50%, 100%), and does basic augmentation achieve comparable or better performance than advanced augmentation with lower computational cost?

---

## Research Summary (5 sentences)

Small labeled datasets are common in agriculture, and recent surveys show augmentation can improve small-dataset performance by roughly 15–43%, but the optimal strategy remains dataset-dependent. This study asks how none, basic, and advanced augmentation affect MobileNetV3-Large accuracy when only 10–100% of the Rice Leaf Disease training split is used (2,628 images, 6 balanced classes). We run a controlled 3×4 factorial experiment with three seeds, an 80/10/10 stratified split, and fixed training rules. Performance is measured by test accuracy, macro F1, ROC-AUC, and inference time, with no test-set augmentation and no post-hoc design changes. The expected contribution is empirical guidelines for choosing basic vs. advanced augmentation under limited labeling budgets on an agricultural dataset.

---

## Project Structure

```text
research-project/
├── data/
├── notebooks/
├── src/
├── configs/
│   └── research_spec.md   ← READ THIS BEFORE ANY EXPERIMENT
├── experiments/
├── results/
├── figures/
├── models/
├── paper/
├── references/
├── logs/
├── day1_research_understanding.md
└── README.md
```

---

## Dataset

**Rice Leaf Disease** (Kaggle, ~2,628 images, 6 classes, balanced)  
- Classes: Bacterial Leaf Blight, Brown Spot, Healthy, Leaf Blast, Leaf Scald, Narrow Brown Spot  
- Place raw files in: `data/raw/rice_leaf_disease/`  
- Backup: Plant Insect (BAU-Insectv2)

---

## Experimental Design (frozen)

See [`configs/research_spec.md`](configs/research_spec.md).

| Factor | Levels |
|--------|--------|
| Augmentation | none, basic (flip/crop/rotation/color), advanced (MixUp, CutMix, AutoAugment) |
| Training data | 10%, 25%, 50%, 100% of train split |
| Model | MobileNetV3-Large (ImageNet pretrained) |
| Split | 80% / 10% / 10% stratified |
| Seeds | 42, 123, 456 |
| Epochs | 20 max, early stopping patience 5 |
| Optimizer | Adam, lr = 0.001 |

**Total runs:** 36 (3 × 4 × 3)

**Hypothesis:** Basic augmentation achieves comparable or better accuracy than advanced under limited data (10–50%), with lower computational cost.

---

## Metrics

- Accuracy  
- Macro F1  
- ROC-AUC (one-vs-rest macro)  
- Inference time (ms/image)  
- Statistical tests: paired t-test (p < 0.05), Cohen's d

---

## Research Journal

[`logs/research_journal.md`](logs/research_journal.md)

---

## Integrity

Do **not** modify `configs/research_spec.md` to improve numbers after seeing results. Report what the spec produces.
