# Rice Leaf Disease Classification — Research Project

Systematic study of **data augmentation** vs. **training-data scarcity** for mobile-ready rice disease classification on the RiceLeafDiseaseBD dataset.

---

## Research Summary (5 sentences)

Rice farmers in Bangladesh need early, accurate disease detection from smartphone photos, but collecting large labeled datasets in the field is expensive and slow. This study asks whether data augmentation can compensate when only 10–100% of the available training data is labeled, using MobileNetV3-Large on the RiceLeafDiseaseBD dataset (6 classes, ~9,769 field images). We run a controlled 3×4 factorial experiment: three augmentation levels (none, basic, advanced) crossed with four training-data fractions (10%, 25%, 50%, 100%), with an 80/10/10 stratified split and three random seeds. Performance is measured by test-set accuracy, macro F1, ROC-AUC, and inference time — with no test-set augmentation and no changes to the experimental design after results are seen. The expected contribution is practical guidance on which augmentation strategy to use under real-world labeling constraints, supporting deployable disease-detection tools for resource-limited agricultural settings.

---

## Project Structure

```text
research-project/
├── data/              # Raw and processed dataset (not committed — see .gitignore)
├── notebooks/         # Exploratory analysis and visualization
├── src/               # Training, evaluation, and utility code
├── configs/           # Frozen experiment specifications
│   └── research_spec.md   ← READ THIS BEFORE ANY EXPERIMENT
├── experiments/       # Per-run configs, logs, and checkpoints metadata
├── results/           # Aggregated metrics (CSV/JSON)
├── figures/           # Plots for paper and reports
├── models/            # Saved model weights
├── paper/             # Manuscript drafts
├── references/        # Bibliography files and paper PDFs
├── logs/              # Research journal and session notes
├── day1_research_understanding.md
└── README.md
```

---

## Dataset

**RiceLeafDiseaseBD** — field-captured smartphone images from Gazipur, Bangladesh  
- **Classes:** Healthy, Blast, Brown Spot, Leaf Smut, Rice Tungro, Sheath Blight  
- **Source:** [Mendeley Data](https://data.mendeley.com/datasets/86s4jzj2m4/3)  
- **Place raw files in:** `data/raw/RiceLeafDiseaseBD/`

---

## Experimental Design (frozen)

See [`configs/research_spec.md`](configs/research_spec.md) for the full, locked specification.

| Factor | Levels |
|--------|--------|
| Augmentation | none, basic, advanced |
| Training data | 10%, 25%, 50%, 100% of train split |
| Model | MobileNetV3-Large (ImageNet pretrained) |
| Split | 80% train / 10% val / 10% test (stratified) |
| Seeds | 42, 123, 456 |
| Epochs | 20 max, early stopping patience 5 |
| Optimizer | Adam, lr = 0.001 |

**Total runs:** 36 (3 × 4 × 3)

---

## Metrics

- Accuracy  
- Macro F1  
- ROC-AUC (one-vs-rest macro)  
- Inference time (ms/image, batch size 1)

---

## Quick Start (future)

```bash
# 1. Download RiceLeafDiseaseBD into data/raw/
# 2. Install dependencies (requirements.txt — to be added on Day 3+)
# 3. Read configs/research_spec.md
# 4. Run experiments via src/ scripts (to be implemented)
```

---

## Research Journal

Progress notes: [`logs/research_journal.md`](logs/research_journal.md)

---

## Integrity

This project follows pre-registered experimental rules. **Do not modify** `configs/research_spec.md` to improve numbers after seeing results. Report what the spec produces.

---

## License

Research use. Cite RiceLeafDiseaseBD dataset authors when publishing.
