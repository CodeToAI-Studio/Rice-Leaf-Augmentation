# Data augmentation under limited training data

This repository contains the planning, literature review, and implementation notes for a proposed image-classification study. It does not yet contain the rice-leaf dataset, experiment code, trained models, or results. The project asks whether a simple augmentation pipeline can match a more complex one when the available training data are limited.

## Research question

How do no augmentation, a basic image-augmentation pipeline, and two advanced pipelines (policy-based AutoAugment; mixed-sample MixUp/CutMix) affect MobileNetV3-Large performance when 10%, 25%, 50%, or 100% of the training portion of a rice leaf disease dataset is available?

The study will also record training-time resource use. Any claim that one approach is less computationally expensive will be based on measured training time and throughput, not on inference latency alone.

## Planned design

| Factor | Planned levels |
|---|---|
| Augmentation | none; basic; policy (AutoAugment); mixed-sample (MixUp/CutMix) |
| Training data | 10%; 25%; 50%; 100% of the training split |
| Model | ImageNet-pretrained MobileNetV3-Large |
| Repetitions | seeds 42, 123, and 456 |
| Split | one stratified 80/10/10 train/validation/test split |

This yields 48 planned training runs (4 augmentation × 4 fractions × 3 seeds). The advanced arm was split in spec v0.3 so that each advanced family can be tested on its own. Validation and test images will not be augmented. Test data will be held aside until each run has selected its checkpoint using validation loss.

The exact implementation of the basic, policy and mixed-sample pipelines has not yet been locked (proposed defaults are in the spec). The unanswered settings are listed in the research specification and must be decided, documented, and versioned before the first run. No result should be treated as confirmatory unless it follows that locked protocol.

## Current status

Literature notes, a full literature review with a top-5 reading list (`references/literature_review_top5.md`, 2026-12-08), the top-5 PDFs (`top5_papers_lit_review/`, all 5) and a preliminary related-work draft are available. The protocol is at spec v0.3 (four augmentation conditions, 48 runs). The roadmap was rewritten on 2026-12-08 (v5) for a **university submission on Thu 2026-12-31** and a **peer-reviewed journal/conference submission around Fri 2027-01-08**. It has full scope plus rigour and publication additions, and human and technical tasks are split. Protocol lock and venue choice Dec 10, runs on the local RTX 3050 by Dec 14, full draft in the venue template Dec 20, supervisor Dec 21; the authoritative tracker is [ROADMAP.md](ROADMAP.md). The original September plan is archived in `logs/archive/`. There are no completed study runs.

## Repository map

```text
research-project/
|- configs/       study specification and decision log
|- data/          raw and processed data (not committed)
|- experiments/   per-run logs and configuration snapshots
|- figures/       generated figures
|- logs/          dated working notes and source audits
|- models/        checkpoints (not committed)
|- notebooks/     learning exercises, separate from the study pipeline
|- paper/         manuscript drafts
|- references/    PDFs, source notes, and BibTeX
|- results/       run-level and aggregate results
`- src/           experiment implementation
```

## Dataset

The proposed primary dataset is the six-class Rice Leaf Disease dataset hosted on Kaggle (approximately 2,628 images according to the project brief). Before use, record the dataset URL, version or download date, licence, class counts, image-integrity checks, and any exclusion decisions in the experiment log. Store it under `data/raw/rice_leaf_disease/`.

## Reading the project

Start with [configs/research_spec.md](configs/research_spec.md), then read the literature review in [references/literature_review_top5.md](references/literature_review_top5.md). The older [references/literature_summary.md](references/literature_summary.md) predates the v0.3 split of the advanced arm. The related-work draft is provisional and should be revised against the verified bibliography before submission.

## Research integrity

- Do not change a locked condition after inspecting test results.
- Keep split indices, configuration files, seed-level metrics, and failed-run records.
- Report all planned seeds and any deviations from the protocol.
- Treat the literature gap as a scoped statement about the reviewed corpus, not as a claim of absolute novelty.