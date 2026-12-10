# Literature search log

**Purpose:** document the searches behind the novelty statement, so they can be reported (e.g. in Methods or a supplement) and repeated before submission.
**Searcher:** Claude (AI assistant), for the project author. **Dates:** 2026-12-08.

## Sources

| Source | Status |
|---|---|
| Google Scholar | **Not usable**: automated access blocked ("unusual traffic", HTTP 429). Repeat the key queries manually in a browser before submission |
| OpenAlex API (api.openalex.org) | Used: keyword search, abstracts, forward citations |
| Semantic Scholar API | Used: abstracts for 6 records |
| Exa web search | Used: Haikal 2024 abstract (Universitas Brawijaya repository page) |
| Local corpus | 12 PDFs in `references/pdfs/`, 7 extra extracts, ~30 Zotero records |

## Queries (OpenAlex unless noted; filter: published 2019 or later, or 2022 or later where marked)

| # | Query | Notable results |
|---|---|---|
| 1 | rice leaf disease data augmentation MixUp CutMix | Haikal 2024 (Crop Prot.); Li & Tanone 2023 (corn); EdgeCutMix 2024 |
| 2 | rice leaf disease MobileNetV3 augmentation | Abiyyu & Rahardi 2026 (JAIC); several architecture-only rice papers |
| 3 | data augmentation limited training data plant disease classification comparison | GAN-based plant augmentation papers (LeafGAN, DCGAN tomato) |
| 4 | data augmentation training set size small dataset pretrained network benchmark | Brigato et al. 2022 (IEEE Access); Brigato & Mougiakakou 2023 |
| 5 | AutoAugment RandAugment TrivialAugment plant disease | No plant study comparing policy methods |
| 6 | rice disease classification cross-dataset generalization | Paul 2026 (preprint, Zenodo); federated rice 2023 |
| 7 | mixup cutmix plant leaf disease | Enhanced-RICAP 2025; apple MixUp/CutMix 2025 |
| 8 | augmentation fine-tuning pretrained CNN small data transfer learning effect | General; none on plants with a data-fraction axis |
| 9 | rice leaf disease augmentation comparison transfer learning | Talati 2023; transfer-learning rice papers |
| 10 | plant disease recognition field conditions domain shift data review | Xu 2023 (Front. Plant Sci.); lab-to-field adaptation papers |
| 11 | effect of training dataset size plant disease deep learning | Barbedo 2018 (dataset size and variety) |
| 12 (≥2022) | data augmentation training set size plant disease classification controlled comparison | No controlled data-fraction study |
| 13 (≥2022) | augmentation label budget fraction of training data crop disease transfer learning | None relevant |
| 14 (≥2022) | rice leaf disease augmentation limited data subsets 10% 25% 50% | **Ramadan et al. 2024** (IEEE Access, wheat); **rice EfficientNetV2B3 2025** (INTECHBIZ) |
| 15 (≥2022) | how much training data plant disease classification augmentation learning curve | None relevant |

## Forward-citation check (OpenAlex `cites:` filter)

| Seed paper | Citing works | Any controlled augmentation × training-data-amount study? |
|---|---:|---|
| Haikal et al. 2024, Crop Protection (10.1016/j.cropro.2024.106816) | 26 | **No.** Mostly new architectures, GAN augmentation and reviews. Possibly useful: a 2025 review of rice datasets (Smart Agric. Tech., 10.1016/j.atech.2025.100976) for second-dataset candidates; a 2026 ViT study on multi-region, multi-session field rice images (AGRETA, 10.1109/agreta71515.2026.11792393) |
| Abiyyu & Rahardi 2026, JAIC (10.30871/jaic.v10i1.12033) | 6 | **No.** Other crops and architecture comparisons |

## New closest papers (abstracts read)

| Paper | What it does | How this study differs |
|---|---|---|
| Ramadan et al. 2024, *IEEE Access*, 10.1109/ACCESS.2024.3397570 | Wheat; compares augmentation techniques (CycleGAN, ADASYN and others) across 6 CNNs on a limited dataset; reports up to 100% accuracy | Full dataset only; no training-data-amount axis; single runs; synthetic data rather than policy/mixed-sample methods. A 100% score invites leakage questions, which this study's leakage tests address |
| Villamar-Barros et al. 2026, *AgriEngineering* 8(12), 515, 10.3390/agriengineering8120515 (data: Zenodo 10.5281/zenodo.24064538). Found while checking venues | Maize disease/pest benchmark, 13,413 images, six architectures, **five seeds**, internal test plus three external cohorts. Finds strong class–source confounding, internal rankings that don't transfer externally, and transformed duplicate images across partitions | Compares architectures, not augmentation; no data-fraction axis. **Methodologically very close to our design**: cite it to support the external test, multi-seed and duplicate audit, and as evidence that internal test accuracy can mislead. Read before writing the Methods |
| *Evaluation of Data Augmentation Techniques for Rice Leaf Disease and Pest Classification Using EfficientNetV2B3*, INTECHBIZ 2025 | Rice; none vs traditional vs StyleGAN2-ADA; validation accuracy 78.8% → 88.8% → 97.6% | Full dataset; single runs; no MixUp/CutMix/AutoAugment; no data-fraction axis; reports validation accuracy for part of the comparison |

## Conclusion for the novelty statement

Across these searches and both forward-citation sets, no study was found that compares no / basic / policy-based / mixed-sample augmentation across **controlled fractions of the training data**, on rice (or any crop), with repeated seeds and measured training cost. The scoped claim in `literature_review_top5.md` §4 holds.

**Before submission:** repeat queries 1, 2, 12 and 14 manually in Google Scholar and Scopus or Web of Science (if your university has access), and rerun the forward-citation check, since new papers appear every month.
