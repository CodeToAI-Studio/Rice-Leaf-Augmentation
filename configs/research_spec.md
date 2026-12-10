# Research Specification (LOCKED)

**Status:** LOCKED. Protocol v1.0, 2026-12-10. No experiment has been run and no validation or test result exists.
**Version:** 1.0. Built from the author's decisions in `configs/protocol_decisions.md` (all items decided 2026-12-10). Previous version: `configs/archive/research_spec_v0.3.md`.
**Title (working):** Evaluating Data Augmentation Strategies for Image Classification Under Limited Training Data: A Controlled Study of Basic vs. Advanced Augmentation
**Candidate title (preferred, not yet adopted):** How Much Does Data Augmentation Help with Limited Data? A Controlled Comparison of Basic, Policy-Based and Mixed-Sample Augmentation for Rice Leaf Disease Classification. Decide by Sat Dec 19 with the supervisor.
**Venue:** deferred. The author and supervisor choose it after all experiments (`paper/venue_shortlist.md`). It does not affect the protocol.

> This version is frozen. Do not change any setting after any validation or test metric exists. A change is allowed only to fix a bug that makes a run not do what this document says; log it as a deviation (§16) and rerun every affected run.

---

## 1. Research question

How does augmentation strategy (none, basic, policy-based, mixed-sample) affect image-classification performance under limited training data (10%, 25%, 50%, 100% of the training split), and how do the strategies differ in measured training cost?

"Advanced augmentation" is studied as two separately tested families, policy-based (AutoAugment) and mixed-sample (MixUp/CutMix), because prior limited-data work reports that they rank differently at small and large sample sizes (Ravindran & Tomasi, 2023).

## 2. Objective

Measure how the four augmentation arms affect MobileNetV3-Large on a deduplicated rice leaf disease dataset at four training fractions, with five seeds, paired comparisons, an external test set from independent sources, and a check of whether the conclusions hold for a second model and a second dataset.

---

## 3. Datasets

### 3.1 Primary dataset

| Item | Specification |
|---|---|
| Source | Rice Leafs Disease Dataset (Saputra), Kaggle `dedeikhsandwisaputra/rice-leafs-disease-dataset`, version 1, downloaded 2026-12-08 with `kagglehub` 1.0.3 |
| Licence | **Unknown** on the Kaggle page. Images are **not redistributed**: the release contains file names, SHA-256 hashes and split files only. The paper states the licence status |
| Files | 2,628 (6 classes × 438), all readable |
| Used | **1,382 distinct photos** after deduplication (§4.1): BLB 182, BS 250, H 375, LB 252, LS 148, NBS 175 |
| Classes (code) | Bacterial leaf blight (BLB), Brown spot (BS), Healthy (H), Leaf blast (LB), Leaf scald (LS), Narrow brown spot (NBS) |
| Exclusions | Only unreadable or corrupt files (none found) and files that are byte-identical across two class folders (none in Kaggle). No image is removed for looking "bad" |
| Audit | `logs/data_audit_2026-12-09.md` |

### 3.2 Second dataset (generalization check)

| Item | Specification |
|---|---|
| Source | RiceLeafDiseaseBD (Munna et al.), Mendeley Data 10.17632/86s4jzj2m4 v3, CC BY 4.0, downloaded 2026-12-08 |
| Classes | Its own 6 classes: Blast, Brown spot, Healthy, Leaf smut, Rice tungro, Sheath blight. Trained and evaluated separately; never merged with the primary dataset |
| Used | 9,161 distinct photos (9,769 files; one per duplicate group; 8 cross-class identical pairs removed) |
| Checks passed | Single-label (no image has boxes of two classes); no overlap with Kaggle |

### 3.3 External test set (primary-dataset models only)

Four independent sources (Sethy et al. 2020, Dhan-Shomadhan, RiceLeafBD, RiceLeafDisease-BD5), evaluation only, never used for training, validation or any choice.

| Class | Sources (distinct photos) | Total |
|---|---|---:|
| BLB | Sethy et al. 2020 (75) | 75 |
| BS | Sethy (100), Dhan-Shomadhan field background (49) | 149 |
| H | RiceLeafBD camera files only (251), RiceLeafDisease-BD5 (719) | 970 |
| LB | BD5 (581), Sethy (80), Dhan-Shomadhan field (74) | 735 |
| LS | Dhan-Shomadhan field (74) | 74 |
| NBS | BD5 (398) | 398 |
| **Total** | | **2,401** |

Rules: drop classes not modelled; drop byte-identical files found in two class folders; keep one copy per duplicate group; drop any group with a Kaggle match at pHash ≤ 6 (104 files, including the one Sethy photo that is also in Kaggle); RiceLeafBD is used for Healthy only, because its BLB and BS images are web downloads (provenance confounded with class). All sources are CC BY 4.0. Provenance: `data/raw/DOWNLOADS.md`.

---

## 4. Data handling and splits

### 4.1 Deduplication

- Near-duplicates: 64-bit pHash under all 8 flips/rotations, distance = minimum Hamming distance. Pairs are linked **only within a class**. Byte-identical files are always linked.
- **Copies** = same-class groups at distance ≤ 2. One file per group is kept: the first relative path in sorted order.
- **Split groups** = same-class groups at distance ≤ 4. A split group is never divided between train, validation and test.

### 4.2 Splits

- **A new group-aware, class-stratified 70/15/15 split for each seed.** Within a seed, all four arms (and both models) use the same split.
- Primary dataset, per seed: about 965 train, 208 validation, 210 test.
- Procedure (`src/data/splits.py`): per class, split groups are shuffled with a generator keyed on (seed, class) and fill test, then validation, to round(ratio × class size) images; the rest is train.
- Split files are fixed now and are the only source of truth: `data/splits/kaggle/seed<S>.csv`, `data/splits/riceleafdiseasebd/seed<S>.csv`, `data/splits/external/external.csv`. Each has a JSON with counts and the SHA-256 of the audit files it was built from.
- Leak checks: `tests/test_splits.py` (11 tests, all pass on 2026-12-10).

### 4.3 Training fractions

- 10%, 25%, 50%, 100% of the training split, **nested** (10% ⊂ 25% ⊂ 50% ⊂ 100%), **class-stratified**, and **redrawn for each seed**. Per class, an image enters at the smallest fraction f with rank < max(1, ceil(f × n_class)), with ranks from a generator keyed on (seed, class). Stored in the `frac_min` column of the split file.
- Primary dataset at 10%: about 99 training images per seed.
- Validation, test and external sets are never subsampled.

### 4.4 Loading

- EXIF orientation is applied on load (`ImageOps.exif_transpose`), then RGB conversion.
- Every image is decoded once and resized as a whole (no crop, aspect not preserved) to **256 × 256** into a shared RAM cache (bilinear, antialias). All arms read from the same cache, so loading cost is identical and timing measures augmentation and training.
- **Evaluation preprocessing** (validation, test, external, corruption): resize the cached image to **224 × 224** (whole image, no centre crop), convert to tensor, ImageNet normalization (mean 0.485, 0.456, 0.406; std 0.229, 0.224, 0.225).

---

## 5. Augmentation arms (training images only)

All arms end with ToTensor and ImageNet normalization. Interpolation is bilinear throughout. Uncovered rotation corners are filled with black (0).

### 5.1 None

Resize 256 → 224 × 224. No random transform.

### 5.2 Basic

In order:
1. `RandomRotation(degrees=20)`
2. `RandomResizedCrop(224, scale=(0.70, 1.00), ratio=(3/4, 4/3))`
3. `RandomHorizontalFlip(p=0.5)`
4. `RandomVerticalFlip(p=0.5)`
5. `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)`

Crop scale ≥ 0.70 keeps small lesions in view; hue is limited to ±0.02 because colour is diagnostic.

### 5.3 Policy (AutoAugment)

1. `RandomResizedCrop(224, scale=(0.70, 1.00), ratio=(3/4, 4/3))`
2. `RandomHorizontalFlip(p=0.5)`
3. `RandomVerticalFlip(p=0.5)`
4. `AutoAugment(AutoAugmentPolicy.IMAGENET)`

The geometry matches the basic arm, so policy − basic measures AutoAugment replacing rotation + colour jitter. No policy search is run. Rotation and colour jitter are not added, because the policy already contains those operations.

### 5.4 Mixed-sample

The full basic pipeline per image, then per batch, on the GPU, **MixUp (α = 0.2) or CutMix (α = 1.0)**, chosen with probability 0.5 each (torchvision `transforms.v2.MixUp` / `CutMix` inside `RandomChoice`). Loss is cross-entropy on the soft labels. Training accuracy is not reported for this arm.

### 5.5 Biology check

Signed off by the author on 2026-12-10: all four arms kept as specified (`logs/biology_check_2026-12-10.md`, figures in `figures/augmentation/`). Known effects, reported in the paper: AutoAugment's ImageNet policy sometimes inverts or solarizes colours; CutMix can cover the lesion.

### 5.6 Prohibited

Test-time augmentation; any augmentation of validation, test, external or corruption images; per-arm tuning of any setting.

---

## 6. Models

| Item | Primary | Second model (A12) |
|---|---|---|
| Architecture | MobileNetV3-Large | EfficientNet-B0 |
| Weights | torchvision `MobileNet_V3_Large_Weights.IMAGENET1K_V2` | torchvision `EfficientNet_B0_Weights.IMAGENET1K_V1` |
| Head | Last `Linear` of `classifier` replaced by a new 6-output `Linear`; the rest of the pretrained classifier (incl. dropout 0.2) kept | Same |
| Unfrozen in stage 2 | `features[11:]` (last 6 of 17 modules = ~30% of blocks; **94% of backbone parameters**, because the late blocks are widest) | `features[6:]` (last 3 of 9 modules; 79% of backbone parameters) |
| Datasets | Primary, second dataset, external test | Primary and external test only |

## 7. Training schedule (identical for every arm, fraction, seed and model)

| Item | Value |
|---|---|
| Stage 1 | Backbone frozen; train the classifier; Adam, lr 1e-3; **5 epochs** (fixed) |
| Stage 2 | Unfreeze the modules in §6; Adam, lr 1e-4, cosine decay to 0 over 60 epochs; **up to 60 epochs**; early stopping on validation loss, **patience 10**, minimum 10 epochs |
| BatchNorm | Frozen in both stages (eval mode, no gradient) |
| Batch size | 32 (training loader shuffled, `drop_last=False`) |
| Regularizers | No weight decay, no label smoothing (both would interact with augmentation). Pretrained dropout kept |
| Precision | fp16 autocast with gradient scaling, every run |
| Checkpoint | Weights at the **lowest validation loss** over both stages. Validation uses hard labels and no augmentation for every arm |
| Data workers | Seeded DataLoader workers, **2** for every run (set by the pilot, `logs/pilot_2026-12-10.md`) |

## 8. Reproducibility and run management

| Item | Specification |
|---|---|
| Seeds | **42, 123, 456, 789, 2026.** Seed 7 is for the pilot only and is never reported |
| Seeding | Python, NumPy and torch seeded per run; seeded worker generators; the seed also selects the split and the training subset |
| Determinism | `cudnn.benchmark = False`; `torch.use_deterministic_algorithms(True, warn_only=True)`; `CUBLAS_WORKSPACE_CONFIG=:4096:8`. GPU runs are not bit-exact; the Dec 11 smoke test measures and reports rerun variation |
| Environment | One machine: RTX 3050 6 GB laptop GPU, Python 3.13.15, PyTorch 2.14.0+cu130, torchvision 0.29.0+cu130 |
| Failures | Crash, NaN or out-of-memory: rerun with the **same seed and config**, log it. A seed is never replaced or dropped |
| Run order | Randomized across all conditions with shuffle seed 20261210, fixed before the first run (`experiments/run_plan.csv`). The 64 runs the cut order could drop (A12 and A11 at seeds 789 and 2026) are shuffled separately and placed last, so a cut never leaves a block with unequal seeds |
| Snapshot per run | JSON with every setting, split file and its hash, library versions, code version, GPU name, start/end time |
| Pilot (Dec 11) | Seed 7, training and validation data only, to check the code and measure time per run. It may change only things this document leaves open (worker count) or fix bugs. Test and external sets are not evaluated in the pilot |

## 9. Run plan (250 runs)

| Block | Design | Runs |
|---|---|---:|
| Main | MobileNetV3-Large × primary, 4 arms × 4 fractions × 5 seeds | 80 |
| A12 | EfficientNet-B0 × primary, same design | 80 |
| A11 | MobileNetV3-Large × RiceLeafDiseaseBD, same design | 80 |
| D14 | Leaky-protocol replication: MobileNetV3-Large, none and basic, 100%, 5 seeds, all 2,628 files, plain stratified random 80/10/10 split (`data/splits/kaggle_leaky_d14/`; 2,100/264/264, as in Abiyyu & Rahardi 2026) | 10 |
| **Total** | | **250** |

If the pilot shows the total will not finish by Mon Dec 14, cut in this fixed order: (1) A12 to 3 seeds (42, 123, 456); (2) A11 to 3 seeds. The main block and D14 are never cut.

---

## 10. Evaluation

Every run is evaluated once, at its checkpoint, on its test set and (primary-dataset models) the external set and corruption set.

| Measure | Definition |
|---|---|
| **Macro-F1 (primary)** | Unweighted mean of per-class F1 on the test set |
| Accuracy | Correct / total |
| ROC-AUC | One-vs-rest, macro average |
| Per-class F1, confusion matrix | Every arm × fraction cell |
| Calibration | ECE (15 equal-width bins), NLL, Brier score, before and after temperature scaling (one temperature per run, fitted on validation NLL only); reliability diagrams at 10% and 100% |
| External test | Macro-F1, accuracy, per-class F1 on the 2,401 images, overall and per source |
| Corruption robustness | Test images after evaluation preprocessing, 3 severities each: Gaussian blur σ = 1, 2, 3 px; Gaussian noise σ = 0.04, 0.08, 0.12 (pixel scale 0–1, fixed noise seed 0); JPEG quality 50, 25, 10; brightness factor 1.4, 1.8, 2.2. **Unseen** group: blur, noise, JPEG (no arm trains on them). **Seen** group: brightness (basic and mixed-sample train on it through colour jitter; the AutoAugment ImageNet policy has no brightness operation, only contrast and colour, so for the policy arm it is near-unseen). Reported separately, per arm |
| Training cost | Wall-clock time from the first training batch to the end of stage 2; epochs completed; per-epoch time; images/second |
| Energy | GPU power from NVML (`nvidia-ml-py`) sampled once a second, integrated to Wh per run |
| Inference time | Batch size 1, GPU, fp32, 50 warm-up then 500 timed images, median ms per image |

## 11. Analysis plan (fixed before any result)

- **Unit:** the seed. All comparisons are **paired by seed** (same split and same training subset for all arms within a seed).
- **Primary contrasts** on test macro-F1, at each fraction: basic − none, policy − basic, mixed − basic, policy − mixed. 4 × 4 = **16 contrasts**. For each: mean paired difference, 95% CI (t, 4 df), Cohen's d_z (mean / SD of the paired differences), paired t-test p; **Holm correction across the 16**; unadjusted p reported alongside.
- **Robustness of CIs:** two-level bootstrap (resample seeds, then test images within seed), 10,000 resamples, percentile intervals.
- **Exchange rate:** for each arm and fraction, the training fraction "none" would need to reach the same mean macro-F1, by linear interpolation in log(fraction); reported as "not reached" outside the 10–100% range.
- **Secondary analyses** (A11, A12, external, corruptions, calibration, cost, D14): descriptive only, with means, seed-level values and CIs. No further significance tests.
- **D14:** difference between the leaky-protocol test accuracy and the deduplicated-protocol test accuracy for none and basic at 100%, with seed-level values.
- All five seeds are reported for every cell. Nothing is excluded after the fact.

## 12. Hypotheses

**H0:** No difference in test macro-F1 between none, basic, policy and mixed-sample at any fraction.

**H1 (non-inferiority, δ = 2 macro-F1 points):** At 10%, 25% and 50%, basic is non-inferior to each advanced arm and costs less. At a fraction, H1 holds if, for **both** policy and mixed-sample, the lower bound of the 95% CI of the mean paired difference (basic − advanced) is above −2 points, **and** basic's median training time and energy per run are lower than that arm's (reported as a ratio with its range across seeds). Judged per fraction and reported for all three.

**H2 (directional, from Ravindran & Tomasi 2023):** policy − mixed is positive at 10%, and smaller (or negative) at 100%. Reported with CIs at both fractions, plus the fraction at which the sign changes, if any. A crossover, or its absence, is reported either way.

## 13. Integrity rules (non-negotiable)

1. No augmentation of validation, test, external or corruption images; no test-time augmentation.
2. No leakage: split files are fixed (§4.2) and groups never cross splits.
3. No change to any condition after any validation or test result exists, except a logged bug fix with reruns.
4. No tuning on the test or external sets.
5. All five seeds reported; never only the best.
6. A failed run is rerun with the same seed.
7. Kaggle images are not redistributed.

## 14. Outputs

| What | Where |
|---|---|
| Split files | `data/splits/` |
| Run snapshots, logs, per-epoch metrics | `experiments/<block>/<model>_<dataset>_<arm>_f<fraction>_s<seed>/` |
| Checkpoints | `models/` (not published) |
| Per-run metrics and predictions | `results/runs/` |
| Analysis tables | `results/analysis/` |
| Figures | `figures/` |
| Deviations | `logs/deviations.md` |

## 15. Decision record

Every setting above comes from `configs/protocol_decisions.md` (D1–D14, A1–A4, A11, A12), decided by the author on 2026-12-10, all as recommended. The data facts come from the audit (`logs/data_audit_2026-12-09.md`).

## 16. Deviations

None yet. Any later deviation goes into `logs/deviations.md` with the date, what changed, why, and which runs were rerun, and is reported in the paper.

## 17. Change log

| Version | Date | Change | Reason |
|---|---|---|---|
| 0.2 | 2026-09-22 | Clarified open protocol decisions | — |
| 0.3 | 2026-12-08 | Split the single advanced arm into a policy arm and a mixed-sample arm; runs 36 → 48; added H2, planned contrasts with Holm correction, required per-class F1/confusion matrices | The bundled arm could not attribute effects (Ravindran & Tomasi 2023). Decided before any download or training |
| **1.0** | **2026-12-10** | **LOCKED.** Framework PyTorch (was TensorFlow); deduplicated primary dataset (1,382 photos); per-seed group-aware 70/15/15 splits (was one 80/10/10); nested per-seed fractions; exact pipelines with vertical flip; policy arm gets the basic geometry; two-stage fine-tuning, up to 60 epochs (was full network at lr 1e-3, 20 epochs); 5 seeds (was 3); evaluation by whole-image resize; external test, corruption and calibration added; second model (EfficientNet-B0) and second dataset (RiceLeafDiseaseBD); leaky-protocol replication (D14); H1 margin δ = 2; runs 48 → 250 | Data audit (47% copies in Kaggle; random splits leak 65% of test images) and the author's decisions of 2026-12-10. Decided before any training |
| 1.0.1 | 2026-12-10 | Run order: cuttable runs placed last (§8). Implementation detail, written before any run | Makes the pre-registered cut order workable |
| 1.0.2 | 2026-12-10 | Erratum: the external test set has 4 sources, not 5 (§3.3 text only; the images, rules and counts are unchanged) | Counting error found while making figure 7 |
