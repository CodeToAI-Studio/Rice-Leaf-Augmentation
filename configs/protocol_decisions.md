# Protocol decision sheet (for spec v1.0)

**Prepared:** 2026-12-08 by Claude. **You decide:** Thu Dec 10 (~1 hour). Then Claude writes spec v1.0 (LOCKED) from your choices.
**Status: DECIDED 2026-12-10 by the author.** Every item accepted as recommended (multiple-choice session). Venue deferred: to be chosen with the supervisor after all experiments are done.
**How to use:** for each item, tick the recommendation or write your own choice in the last line. Anything left blank defaults to the recommendation. Nothing here has been run yet; these are decisions made **before** any data are seen, which is what makes them valid.

Sources: `configs/research_spec.md` v0.3 §13; ROADMAP additions 1–4 and 11–12; `references/literature_review_top5.md`; `references/dataset_candidates.md`.

---

## Part 1: Spec §13 items

### D1. Dataset, licence and exclusions (§13.1)

| | |
|---|---|
| Facts | Kaggle Rice Leaf Disease (Saputra): 6 classes, ~2,628 images, licence **Unknown**, images "collected via the internet and independently". |
| Recommendation | Use it as the primary dataset (it is the dataset of the closest prior work, Abiyyu & Rahardi 2026, so results are directly comparable). **Do not redistribute the images**: publish only file names, SHA-256 hashes and split indices, and state the licence status in the paper. Record the Kaggle URL, version number and download date. |
| Exclusions | Exclude only unreadable or corrupt files. Do not remove images for looking "bad"; that would be a hidden choice. |
| Duplicates | **Superseded by the audit, see D10.** (The original plan was: keep near-duplicates at pHash ≤ 6 but force each group into one split. The audit found 47% copies in Kaggle, and that the ≤ 6 threshold is too loose for these images.) |
| Your choice | [x] as recommended (decided 2026-12-10) |

### D2. Framework and environment (§13.2)

| | |
|---|---|
| Options | (a) TensorFlow/Keras (spec v0.3 "primary"); (b) PyTorch |
| Recommendation | **(b) PyTorch 2.14 + torchvision 0.29**, already installed with CUDA on your RTX 3050. torchvision provides MobileNetV3-Large and EfficientNet-B0 ImageNet weights, AutoAugment (ImageNet policy) and MixUp/CutMix in one library, so all four arms share one code path. TensorFlow is not installed. |
| Determinism | Seed Python, NumPy and torch; seeded DataLoader workers; `cudnn.benchmark = False`; `torch.use_deterministic_algorithms(True, warn_only=True)`; `CUBLAS_WORKSPACE_CONFIG=:4096:8`. GPU training is still not bit-exact; we test and report how much a rerun varies (Dec 11 smoke test). |
| Precision | Mixed precision (fp16 autocast) for every run: roughly 1.5–2× faster on this GPU, applied identically to all arms, so the comparison stays fair. |
| Your choice | [x] as recommended (PyTorch, fp16 autocast) (decided 2026-12-10) |

### D3. Basic pipeline values (§13.3)

Recommended (in order): rotation ±20° → RandomResizedCrop(224, scale 0.70–1.00, ratio 3/4–4/3) → horizontal flip p = 0.5 → **vertical flip p = 0.5** → ColorJitter(brightness 0.2, contrast 0.2, saturation 0.2, **hue 0.02**) → normalize.

| Choice | Why |
|---|---|
| Crop scale ≥ 0.70 (torchvision default is 0.08) | Small lesions (brown spot, blast) must stay in the crop. The default could crop to 8% of the image and remove the lesion, changing the label in effect |
| Vertical flip included | Leaves are photographed in any orientation and lesions have no up/down direction. **You confirm this in the Dec 11 biology check** |
| Hue only ±0.02 | Colour is diagnostic (brown vs yellow vs green). Large hue shifts could make a diseased leaf look healthy |
| Rotation before crop | The crop trims most of the black corners rotation creates |
| Your choice | [x] as recommended (vertical flip included) (decided 2026-12-10) |

### D4. Advanced arms, and the H1 margin (§13.4)

| Item | Recommendation |
|---|---|
| Policy arm | Same geometric base as basic (crop + horizontal **and vertical** flip), then **AutoAugment ImageNet policy**, then normalize. *Change from v0.3, which had horizontal flip only:* matching the basic arm's geometry means "policy vs basic" isolates AutoAugment replacing rotation + colour jitter, with nothing else different |
| Mixed-sample arm | Unchanged from v0.3: full basic pipeline, then per batch MixUp (α = 0.2) or CutMix (α = 1.0), 50/50; soft-label cross-entropy. Applied on the GPU batch |
| H1 "comparable" margin | **Non-inferiority margin δ = 2 macro-F1 points.** Basic counts as "comparable or better" than an advanced arm at a fraction if the lower bound of the 95% CI of (basic − advanced), paired by seed, is above −2 points. 2 points is about the resolution of a 264-image test set, so a smaller margin could not be measured |
| H1 "lower cost" | Median training wall-clock time and energy per run lower for basic, reported as a ratio with its range across seeds |
| Your choice | [x] as recommended (margin δ = 2 macro-F1 points) (decided 2026-12-10) |

### D5. Transfer-learning schedule (§13.5, replaces §8)

| | |
|---|---|
| Problem | Spec §8 says Adam at lr 1e-3 for the whole network. On this exact dataset and model, Abiyyu & Rahardi used 1e-4 then 1e-5 with partial unfreezing. Full fine-tuning at 1e-3 risks wrecking the pretrained features, and an unfair or broken baseline would undermine every comparison |
| Recommendation | **Two stages, identical for every arm and fraction.** Stage 1: backbone frozen, train the new head, Adam lr 1e-3, 5 epochs (fixed). Stage 2: unfreeze the last ~30% of backbone blocks, BatchNorm layers kept frozen, Adam lr 1e-4 with cosine decay, up to **60 epochs**, early stopping on validation loss with **patience 10**, minimum 10 epochs. Batch size 32. No weight decay or label smoothing (both are regularizers that would interact with augmentation) |
| Why more epochs than v0.3 (20, patience 5) | Augmented arms, MixUp in particular, converge more slowly; a short budget favours "none" and would bias the result. Early stopping still ends easy runs early |
| Your choice | [x] as recommended (two stages, up to 60 epochs, patience 10) (decided 2026-12-10) |

### D6. Checkpoints, failures and timing (§13.6)

| Item | Recommendation |
|---|---|
| Checkpoint | Lowest validation loss (validation images are never augmented, labels are hard for every arm) |
| Failure | Crash, NaN or out-of-memory: rerun with the **same seed and config**, log the failure. Never replace a seed |
| Timing unit | Wall-clock time from first training batch to end of training (both stages), plus per-epoch time and images/second. Images are pre-decoded once into a shared RAM cache at 256 × 256, so every arm pays the same loading cost and the timing measures augmentation and training |
| Energy | GPU power sampled once a second (NVML via `nvidia-ml-py`, or `nvidia-smi`), integrated to Wh per run |
| Run order | Randomized across conditions (fixed shuffle seed, pre-registered), so laptop warm-up or background load can't line up with one condition |
| Config snapshot | A JSON with every setting, library versions, git commit and GPU name, saved with each run |
| Your choice | [x] as recommended (decided 2026-12-10) |

### D7. Analysis plan (§13.7)

| Item | Recommendation |
|---|---|
| Primary metric | **Test macro-F1** (the classes are balanced, but macro-F1 does not hide a failing class). Accuracy, ROC-AUC and per-class F1 are secondary |
| Unit of analysis | The seed. Comparisons are **paired**: a given seed uses the same training subset for all four arms (see D8) |
| Primary contrasts | 4 per fraction (basic−none, policy−basic, mixed−basic, policy−mixed) × 4 fractions = 16 on macro-F1. Report the paired mean difference, 95% CI (t with 4 df), Cohen's d_z, paired t-test p, Holm-adjusted across the 16 |
| Robustness of CIs | Also a two-level bootstrap (resample seeds, then test images) |
| H2 | Policy−mixed difference at 10% vs at 100%: report both with CIs, and the fraction at which the sign changes, if any |
| Secondary analyses | Exchange rate (fraction needed by "none" to match each arm, by interpolation), cost (time and Wh vs macro-F1), calibration, corruption, external test, second dataset, second architecture: all **descriptive**, no extra significance tests beyond those listed |
| Your choice | [x] as recommended (decided 2026-12-10) |

### D8. Training subsets (nested fractions): new item, missing from v0.3

| | |
|---|---|
| Options | (a) one fixed subset per fraction for all seeds; (b) a **new subset per seed**, nested (10% ⊂ 25% ⊂ 50% ⊂ 100%), and shared by all arms within that seed |
| Recommendation | **(b).** At 10% (~97 photos after deduplication, see D10–D11) which images you happen to get matters a lot. (a) would treat one lucky or unlucky draw as the truth. (b) builds that variation into the seed-to-seed spread, and nesting means "more data" really is "the same data plus more" |
| Your choice | [x] (b) new nested subset per seed (decided 2026-12-10) |

### D9. Evaluation preprocessing: new item

| | |
|---|---|
| Recommendation | Validation, test and external images: **resize the whole image to 224 × 224, no centre crop.** A 2026 maize benchmark (Villamar-Barros et al., *AgriEngineering*) found that centre-crop vs resize changed external recall by up to 0.54. Resizing keeps lesions near the leaf edges |
| Your choice | [x] as recommended (resize whole image, no centre crop) (decided 2026-12-10) |

---

## Part 2: Roadmap additions

### A1. Seeds

| | |
|---|---|
| Recommendation | **5 seeds: 42, 123, 456, 789, 2026.** Seed 7 is kept for the pilot only and never reported |
| Why | With 3 seeds a paired CI uses a t-value of 4.30; with 5 it is 2.78, so the intervals are about a third narrower |
| Your choice | [x] 5 seeds (decided 2026-12-10) |

### A2. External test set

| | |
|---|---|
| Recommendation | **Revised after the audit, see D13.** (Originally: field images from RiceLeafBD + RiceLeafDisease-BD5 + Dhan-Shomadhan field subset, covering all 6 classes.) |
| Your choice | [x] replaced by D13 (b) (decided 2026-12-10) |

### A3. Corruption robustness

| | |
|---|---|
| Recommendation | On the clean test images: Gaussian blur, Gaussian noise, JPEG compression (no arm trains on these), plus brightness change (basic and policy arms do train on it) [correction 2026-12-10: the AutoAugment ImageNet policy has no brightness operation; basic and mixed-sample train on it, policy does not. Spec v1.0 §10 states this], at 3 severities each. Report the "seen" and "unseen" groups separately, since a robustness gain on a corruption an arm trained on is expected and less interesting |
| Your choice | [x] as recommended (decided 2026-12-10) |

### A4. Calibration

| | |
|---|---|
| Recommendation | ECE (15 equal-width bins), negative log-likelihood and Brier score, before and after temperature scaling (temperature fitted on validation only); reliability diagrams at 10% and 100%. MixUp is known to change confidence, so this is where the mixed-sample arm may differ even when accuracy doesn't |
| Your choice | [x] as recommended (with temperature scaling) (decided 2026-12-10) |

### A11. Second dataset

| | |
|---|---|
| Recommendation | **RiceLeafDiseaseBD** (Munna et al., Mendeley 10.17632/86s4jzj2m4, CC BY 4.0, 9,769 field images, 6 classes, collected 2025) with the full 4 arms × 4 fractions × 5 seeds design (80 runs). Fallback: Sethy et al. 2020 (5,932 images, 4 classes), if the first fails the single-label check |
| Your choice | [x] as recommended (RiceLeafDiseaseBD) (decided 2026-12-10) |

### A12. Second architecture

| | |
|---|---|
| Recommendation | **EfficientNet-B0** (torchvision ImageNet weights) on the main dataset only, same 4 × 4 × 5 design (80 runs), same two-stage schedule with the last ~30% of blocks unfrozen. Abiyyu & Rahardi compared the same two models on this data, so there is a published reference point |
| Your choice | [x] as recommended (EfficientNet-B0) (decided 2026-12-10) |

---

## Part 3: Decisions raised by the data audit (2026-12-09)

Full findings: `logs/data_audit_2026-12-09.md`. Summary: 47% of the Kaggle files are flipped or rotated copies (about 1,382 distinct photos out of 2,628); a random 80/10/10 split puts a copy of about 65% of test images into training; no overlap with any Mendeley dataset.

### D10. Deduplicate the Kaggle dataset

| | |
|---|---|
| Options | (a) keep all 2,628 files and split by duplicate group; (b) **keep one file per duplicate group (≈1,382 photos)** and split by group |
| Recommendation | **(b).** The copies are flips and rotations, so keeping them gives the "none" arm built-in augmentation and makes the comparison meaningless. It would also make each training fraction look bigger than it is. The representative is chosen by a fixed rule (first file name in sorted order). Within-class groups at pHash ≤ 2 define the copies; groups at ≤ 4 are kept in one split |
| Cost | Classes become unbalanced (Leaf scald 148 to Healthy 375). Macro-F1 is already the primary metric, so this is handled; the split stays stratified |
| Your choice | [x] (b) one file per duplicate group (decided 2026-12-10) |

### D11. Split design for a smaller dataset

| | |
|---|---|
| Problem | After deduplication a 10% test set has only ~138 images: one image is worth 0.7 points of accuracy, and one fixed split could be lucky or unlucky |
| Options | (a) one fixed 80/10/10 group split (spec v0.3); (b) one fixed 70/15/15 split; (c) **a new group-stratified 70/15/15 split for each seed**, shared by all four arms within that seed |
| Recommendation | **(c).** Five different test sets (~1,035 test predictions in total) give a much more reliable estimate and include split-to-split variation in the error bars. Comparisons stay paired, because all arms use the same split within a seed. The H1 margin (2 macro-F1 points) applies to the mean paired difference across seeds |
| Your choice | [x] (c) new group-stratified 70/15/15 split per seed (decided 2026-12-10) |

### D12. Image orientation

| | |
|---|---|
| Recommendation | Apply the EXIF orientation tag when loading (`ImageOps.exif_transpose`). It matters for RiceLeafBD (287 tagged) and Dhan-Shomadhan (386 tagged); the Kaggle images have no tags |
| Your choice | [x] yes (decided 2026-12-10) |

### D13. External test set (replaces A2)

| | |
|---|---|
| Problem | RiceLeafBD's Bacterial leaf blight and Brown spot images appear to be downloaded from Facebook (Facebook-style file names, no camera metadata), while its Healthy images are camera photos. Source and class are confounded, and 22 identical files sit in two class folders |
| Options | (a) use it as planned and describe the problem; (b) **use RiceLeafBD for Healthy only**, and get Bacterial leaf blight and Brown spot from **Sethy et al. 2020** (Mendeley, CC BY 4.0, 5,932 field images: BLB, Blast, Brown spot, Tungro) after the same overlap check |
| Recommendation | **(b).** Needs one more download (Sethy) and the same audit. Coverage then: BLB (Sethy), BS (Sethy, Dhan-Shomadhan field), H (RiceLeafBD camera files, BD5), LB (BD5, Dhan-Shomadhan field, Sethy), LS (Dhan-Shomadhan field), NBS (BD5) |
| Checked (Dec 9) | Sethy downloaded and audited: usable, but only ~366 distinct photos (the rest are augmented copies), and one of its photos is also in Kaggle (that group is excluded). Option (b) gives **2,401 distinct photos covering all 6 classes** from 4 sources (corrected 2026-12-10; earlier text said 5): BLB 75, BS 149, H 970, LB 735, LS 74, NBS 398 (table in `logs/data_audit_2026-12-09.md`) |
| Rules in all options | Drop classes we don't model; drop byte-identical files found in two class folders; keep one copy per duplicate group; drop any image with a Kaggle match at pHash ≤ 6 (92 BD5 images; all inspected matches were false, so this is precaution only) |
| Your choice | [x] (b) RiceLeafBD Healthy only + Sethy + BD5 + Dhan-Shomadhan field (decided 2026-12-10) |

### D14. Optional: measure the leak in the prior protocol

| | |
|---|---|
| Recommendation | Add **10 runs**: none and basic arms at 100%, 5 seeds, on the original 2,628 files with a random 80/10/10 split (the Abiyyu & Rahardi protocol), alongside our deduplicated protocol. This shows directly how much the leak inflates accuracy. It's cheap, and it gives readers an explanation for why our numbers are lower than 95.8% |
| Your choice | [x] add the 10 runs (decided 2026-12-10) |

### Second dataset (A11) after the audit

RiceLeafDiseaseBD passes: single-label, no Kaggle overlap, 6% copies. The same rules apply: keep one copy per group, exclude the 8 cross-class identical pairs, group-aware per-seed splits.

## Run budget if everything is accepted

| Block | Runs |
|---|---:|
| Main: MobileNetV3-Large × Kaggle, 4 arms × 4 fractions × 5 seeds | 80 |
| A12: EfficientNet-B0 × Kaggle | 80 |
| A11: MobileNetV3-Large × RiceLeafDiseaseBD | 80 |
| D14 (optional): leaky-protocol replication, none + basic at 100% | 10 |
| **Total** | **240 (250 with D14)** |

Estimate: 10–16 GPU hours on the RTX 3050, the second dataset taking the largest share. The Dec 11 pilot measures the real time per run; if the total would not fit by Mon Dec 14, the cut order is fixed now: (1) EfficientNet-B0 drops to 3 seeds, (2) the second dataset drops to 3 seeds. The main block is never cut.

## Also yours to decide (not protocol, but before writing)

- **Venue.** Deferred (2026-12-10): the author and supervisor will choose it when writing, based on the results. Shortlist in `paper/venue_shortlist.md`. Until then the draft is written venue-neutral.

- **Title.** The spec still says "Basic vs. Advanced Augmentation". **Preferred candidate (author liked it, 2026-12-10):** *"How Much Does Data Augmentation Help with Limited Data? A Controlled Comparison of Basic, Policy-Based and Mixed-Sample Augmentation for Rice Leaf Disease Classification"*. Not adopted yet: check with the supervisor and against the final results. Decide by Sat Dec 19.
