# Exploratory extension: which of the dataset's own augmentations help?

**Written 2026-12-15, after the pre-registered analysis and the ten-seed extension, and before any run of this extension.** Suggested by the supervisor, Prabigya Acharya, after reviewing the completed experiments, and revised after the supervisor's reply of 2026-12-15 (group similar augmentations to reduce the number of runs; Study D not needed). This file is committed before the first run, so its git timestamp shows the plan came first. **Status: agreed design; not yet run.**

## Why

The primary (Kaggle) dataset contains 1,382 distinct photos and 1,246 copies, most of them flipped or rotated versions of a distinct photo: augmentation that came with the dataset. Earlier work trained on all of it at once. The pre-registered study removed the copies and trained only on the distinct photos. This extension separates the copies by augmentation type and adds each type back gradually, to find out **which augmentations actually help**.

Questions:

1. Does adding each kind of copy back to training help, compared with the distinct photos alone?
2. How does the effect change as more copies of that kind are added?
3. Is any gain from the flip or rotation itself, or just from showing the model more images of the same photos and classes?

## Status in the paper

- **Exploratory.** The pre-registered results and verdicts are final and are reported unchanged. This extension is reported in its own clearly labelled section, whatever it shows.
- No conditions or seeds will be added after seeing the results.

## What the copies are (measured 2026-12-15)

`tools/duplicate_types.py` compared every copy with the distinct photo it was grouped with (the photo kept in the deduplicated dataset), first by perceptual hash under all eight flips and rotations, then pixel by pixel at 128 × 128 after applying the best-matching flip or rotation. Output: `results/exploratory/duplicate_types.csv`, one row per copy with its exact transformation. Pixel and hash agreed on the transformation for 1,245 of 1,246 copies.

| Pixel result | Copies | Share |
|---|---:|---:|
| Exact flip or rotation of the original, saved again | 985 | 79% |
| Byte-identical file | 113 | 9% |
| Different at pixel level (crop, zoom or a very similar shot) | 126 | 10% |
| Small edit (slight crop, blur or recompression) | 17 | 1% |
| Colour or brightness changed | 5 | 0.4% |

The copies are almost all orientation changes. Colour-edited copies are too few to form a group of their own.

### Four groups of similar augmentations

Each copy belongs to exactly one group:

- **G1 Flips:** exact left-right mirror or top-bottom flip of the original.
- **G2 Rotations:** exact 90°, 180° or 270° rotation, with or without a mirror.
- **G3 Same image:** byte-identical, or the same orientation saved again. Not an augmentation: it repeats the photo, so it shows what adding images without any change does.
- **G4 Edited or near-copy:** mean absolute pixel difference ≥ 4 (on 0–255) after the best flip or rotation: crops, zooms, the 5 colour edits and very similar shots.

| Group | BLB | BS | H | LB | LS | NBS | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| G1 Flips | 211 | 69 | 0 | 64 | 165 | 0 | 509 |
| G2 Rotations | 0 | 83 | 0 | 101 | 1 | 199 | 384 |
| G3 Same image | 39 | 21 | 50 | 5 | 64 | 26 | 205 |
| G4 Edited/near-copy | 6 | 15 | 13 | 16 | 60 | 38 | 148 |

BLB bacterial leaf blight, BS brown spot, H healthy, LB leaf blast, LS leaf scald, NBS narrow brown spot.

**The groups are tied to classes** (the dataset's creator padded each class with a different transformation): G2 is 52% narrow brown spot and has no healthy or bacterial leaf blight images; G1 is mostly bacterial leaf blight and leaf scald. Adding a group therefore also changes the class balance. Study B below and the per-class results address this.

### The leakage rule

A copy may be added to training only if **its original photo is in that seed's training set**. A copy of a validation or test photo is never used, because it would let the model see a test image during training. Validation and test sets are unchanged: distinct photos only, exactly as in the registered runs.

Usable copies per seed under this rule (the distinct training set has 960–965 photos):

| Seed | G1 | G2 | G3 | G4 | All |
|---|---:|---:|---:|---:|---:|
| 42 | 357 | 287 | 144 | 71 | 859 |
| 123 | 343 | 272 | 128 | 95 | 838 |
| 456 | 338 | 234 | 140 | 106 | 818 |
| 789 | 357 | 276 | 137 | 122 | 892 |
| 2026 | 362 | 278 | 147 | 114 | 901 |

## Design

Fixed for every run: MobileNetV3-Large, primary dataset, the `none` arm (no on-the-fly augmentation, so the added copies are the only augmentation), the five registered seeds (42, 123, 456, 789, 2026) and their registered splits, 100% of the distinct training photos, and every registered training and evaluation setting (two-stage schedule, early stopping, workers = 2, test, external and corruption evaluation). Only the training set changes, by adding copies.

**Baseline (no new runs):** the registered `none` runs at 100% for the same five seeds. One baseline run (seed 42) is retrained first through the new runner as a check; its test logits must be byte-identical to the registered run, or the extension stops.

### Study A: add each group gradually (85 runs)

Distinct photos plus **25%, 50%, 75% and 100% of the usable copies of one group**, for each of G1 to G4, plus distinct photos plus **all usable copies** of every group. (4 groups × 4 steps + 1) × 5 seeds.

- For each seed and group, the usable copies are put in one fixed random order, drawn within each class of the group so the class mix stays the same at every step. Each step is the first part of that order, so steps are nested (the 50% step contains the 25% step). The random seed of each order is recorded in the split file.
- Because the groups differ in size, results are plotted both against the percentage of the group and against the number of images added. The steps give comparable sizes across groups (for example about 70 images is 25% of G2, 50% of G3 and 75% of G4), so groups can be compared at roughly equal size without extra runs.

### Study B: the flip or rotation itself, or just more images? (10 runs)

For the two real augmentation groups, G1 and G2, at 100%: the same originals and the same number of extra images as Study A, but each extra image is an **exact repeat of the original photo** instead of its flipped or rotated copy. Same classes and counts; only the transformation is missing. Comparing A with B shows whether the flip or rotation itself helps. 2 groups × 5 seeds.

### Totals

| Study | Runs | Estimated time |
|---|---:|---|
| Reproducibility check | 1 | 2 min |
| A: each group gradually, and all copies | 85 | about 3.5 h |
| B: repeats instead of flips or rotations | 10 | about 25 min |
| **Total** | **96** | **about 4 h, one overnight session** |

Estimates are from the registered runs (`none` at 100% trained in 36–45 s; about 2 minutes per run with evaluation) scaled for up to twice as many training images.

## Expectations, stated before any run

These are written down so the results can be compared with them. They are not confirmatory hypotheses.

- **E1.** Adding copies helps the `none` arm by a small amount, no more than on-the-fly basic augmentation did (basic − none was +0.5 points at 100%).
- **E2.** The augmentation groups (G1 Flips, G2 Rotations) help more than the same-image group (G3) at a similar number of added images.
- **E3.** Flipped and rotated copies help more than repeats of the same photos (Study B).
- **E4.** Any effect grows with the amount added and levels off.

## Analysis

- **Measures:** test macro-F1 (primary), external macro-F1, per-class F1, accuracy, training time and energy, number of epochs.
- **Comparisons:** each condition against the baseline (`none` at 100%, same seed), paired by seed: mean difference, 95% t-interval (4 degrees of freedom) and two-level bootstrap interval. Holm correction over the five 100% conditions of Study A (each group in full, and all copies) and separately over the two A − B comparisons. The 25%, 50% and 75% steps are descriptive: curves with seed-to-seed spread.
- **Class effects:** per-class F1 changes are reported for every condition, because the groups are tied to classes.
- **No look** at test, external or corruption results until all runs have finished.

## Cautions for interpretation

- The groups differ in size and in class mix, so a difference between groups may reflect the classes they add rather than the transformation. Study B and the per-class results address this for G1 and G2, but do not remove it completely.
- Adding images changes the number of training steps per epoch and may change when early stopping fires; epochs are reported for every run.
- Five seeds give wide intervals (the registered study found most differences within seed-to-seed variation), so small effects may not be distinguishable from zero.

## Implementation

- `tools/duplicate_types.py`: classifies the copies (already run; output above).
- `tools/run_dup_extension.py` (to be written): writes one split file per condition and seed under `data/splits/kaggle_dup/`, with the added copies as extra training rows; nothing else in the split changes. It runs the unchanged `src/train.py` and moves each finished run to `results/extension_duplicates/`, as `tools/run_extension.py` did for the ten-seed extension.
- The training and evaluation code is not changed. The image cache already contains all 2,628 Kaggle files.
- Run order shuffled with seed 20261215. A failed run is retried with the same seed.

## Decisions

- 2026-12-15, author: keep both ways of adding copies (percentage steps and equal chunks) and all five parts.
- 2026-12-15, supervisor: group similar augmentations to reduce the number of experiments; Study D (copies with the `basic` arm) not needed for now.
- 2026-12-15, resulting design: four groups (flips, rotations, same image, edited); 25% steps, which also give the equal-size comparison without separate runs; the control (Study B) only for the two augmentation groups. 356 planned runs reduced to 96.
- Not included: repeating the study at 25% of the distinct photos; finer 10% steps (would be 185 runs for Study A). Either can be added only before the first run.

## After the runs (added 2026-12-16; the plan above is unchanged)

- Run 2026-12-15 21:59 to 2026-12-16 01:28: the reproducibility check passed (byte-identical test logits), then all 95 runs finished with no failure or retry. No deviation from the plan.
- Analysis as planned: `tools/analyze_dup_extension.py` → `results/extension_duplicates/analysis/` (report.md, vs_baseline.csv, copies_vs_repeats.csv, all_runs.csv). Figure: `tools/fig_dup_extension.py` → `figures/results/fig9_duplicate_dose.png`.
- Training times are not compared: the GPU's speed changed during the night independently of the condition.
- Reported in the paper as Sections 3.8, 4.10 and 5.8, Supplementary Tables S7–S8 and Figure S5.
