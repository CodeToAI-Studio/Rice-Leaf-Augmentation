# Data audit: all five datasets

**Date:** 2026-12-08/09. **By:** Claude, for the project author. **Status:** complete; findings feed the protocol decisions (D10–D13 in `configs/protocol_decisions.md`).
**Reproduce:** `python -I src/audit/data_audit.py manifest`, then `dups`, `groups`; figure: `python -I src/audit/plot_audit.py`.
**Outputs:** `results/audit/manifest.csv` (one row per image: SHA-256, format, size, EXIF orientation, 8 perceptual hashes), `near_pairs.csv`, `exact_duplicates.csv`, `dup_groups.csv`; `figures/audit/class_counts.png`, `figures/audit/pairs_*.png` (contact sheets used for calibration), `figures/audit/kaggle_label_conflict.png`.

## Headline findings

1. **47% of the Kaggle primary dataset are copies.** 2,628 files contain about **1,382 distinct photos**. Most copies are **flipped or rotated** versions of the same image (at distance 0: 767 left-right flips, 293 rotations by 180°, 521 rotations by ±90° with or without a flip, 392 identical). Each class was padded to exactly 438 this way: Leaf Scald has only ~148 distinct photos, Healthy ~375.
2. **Kaggle's own train/validation folders leak:** 337 of 528 validation images (64%) have a copy in the training folder.
3. **A random 80/10/10 split, as used by Abiyyu & Rahardi (2026), leaks too:** across 200 simulated splits, **65% of test images (range 56–72%) have a copy in training**. Their 95.8% accuracy is very probably inflated. This is a reportable finding in its own right.
4. **Because the copies are flips and rotations, the Kaggle set is already partly augmented.** A "none" arm trained on it would not be augmentation-free. Deduplicating is needed for the comparison to mean what it says (decision D10).
5. **No overlap between Kaggle and any of the four Mendeley datasets.** Every cross-dataset match found by the hash was inspected and was a false match (different leaves with a similar thin-leaf-on-white layout). RiceLeafDiseaseBD and RiceLeafBD have no Kaggle match even at distance 8.
6. **RiceLeafBD provenance problem:** all Bacterial Leaf Blight (422) and Brown Spot (356) images and 283 Tungro images have Facebook-style file names and no camera metadata; only Healthy (252) and 247 Tungro images are camera files. The dataset describes itself as smartphone field photos. Source and class are therefore confounded, and 22 byte-identical files sit in two different class folders.
7. **Sethy et al. 2020 (added Dec 9) is mostly augmented copies:** 5,932 files from only **~366 distinct photos** (BLB 75, Blast 80, Brown spot 101, Tungro 110), checked by eye inside the two largest groups. File-name numbers are not photo IDs (one leaf appears as `_074` … `_186`).
8. **One real overlap: the Kaggle set contains a Sethy photo.** Kaggle `train/brown_spot/brown_spot (328).jpg` is the same leaf as Sethy's `brownspot_orig_096` group (16 matching copies, confirmed by eye). This supports the Kaggle page's "collected via the internet". Nothing else matches between Kaggle and Sethy at distance ≤ 6.
9. **All 24,145 files open without errors.** No corrupt or truncated images; no format/extension mismatches.

## Per-dataset summary

| Dataset | Files | Distinct photos (same-class pHash ≤ 2) | Exact duplicate sets | Cross-class identical files | Image size | EXIF rotation tags | Notes |
|---|---:|---:|---:|---:|---|---|---|
| Kaggle (primary) | 2,628 | 1,382 (47% copies) | 252 | 0 | 1600×1600 (2 are 1600×1548) | none | Pre-split folders leak (finding 2) |
| RiceLeafDiseaseBD | 9,769 | 9,177 (6%) | 39 | 8 | 1024×1024 | 1 | Single-label check passed; imbalanced (Leaf smut 724 to Tungro 2,244) |
| RiceLeafDisease-BD5 | 3,150 | 2,766 (12%) | 2 | 0 | 300×300 (all) | none | Page text says 2,545 images; the extra ~600 match the ~12% copies only partly. Images were resized before release |
| RiceLeafBD | 1,560 | 1,459 (6%) | 98 | 22 | 534 different sizes | 287 | Provenance problem (finding 6); "(1)" duplicate downloads explain the 5 extra BLB files |
| Dhan-Shomadhan | 1,106 | 1,102 | 0 | 0 | 1952×4160 / 4160×1952 | 386 | Field-background subset: Brown spot 49, Leaf scald 74, Blast 74 |
| Sethy et al. 2020 | 5,932 | ~366 (94% copies) | many | 0 | mostly 300×300 (357 sizes) | 432 | Heavily augmented release; one photo also in Kaggle (finding 8) |

Kaggle distinct photos per class: BLB 182, BS 250, H 375, LB 252, LS 148, NBS 175.

## Method

- **Integrity:** each file fully decoded with Pillow 12.3; errors recorded, none found.
- **Exact duplicates:** identical SHA-256 of the file bytes.
- **Near-duplicates:** 64-bit pHash (identical to the `imagehash` library; verified on 5 images), computed for the image under all 8 flips/rotations. Distance = smallest Hamming distance over the 8. Distances are always even because each hash has exactly 32 ones.
- **Threshold calibration (by eye, contact sheets of 12 random pairs per band):** d = 0: 12/12 true copies; d = 2: ~10/12; d = 4: about half, mostly true when the class matches; d = 6: mostly false. All inspected cross-class matches were false, including 5 Kaggle Leaf Scald / Narrow Brown Spot files at d = 0 (two different leaves, both thin vertical strips). The pre-stated threshold of 6 is too loose for these images: linking at d ≤ 6 chained 909 Kaggle images into one group.
- **Grouping rule adopted:** link pairs **only within a class**; d ≤ 2 for counting duplicates, d ≤ 4 for keeping groups together when splitting (largest Kaggle group: 36 images). Byte-identical files are always linked.
- **Limits:** pHash does not catch heavy crops, zooms or colour edits, so the true number of copies may be somewhat higher. Cross-dataset checks compare each dataset against Kaggle only.

## External test set under D13 (computed)

One copy per duplicate group; RiceLeafBD camera files only (Healthy); Dhan-Shomadhan field background only; groups with any Kaggle match at pHash ≤ 6 removed (104 files, including the shared Sethy photo); cross-class identical files removed.

| Class | Sources (distinct photos) | Total |
|---|---|---:|
| Bacterial leaf blight | Sethy 75 | 75 |
| Brown spot | Sethy 100, Dhan-Shomadhan 49 | 149 |
| Healthy | RiceLeafBD 251, BD5 719 | 970 |
| Leaf blast | BD5 581, Sethy 80, Dhan-Shomadhan 74 | 735 |
| Leaf scald | Dhan-Shomadhan 74 | 74 |
| Narrow brown spot | BD5 398 | 398 |
| **Total** | 4 independent sources (corrected 2026-12-10; first version said 5) | **2,401** |

Imbalanced, so report macro-F1, per-class F1, and results per source.

## Consequences for the protocol

See `configs/protocol_decisions.md`, Part 3 (D10–D13): deduplicate Kaggle before splitting; group-aware splits; a different split per seed because the deduplicated test set is small; apply EXIF orientation when loading; change the external-test composition because of the RiceLeafBD provenance problem; exclude cross-class identical files everywhere. Optional: a small "leaky protocol" replication to measure how much a random split inflates accuracy.
