# Biology check of the augmentation arms

**Figures:** `figures/augmentation/aug_examples_kaggle.png`, `figures/augmentation/aug_examples_riceleafdiseasebd.png` (made 2026-12-10 by `src/figures/augmentation_examples.py`; one training leaf per class from the seed-7 pilot split, picked at random with a fixed seed, not chosen by eye).
**Reviewer:** the author (sign-off needed before the main runs; this is the last point at which a pipeline may change).

## What the figures show (Claude's observations, for the author to confirm or correct)

| Arm | Lesion still visible? | Notes |
|---|---|---|
| Basic | Yes, in every cell, both datasets | Rotation corners are black; crops keep the lesion; small hue change keeps colour diagnostic |
| Policy (AutoAugment, ImageNet policy) | Shape and pattern yes; **colour often no** | About a third of draws apply Invert, Solarize or Posterize (e.g. Kaggle BLB and leaf blast; RiceLeafDiseaseBD healthy and leaf smut). Colour is diagnostic (brown vs yellow vs green), so these draws carry a distorted colour signal |
| Mixed-sample | MixUp: faint but visible. CutMix: **sometimes removed** | CutMix can paste the other image over the lesion while the label keeps its weight (e.g. Kaggle leaf scald, 0.50 LS with the lesion almost gone). Known property of CutMix; part of what the arm tests |

## Options for the author

1. **Keep as locked (Claude's recommendation).** The study compares the standard, off-the-shelf methods as practitioners use them; these effects are part of what is being measured. Report them in the paper with these figures, and use the per-class results to see whether the colour-dependent classes suffer under the policy arm.
2. **Change the policy arm** to drop the colour-destroying operations (Invert, Solarize, Posterize). This makes it a custom policy, no longer "AutoAugment ImageNet", and needs a spec revision (1.1) before any run.

## Decision

[x] keep as locked (signed off by the author, 2026-12-10). The colour-changing AutoAugment draws and CutMix pasting over lesions are reported in the paper with these figures, and examined through the per-class results.
