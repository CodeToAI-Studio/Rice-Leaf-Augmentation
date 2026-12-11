# Exploratory extension: five more seeds for the main block

**Written 2026-12-11, after the pre-registered analysis and before any extension run.** This file is committed before the first extension run, so its git timestamp shows the plan came first.

## Why

The pre-registered study (spec v1.0, tag `prereg-v1.0`) used five seeds. Its 95% intervals were wide, so H1 (non-inferiority, margin 2 macro-F1 points) could not be decided precisely. This extension adds five seeds to the main block to estimate the same contrasts more precisely.

## Status in the paper

- **Exploratory.** The pre-registered results and verdicts (H1 not supported, H2 not supported) are final and are reported unchanged as the primary result.
- The extension is reported in its own clearly labelled section, whatever it shows.
- No further seeds will be added after seeing these results (no optional stopping).

## Design

- Block: main only (MobileNetV3-Large, primary Kaggle dataset). 4 arms × 4 fractions × 5 new seeds = **80 runs**.
- New seeds: **101, 202, 303, 404, 505**, chosen now, before any extension run. None was used before (registered seeds 42, 123, 456, 789, 2026; pilot seed 7).
- Splits: made by the unchanged `src/data/splits.py` with the registered settings (`--dataset kaggle --dedup --ratios 0.7 0.15 0.15 --per-seed`). Each seed's split depends only on that seed: regenerating seed 42 gave a byte-identical split file. The new files are added next to the registered ones in `data/splits/kaggle/`; no existing split file changes.
- Training and evaluation: the unchanged `src/train.py`, run through `tools/run_extension.py`, which only (1) widens the seed check in `train.py` to accept the five new seeds and (2) moves each finished run's outputs to `results/extension_ten_seeds/` so they never mix with the registered results. Every setting (model, schedule, early stopping, workers = 2, evaluation) is the registered one.
- Run order: shuffled with seed 20261211. A failed run is retried with the same seed, as in the registered runs.

## Analysis

- The unchanged `src/analysis/analyze.py`, applied to the 160 main-block runs (registered seeds plus the new ones): the same 16 contrasts, 95% t-intervals (now 9 degrees of freedom), Holm correction, two-level bootstrap, H1 non-inferiority check with δ = 2 and the same cost rule, H2 intervals and exchange rate.
- Reported alongside the five-seed results, never replacing them.
- No look at test, external or corruption results of the extension until all 80 runs are done.

## Sensitivity analysis (no new runs)

For each primary contrast, the smallest true difference the design could detect with 80% power (two-sided α = 0.05, paired t-test), and the half-width of the 95% interval, computed from the observed standard deviation of the paired differences, for 5 and 10 seeds. Written by `tools/sensitivity.py` to `results/exploratory/sensitivity.csv`.
