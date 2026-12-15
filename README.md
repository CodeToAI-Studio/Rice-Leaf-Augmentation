# Data augmentation under limited training data: rice leaf disease classification

Does a basic augmentation pipeline do as well as advanced ones (AutoAugment, MixUp/CutMix) when only 10–100% of the training data is available, and what does each cost to train? This repository holds the pre-registered protocol, the code, the data splits and the experiment records for that study.

**Status (2026-12-11).** The protocol was locked and tagged `prereg-v1.0` (commit `08a89ac`) before any run. All 250 runs finished on 2026-12-11 and the pre-registered analysis has been run: see [results/analysis/report.md](results/analysis/report.md) and `figures/results/`. Two runs were retrained after a power cut, with identical logits (deviation D-1, [logs/deviations.md](logs/deviations.md)).

## Design

| Factor | Levels |
|---|---|
| Augmentation (training images only) | none; basic (rotation up to 20°, random crop of 70–100% of the area, horizontal and vertical flips, mild colour jitter with hue ±0.02); policy (AutoAugment, ImageNet policy); mixed-sample (MixUp α 0.2 or CutMix α 1.0, 50/50 per batch) |
| Training data | 10%, 25%, 50%, 100% of the training split; nested and class-stratified |
| Seeds | 42, 123, 456, 789, 2026 (each seed draws its own split and fractions) |
| Primary model | MobileNetV3-Large, ImageNet-pretrained (torchvision `IMAGENET1K_V2`) |
| Splits | 70/15/15, group-aware: near-copies (same class, pHash distance ≤ 4) never cross splits; copies (≤ 2) removed |

| Block | What it tests | Runs |
|---|---|---:|
| Main | MobileNetV3-Large, primary dataset, 4 arms × 4 fractions × 5 seeds | 80 |
| A12 | Same with EfficientNet-B0 (second model) | 80 |
| A11 | Same with MobileNetV3-Large on RiceLeafDiseaseBD (second dataset) | 80 |
| D14 | The leaky protocol of earlier work (no deduplication, random 80/10/10), none and basic at 100% | 10 |

**Hypotheses** (spec §12). H1: at 10%, 25% and 50%, basic is non-inferior to both advanced arms (95% CI lower bound of basic − advanced above −2 macro-F1 points) and cheaper to train. H2: policy − mixed is positive at 10% and smaller or negative at 100%.

**Measured for every run:** macro-F1 (primary), accuracy, ROC-AUC, per-class F1, confusion matrix; calibration (ECE, NLL, Brier, before and after temperature scaling); 12 corruption cells (blur, noise, JPEG, brightness × 3 severities); an external test set of 2,401 images from 4 independent sources; training time, GPU energy, and inference time.

The full protocol is [configs/research_spec.md](configs/research_spec.md) (v1.0, locked); the reasons for each choice are in [configs/protocol_decisions.md](configs/protocol_decisions.md).

## Data

| Role | Dataset | Source | Licence |
|---|---|---|---|
| Primary | Rice Leafs Disease Dataset (Saputra), 6 classes, 2,628 images | [Kaggle](https://www.kaggle.com/datasets/dedeikhsandwisaputra/rice-leafs-disease-dataset), version 1 | Not stated |
| Second | RiceLeafDiseaseBD (Munna et al.), 6 classes, 9,769 images | Mendeley Data [10.17632/86s4jzj2m4](https://doi.org/10.17632/86s4jzj2m4), version 3 | CC BY 4.0 |
| External test | Sethy et al. | Mendeley Data [10.17632/fwcj7stb8r.2](https://doi.org/10.17632/fwcj7stb8r.2) | CC BY 4.0 |
| External test | Dhan-Shomadhan (field-background images) | Mendeley Data [10.17632/znsxdctwtt.1](https://doi.org/10.17632/znsxdctwtt.1) | CC BY 4.0 |
| External test | RiceLeafBD (Healthy class only) | Mendeley Data [10.17632/kx9rx8p2mz.1](https://doi.org/10.17632/kx9rx8p2mz.1) | CC BY 4.0 |
| External test | RiceLeafDisease-BD5 | Mendeley Data [10.17632/sjkptpgv79](https://doi.org/10.17632/sjkptpgv79), version 2 | CC BY 4.0 |

**No images are included.** The primary dataset's licence is not stated, so its images are not redistributed. The repository has what is needed to rebuild every split exactly from your own download: the audit manifest (`results/audit/manifest.csv`: file path, SHA-256, size and perceptual hashes for every file) and the split files (`data/splits/`: for each image, its split, the smallest training fraction it belongs to, its duplicate group and its SHA-256). The cache builder checks each file's SHA-256 and stops if anything differs.

The data audit (exact and near-duplicates, label conflicts, overlap between datasets) is written up in [logs/data_audit_2026-12-09.md](logs/data_audit_2026-12-09.md). Download dates, versions and archive checks are in [data/raw/DOWNLOADS.md](data/raw/DOWNLOADS.md).

## Reproduce

Tested on Windows 11 with one NVIDIA RTX 3050 6 GB laptop GPU. Commands are run from the repository root; `-I` keeps Python from importing files from the current folder.

**1. Environment** (Python 3.13; exact versions in [requirements.txt](requirements.txt))

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
python -I -m pytest -q tests        # 38 tests: split leakage, pipelines, metrics, analysis, figures, preflight, manuscript filler
```

**2. Data.** Put each dataset in the folder named in [data/raw/DOWNLOADS.md](data/raw/DOWNLOADS.md); the exact image roots are listed at the top of `src/audit/data_audit.py`. The Kaggle dataset downloads without a login:

```bash
KAGGLEHUB_CACHE=data/raw/rice_leaf_disease/_download python -I -c "import kagglehub; kagglehub.dataset_download('dedeikhsandwisaputra/rice-leafs-disease-dataset')"
```

**3. Audit, splits, cache.** The audit outputs and split files are already in the repository, so this step is only needed to check them. Rebuilding gives byte-identical split files.

```bash
python -I src/audit/data_audit.py manifest      # then: dups, groups
python -I src/data/splits.py split --dataset kaggle --dedup --ratios 0.7 0.15 0.15 --per-seed --out data/splits/kaggle
python -I src/data/splits.py split --dataset munna  --dedup --ratios 0.7 0.15 0.15 --per-seed --out data/splits/riceleafdiseasebd
python -I src/data/splits.py split --dataset kaggle --leaky --ratios 0.8 0.1 0.1 --per-seed --out data/splits/kaggle_leaky_d14
python -I src/data/splits.py external --out data/splits/external
python -I src/data/cache.py build kaggle munna external   # decodes every image once (~2.8 GB)
```

The leakage figure in the paper (about 65% of test images have a copy in training under a random 80/10/10 split) comes from `tools/leak_simulation.py`. It needs only the audit output `results/audit/dup_groups.csv`, not the images, runs in a few seconds, and writes `results/audit/leak_simulation.csv`:

```bash
python -I tools/leak_simulation.py
```

**4. Runs.** The run order is fixed and shuffled (seed 20261210); [experiments/run_plan.csv](experiments/run_plan.csv) is the pre-registered list.

```bash
python -I src/run_plan.py status
python -I src/run_plan.py run --limit 250     # ~13-15 h on the RTX 3050; resumes where it stopped
python -I src/train.py --block main --model mnv3 --dataset kaggle --arm basic --fraction 0.25 --seed 42   # one run
```

Each run writes its config and per-epoch log to `experiments/<block>/<run>/`, its metrics and logits to `results/runs/<block>/<run>/`, and its checkpoint to `models/`. Failed attempts are retried with the same seed and logged in `logs/run_failures.csv` (created on the first failure). Identical reruns are bit-exact (checked in the pilot, [logs/pilot_2026-12-10.md](logs/pilot_2026-12-10.md)).

**5. Results.** One command checks every run and then builds all tables and figures:

```bash
python -I tools/make_results.py              # writes results/analysis/ and figures/results/
python -I tools/make_results.py --synthetic  # the same pipeline on fake results, as a code test
```

It first runs a preflight: every planned run present and complete, configs matching the plan, finite logits, checkpoints and split hashes, one GPU and one software setup, and training code identical to `prereg-v1.0`. It refuses to analyse anything if a planned run is missing (the only allowed gap is the pre-registered cut, with `--accept-cut`). Then it runs the pre-registered analysis (`src/analysis/analyze.py`), figures 1–7 (`src/figures/results_figures.py`), the Grad-CAM figure (`src/figures/gradcam.py`), and writes `MANIFEST_REAL_RESULTS.md` with the SHA-256 of every output (the synthetic code test writes `MANIFEST_SYNTHETIC_CODE_TEST.md` instead, in its own folder). Last, `tools/fill_results.py` fills the `{{...}}` number tokens in the manuscript draft from the analysis files into `paper/draft/manuscript_filled.md`, so no number in the paper is copied by hand; it stops if any token has no value, and never writes synthetic numbers into `paper/`.

**6. Exploratory extensions.** Planned after the pre-registered analysis, each committed before its first run; they do not change the pre-registered results.

```bash
# Ten seeds (configs/extension_ten_seeds.md)
python -I tools/run_extension.py run          # 80 more runs of the main block
python -I tools/analyze_extension.py          # -> results/extension_ten_seeds/analysis/

# The dataset's own copies as augmentation (configs/extension_duplicates.md)
python -I tools/duplicate_types.py            # classifies each copy -> results/exploratory/duplicate_types.csv
python -I tools/run_dup_extension.py splits   # split files + leakage check -> data/splits/kaggle_dup/
python -I tools/run_dup_extension.py check    # retrains one registered run; logits must be byte-identical
python -I tools/run_dup_extension.py run      # 95 runs (~3.5 h on the RTX 3050)
python -I tools/analyze_dup_extension.py      # -> results/extension_duplicates/analysis/
python -I tools/fig_dup_extension.py          # -> figures/results/fig9_duplicate_dose.png
```

## Repository map

```text
configs/         research spec v1.0 (locked), decision record, archived drafts
data/raw/        downloaded datasets (not in git)
data/splits/     split files, one per seed, each with a JSON summary
data/processed/  image cache (not in git)
experiments/     run plan; per-run config and epoch logs
figures/         audit, augmentation examples, results
logs/            research journal, data audit, pilot, power settings, run log
models/          checkpoints (not in git)
paper/           manuscript draft
references/      BibTeX and reading notes (PDFs are not in git)
results/         audit outputs, per-run metrics and logits, analysis
src/             audit, splits, cache, pipelines, models, metrics, training, analysis, figures
tests/           leakage, pipeline, analysis, figure and preflight tests
tools/           results pipeline; a helper that restores the laptop lid setting after the runs
```

## Research integrity

- **Pre-registration.** Spec v1.0 and all code were committed and tagged `prereg-v1.0` before any run. Check that the training code is unchanged with `git diff prereg-v1.0 -- src/train.py src/models.py src/metrics.py src/data src/run_plan.py` (the preflight does this too). Changes after the tag are listed in the spec's change log (§17) and deviations in §16.
- **No early looks.** Test, external and corruption results are not read until all runs are done; the results pipeline enforces this.
- **Everything is reported:** all planned runs and seeds, failed attempts, and the D14 comparison with the leaky protocol.
- Each run records a fingerprint of `src/` (`code_sha256`). Figure and analysis scripts were added to `src/` during the runs, so runs carry several fingerprints; the training code is checked against the tag instead.
- Working notes, decisions and corrections are dated in [logs/research_journal.md](logs/research_journal.md).

## Licence

The code (`src/`, `tools/`, `tests/`, `configs/` and the scripts in `paper/`) is released under the [MIT License](LICENSE), copyright (c) 2026 Keshab Upadhyay. The split files, audit outputs, per-run results and analysis outputs, and the figures made by this project are released under [CC BY 4.0](LICENSE-DATA.md). Neither licence covers the images of any dataset, which keep their owners' terms (see [Data](#data)); the trained model files, which are not part of the repository; or the manuscript text. Details, including the CC BY images inside some figures, are in [LICENSE-DATA.md](LICENSE-DATA.md).

## Before a public release

[AUTHOR] To do before the repository is made public:
- Optional: have `tools/make_results.py` record full 64-character SHA-256 values in `results/analysis/MANIFEST_REAL_RESULTS.md` (it currently records the first 16 characters, which is enough to detect changes; git keeps the full history).
- Create the GitHub repository (suggested: https://github.com/CodeToAI-Studio/rice-leaf-augmentation) and archive the tagged release on Zenodo for a DOI.
- Add the preprint to `CITATION.cff` as `preferred-citation` once it exists.
- Leave out the figures that show thumbnails of primary-dataset (Kaggle) images: the audit comparison sheets involving `kaggle` in `figures/audit/`, `figures/augmentation/aug_examples_kaggle.png` and the Grad-CAM figure `figures/results/fig8_gradcam.*`. They are in this repository's history since commit `08a89ac`.
