# Provenance of this public repository

Built on 2026-12-17 by `tools/make_release.py` from the working repository at commit `dd80cc7`. The history was rewritten with `git filter-branch` so that every commit keeps only the allowed files; commit messages, author dates and the `prereg-v1.0` tag were kept, and commits left empty were dropped. Rewriting changes every commit id, so the ids mentioned in the research journal and logs are the original ones; the table below maps them.

## What was removed from every commit

- Figures showing thumbnails of primary-dataset (Kaggle) images, whose licence is not stated:
  `figures/results/fig8_gradcam.*` and the sheets in `figures/audit/` and `figures/augmentation/`
  with `kaggle` in their names. The paper uses only CC BY images (Figure 1, Supplementary Figure S4).
  `tools/make_results.py` still makes `fig8_gradcam.*` locally from your own download.
- Private working documents: manuscript drafts and author notes (`paper/`), reading notes and
  literature planning (`references/` except the BibTeX file and the search log), early planning notes
  (`ROADMAP.md`, `DAY1_DONE.md`, `day1_research_understanding.md`, `top5_papers_lit_review/`),
  learning notebooks (`notebooks/`), reference-manager and local-file logs, laptop power settings, and
  a laptop helper script (`tools/restore_lid_after_runs.sh`).
- No code, configuration, split file, run result, analysis output or research log used to produce
  the results was removed.

## Pre-registration

The protocol, hypotheses, analysis plan and code were tagged `prereg-v1.0` before the first run (original commit `08a89ac`, here `be17d04`). To check that the training code used for every run is the tagged code:

```bash
git diff prereg-v1.0 -- src/train.py src/models.py src/metrics.py src/data src/run_plan.py   # prints nothing
```

Commit dates are recorded by the author's computer; they are not an independent timestamp.

## Commit map

| Original | Public | Date | Message |
|---|---|---|---|
| `1f6d3b6` | `58f8b62` | 2026-09-16 07:23 UTC | Complete research foundation and experiment specification |
| `2689b86` | `0a69c81` | 2026-09-16 07:35 UTC | Lock official title and correct dataset, advanced aug, and hypothesis |
| `a46317a` | `e81394b` | 2026-09-16 07:54 UTC | Finalize Day 1 understanding, DoD checklist, and agent risk controls |
| `08a89ac` | `be17d04` | 2026-12-10 16:57 UTC | Lock protocol v1.0 before any experiment run (pre-registration) |
| `40bdbbc` | `7969e7b` | 2026-12-10 18:01 UTC | Add result figure scripts, Grad-CAM, references; fix source count |
| `24e1c86` | `d2c3300` | 2026-12-10 18:20 UTC | Add one-command results pipeline; rewrite README; pin requirements |
| `9cae527` | `f611464` | 2026-12-10 18:39 UTC | Draft Introduction and Related Work for the author to rewrite |
| `4d217ba` | `b944d1d` | 2026-12-10 18:50 UTC | Check Methods draft against spec v1.0 and code; fix 18 gaps |
| `17794cc` | `2f9c352` | 2026-12-10 18:59 UTC | Fill manuscript numbers from the analysis files; Results as tokens |
| `04cb413` | `88d594b` | 2026-12-11 10:28 UTC | Add all 250 runs, the pre-registered analysis and result figures |
| `900bbe5` | `4ab2208` | 2026-12-11 10:28 UTC | Draft Results, Discussion and abstract from the analysis |
| `9805aa9` | `6b80daa` | 2026-12-11 10:28 UTC | Add class review documents and update literature records |
| `e5bcdb9` | `6fb994e` | 2026-12-11 10:28 UTC | Track data/raw/DOWNLOADS.md (download records the README links to) |
| `6df77da` | dropped (touched only removed files) | 2026-12-11 10:31 UTC | Write data and code availability statements |
| `c338b08` | `11b2a1b` | 2026-12-11 11:01 UTC | Plan exploratory ten-seed extension before any extension run |
| `c198e2c` | `0467e3d` | 2026-12-11 13:03 UTC | Add presentation, practice questions, sensitivity analysis and ten-seed extension so far |
| `8f23305` | `1064dc0` | 2026-12-11 13:49 UTC | Add MIT licence, citation file and author details; extension runs 61-77 |
| `a6e6610` | `f2b340f` | 2026-12-11 14:07 UTC | Finish the ten-seed extension, add ten-seed results and the CC BY Grad-CAM figure |
| `c7ef6bf` | `a474468` | 2026-12-11 14:26 UTC | Pre-submission check of the manuscript |
| `712ad91` | `5f9f8c0` | 2026-12-11 14:31 UTC | Add the public release builder |
| `3db2253` | `4b466f5` | 2026-12-11 14:41 UTC | License the results and split files under CC BY 4.0 |
| `86c7ff7` | `4e2b9fd` | 2026-12-11 16:09 UTC | Fill author notes, add second author, add paper build script |
| `69d96bd` | `6c608d7` | 2026-12-12 07:55 UTC | Add reproducible leak simulation; note post-experiment gaps |
| `1350790` | `08e4bbf` | 2026-12-15 16:09 UTC | Plan duplicate-augmentation extension before any run |
| `d4913de` | `b1aa447` | 2026-12-15 16:32 UTC | Add duplicate-extension runner, analysis script and split files |
| `e8502c4` | dropped (touched only removed files) | 2026-12-15 16:44 UTC | Draft methods for the duplicate-augmentation extension (Section 3.8) |
| `2c17661` | `c5e9e29` | 2026-12-15 19:55 UTC | Add duplicate-extension results, analysis, figure and paper text |
| `893b3f6` | dropped (touched only removed files) | 2026-12-16 02:58 UTC | Add the duplicate extension to the abstract |
| `6e2d253` | `12c0e7e` | 2026-12-17 13:05 UTC | Release builder: keep the duplicate-extension run log; list Supplementary Figure S5 |
| `4962f52` | `4c5d675` | 2026-12-17 17:17 UTC | Revise manuscript after review; fix bibliography entries |
| `dd80cc7` | `b163f62` | 2026-12-17 17:25 UTC | README and CITATION.cff: say pre-specified, as the paper does |
