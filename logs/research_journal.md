# Research Journal

---

## 2026-09-16 — Research design locked (title + gap brief)

### Official title

**Evaluating Data Augmentation Strategies for Image Classification Under Limited Training Data: A Controlled Study of Basic vs. Advanced Augmentation**

### Corrections applied after Day 1 draft

- Dataset → **Rice Leaf Disease (Kaggle, ~2,628 images, 6 classes)** — not RiceLeafDiseaseBD
- Advanced aug → **MixUp, CutMix, AutoAugment** — not affine/blur/erasing
- Hypothesis → **basic ≥ advanced under limited data**, with lower cost — not “advanced helps most when scarce”
- Files updated: `README.md`, `configs/research_spec.md`, `day1_research_understanding.md`

---

## 2026-09-16 — Catch-up Day 1: Research Foundation

### Completed work

- [x] Answered all 9 research-understanding questions in `day1_research_understanding.md`
- [x] Created full project directory structure (`data/`, `src/`, `configs/`, etc.)
- [x] Wrote `README.md` with five-sentence research summary
- [x] Wrote frozen experiment specification in `configs/research_spec.md`
- [x] Documented hypothesis, metrics, and automation integrity rules
- [x] Identified terms still needing deeper study
- [x] Locked official title and corrected dataset/hypothesis from full research brief

### What I learned

- The study is a **factorial experiment**: augmentation (3 levels) × training-data fraction (4 levels) × seeds (3) = 36 runs.
- **10/25/50/100%** refers to subsampling the **training split only**, after a fixed 80/10/10 stratified split — not the whole dataset.
- **Rice Leaf Disease (Kaggle)** is the primary dataset: small, balanced, agricultural, under-studied for this RQ.
- **MobileNetV3-Large** is the fixed model (~5.4M params, Colab Free compatible).
- The **hypothesis** is: basic ≥ advanced under limited data (10–50%), with lower computational cost.
- `research_spec.md` is the **contract** for any automation — it must not be changed to chase better numbers.

### What remains unclear

- Exact fine-tuning strategy for MobileNetV3-Large (how many layers to unfreeze) — not in the frozen spec yet; decide before coding and lock it if it becomes a fixed rule.
- Exact MixUp/CutMix/AutoAugment hyperparameters (α, policies) — need a fixed recipe before training starts.
- Whether ROC-AUC uses one-vs-rest macro average — confirm in evaluation code.
- Inference-time device must be identical across all 36 runs (Colab T4 class).
- Exact per-class counts after 80/10/10 on Rice Leaf Disease — inspect after download.

### Possible automation errors

| Risk | Why it matters | What I personally verify |
|------|----------------|--------------------------|
| Test/val images leak into training | Inflates metrics; study invalid | Saved split indices are disjoint |
| Augmentation applied to val/test | Invalid comparison | Dataloaders: train-only aug |
| Agent changes architecture/LR/epochs after poor results | Spec drift; cherry-picking | Reject any edit to `research_spec.md` without my approval |
| Reports only best seed | Cherry-picking | All three seeds logged; mean ± std |
| Uses MixUp/CutMix on full dataset when cell is “10%” | Wrong experimental cell | Subsample counts ≈ 10/25/50/100% of **train split** |
| Swaps dataset to CIFAR-10 “for better numbers” | Wrong research question | Dataset remains Rice Leaf Disease |
| Silent batch-size / LR change on OOM | Confounds results | Fail loudly; do not retune quietly |
| Confuses inference time with training time | Wrong efficiency claim | Metric is ms/image at batch size 1 |

### What I will verify (human checkpoint)

- [ ] Split script produces exactly 80/10/10 stratified partitions with no overlap
- [ ] 10% subsample uses ~10% of **train split** per class (not 10% of whole dataset)
- [ ] Pipelines match: none / basic (flip/crop/rot/color) / advanced (MixUp, CutMix, AutoAugment)
- [ ] Test set never augmented; evaluated once per run after training
- [ ] Seeds 42, 123, 456 all logged under `experiments/`
- [ ] Metrics: accuracy, macro F1, ROC-AUC (ovr macro), inference time ms/image
- [ ] No post-hoc changes to frozen conditions for better numbers

### Five-sentence summary

*(Also in README.md)*

Small labeled datasets are common in agriculture, and recent surveys show augmentation can improve small-dataset performance by roughly 15–43%, but the optimal strategy remains dataset-dependent. This study asks how none, basic, and advanced augmentation affect MobileNetV3-Large accuracy when only 10–100% of the Rice Leaf Disease training split is used (2,628 images, 6 balanced classes). We run a controlled 3×4 factorial experiment with three seeds, an 80/10/10 stratified split, and fixed training rules. Performance is measured by test accuracy, macro F1, ROC-AUC, and inference time, with no test-set augmentation and no post-hoc design changes. The expected contribution is empirical guidelines for choosing basic vs. advanced augmentation under limited labeling budgets on an agricultural dataset.

### 2-minute explanation practice (done in session)

**Problem → Gap → Experiment → Metrics → Contribution**

*Problem:* Small agricultural image datasets need strong classifiers, but labeling is expensive and the best augmentation strategy under limited data is unclear.

*Gap:* Surveys call for systematic basic-vs-advanced comparisons under 10–100% training data on domain-specific datasets — not only CIFAR-10 / Tiny ImageNet.

*Experiment:* Train MobileNetV3-Large on Rice Leaf Disease with none/basic/advanced × 10/25/50/100%, fixed 80/10/10 split, three seeds, 36 runs. Hypothesis: basic ≥ advanced under limited data, with lower cost.

*Metrics:* Test accuracy, macro F1, ROC-AUC, inference time; paired t-test and Cohen's d.

*Contribution:* Empirical guidelines for augmentation strategy selection under limited training data on an agricultural dataset.

### Next task

**Day 2** (see [`ROADMAP.md`](../ROADMAP.md) Resume Tracker):

1. Catch up unfinished Day 1 tools if needed (Zotero / Overleaf / GitHub / PyTorch install).
2. Hour 1: Read 5 survey papers (abstract + conclusion); annotate Problem / Method / Results / Gap in Zotero.
3. Continue Day 2 hours: `literature_summary.md`, finish PyTorch blitz, start CIFAR-10, 300-word Related Work draft.

Full 60-day plan lives in `ROADMAP.md` (Sep 16 → Nov 15, 2026). Frozen experiment rules remain in `configs/research_spec.md`.

---

## 2026-09-18 — Day 2 literature search (partial)

### Completed

- Opened Chrome → Google Scholar (survey / MixUp-CutMix / rice queries)
- Curated Top-10 closest papers + gap verdict → `references/literature_shortlist_day2.md`
- Downloaded open PDFs → `references/pdfs/` (RandMSAugment, Coffee leaf DA, Geiping ICLR, Less-Is-More, surveys, MixUp/CutMix/AutoAugment)

### Gap conclusion

Topic is a **real design gap**: no controlled none/basic/advanced × 10–100% on rice + MobileNetV3-Large with cost tradeoff. Closest “almost” paper: Haikal et al. 2024 (rice + MobileNetV3 + MixUp/CutMix, full data).

### Next

1. Import shortlist into Zotero and annotate
2. Write `literature_summary.md`
3. Continue Day 2 Hours 3–5 (PyTorch + 300-word Related Work)

---

## 2026-09-18 � Day 2 progress reconciliation

### Completed locally (previously unrecorded in the roadmap)

- Created 14 structured per-paper notes in `references/notes/`, each covering Problem, Method, Results/Findings, and Gap/limitation.
- Built `references/literature_database.md` with 14 evidence-tracked entries.
- Wrote `references/literature_summary.md` (213-word working synthesis) and `references/research_gap_analysis.md` (255-word evidence/gap analysis).
- Audited the accessible corpus: 12 local project PDFs, 2 Zotero-attached PDFs, and 14 accessible full-text records; duplicate audit found no exact duplicate files.
- Established and documented at least three supportable gaps: no exact rice/MobileNetV3-Large 3�4 comparison, no jointly evidenced multi-metric/three-seed grid, and no direct basic-versus-advanced cost comparison in the accessible corpus.

### Still incomplete (not marked done)

- Import/link local core papers into Zotero and add annotations/tags there.
- Expand the literature-summary draft to the planned one-page deliverable.
- Install/repair a working Python/PyTorch environment; the `py` launcher currently points to a missing Python 3.14 executable.
- Complete the PyTorch exercises and write the 300-word Related Work paper draft.

### Follow-up completion

- Expanded `references/literature_summary.md` into a one-page synthesis covering augmentation families, limited-data evidence, agricultural relevance, the scoped research gap, and the frozen evaluation protocol.

## 2026-09-18 — Day 2 Zotero Automation (BibTeX)

### Completed

- Generated `references/research_project.bib` via Python script.
- Metadata for all 12 core papers (DOIs, authors, titles, years) compiled from local notes.
- Linked local PDFs using absolute paths in the `file` field.
- Integrated per-paper annotations (Problem/Method/Gap) into the BibTeX `note` field.
- Updated `ROADMAP.md` Resume Tracker.

### Manual Step Required (for User)

To complete the Zotero import:
1. Open Zotero.
2. Go to **File > Import...**.
3. Select **"A file (BibTeX, RIS, Zotero RDF, etc.)"**.
4. Choose `C:\Users\kesha\research-project\references\research_project.bib`.
5. Ensure **"Copy files to the Zotero storage folder"** is checked (or uncheck to keep them linked to the `references/pdfs` folder).

This will batch-import all metadata, link the PDFs, and preserve the "Problem/Method/Gap" annotations in the item notes.

## 2026-09-18 — Day 2 PyTorch & Writing Completion

### Completed

- **Environment:** Verified Python 3.13.15 with PyTorch 2.14.0.
- **PyTorch Blitz:** Executed `notebooks/pytorch_blitz.py`. Confirmed tensor creation, GPU (CPU fallback), and Autograd functionality.
- **CIFAR-10 Tutorial:** Executed `notebooks/cifar10_tutorial.py`. Downloaded dataset and trained a simple CNN for 2 epochs (achieved 54% test accuracy).
- **Writing:** Completed 320-word Related Work draft in `paper/related_work_draft.md`.

### Next Task (Day 3)

1. Hour 1: Search `"MixUp CutMix AutoAugment comparative study 2025"`; save 5 core papers.
2. Hour 2: Annotate papers in literature DB / Zotero.
3. Hour 3: Continue CIFAR-10 tutorial to 10 epochs.
4. Hour 4: Write 400 words on Basic vs. Advanced augmentation.



## 2026-12-08 — Literature review + protocol change (spec v0.3)

### Completed

- **Literature review:** Reviewed the local corpus, the Zotero library (9 previously unread PDFs extracted to `references/_pdf_extracts/Zotero_*.txt`) and new OpenAlex/Semantic Scholar searches. Google Scholar blocked automated access. Output: `references/literature_review_top5.md`, with a corpus map, synthesis, gaps and a top-5 reading list (Abiyyu & Rahardi 2026; Haikal et al. 2024; Ravindran & Tomasi 2023; Geiping et al. 2023; Balestriero et al. 2022).
- **Decision:** Split the single advanced arm into a **policy** arm (AutoAugment, ImageNet policy) and a **mixed-sample** arm (MixUp α=0.2 / CutMix α=1.0, 50/50 per batch). Runs 36 → 48. Added H2 (policy beats mixed-sample at 10%, gap shrinks or reverses by 100%), four planned contrasts with Holm correction, and required per-class F1 and confusion matrices.
- **Why:** The bundled arm could not attribute effects. RandMSAugment (Fig. 1) shows policy and mixing methods rank differently at low vs high data. The decision was made before any data download or training, so it is a protocol revision, not a post-hoc change.
- **Updated:** `configs/research_spec.md` (v0.3, §15 change log), `README.md`, `ROADMAP.md` (run counts and Days 13–20), `day1_research_understanding.md` (superseded note).

### Still open before locking

1. Confirm the policy and mixed-sample defaults (spec §6.3–6.4) and set the numeric "comparable" margin for H1.
2. Fine-tuning schedule (spec §13 item 5): Abiyyu & Rahardi used 1e-4 → 1e-5 staged fine-tuning on the same data; the spec says Adam 1e-3.
3. Get the Haikal et al. 2024 full text (SSRN preprint 10.2139/ssrn.4705403 or university access).

### Follow-up (same day): consistency pass

- Saved the top-5 PDFs to `top5_papers_lit_review/` (4 of 5; Haikal needs manual download).
- Updated the remaining v0.3 references: ROADMAP Resume Tracker, Day 3 hours (1, 2, 5 marked done), "3×4" → "4×4" on Days 15 and 24; README status and reading pointer; related-work draft (four conditions); notes on `day1_research_understanding.md`, `literature_summary.md`, `research_gap_analysis.md` saying they predate v0.3.
- Left as historical: DAY1_DONE.md, per-paper notes, shortlist, database, older gap analysis. Study title unchanged (decide whether to rename).

### New roadmap (v2)

- Replaced the September roadmap (archived at `logs/archive/ROADMAP_2026-09_original.md`) with a 6-week plan from 2026-12-08: protocol lock Sat Dec 13 (M1), pipeline verified Sun Dec 20 (M2), 48 runs Mon Dec 28 (M3), analysis Mon Jan 4 (M4), full draft Mon Jan 11 (M5), supervisor Thu Jan 14 (M6), submission by Sun Jan 31 (M7).
- Assumes 4–5 h/day and no hard deadline before Jan 31; adjust if the real deadline differs.
- Next action: Wed Dec 9, read papers #1 and #3 and download #2.

### Roadmap v3: deadline moved to Thu 2026-12-31

- The deadline is now Thu Dec 31 (23 days). ROADMAP.md was rewritten as v3, replacing v2 (Jan 31). Milestones: protocol lock Thu Dec 10, pipeline Sun Dec 13, 48 runs Tue Dec 15, analysis and Results Fri Dec 18, full draft Mon Dec 21, supervisor Tue Dec 22 (comments by Sun Dec 27), submit Thu Dec 31.
- Cuts: targeted reading only, external test dropped, related work adapted from the review, slides after submission, Methods written while runs train.
- Load: about 6–7 h/day on Dec 9–23.

### Roadmap v4: nothing cut, work split, additions

- v3's cuts are reverted (external test, full reading, related work, slides all back). Deadline still Thu Dec 31.
- Work split: the human does reading, decisions, downloads that need logins, the biology check, interpretation, own writing (Discussion, Limitations, Conclusion, Abstract), supervisor contact and submission. Claude does audits, code, runs, statistics, figures, mechanical drafts, consistency checks and reproducibility.
- Environment checked: RTX 3050 6 GB laptop GPU, PyTorch 2.14 + CUDA 13.0 working. All runs will be local, on one fixed GPU.
- Proposed additions (decide items 1–4 at the lock on Dec 10): 5 seeds (80 runs), external test, corruption robustness, calibration (ECE); plus pre-registration tag, energy logging, search log, leakage tests, exchange rates, Grad-CAM illustration.
- Milestones: M1 Dec 10, M2 Dec 11, M3 Dec 13, M4 Dec 15, M5 Dec 19, M6 Dec 21, M7 Dec 31.

### Roadmap v5: aiming for peer-reviewed publication

- Goal widened: besides the university submission (Dec 31), the paper targets a peer-reviewed venue (IEEE / Elsevier / Frontiers level), submission around Fri Jan 8, 2027, with an arXiv preprint.
- Publication additions: a second rice dataset (11) and a second architecture, EfficientNet-B0 (12), both decided at the lock; venue chosen on Dec 10 and the paper written in its template; public code + Zenodo DOI; arXiv; dataset licence checks. With 5 seeds plus 11 and 12, the plan is 240 runs (~10–16 GPU h), Dec 12–14.
- Re-timed milestones: M1 Dec 10 (with venue), M2 Dec 11, M3 Dec 14, M4 Dec 16, M5 Dec 20, M6 Dec 21, M7 Dec 31 (university), M8 Jan 8 (journal + arXiv).
- Human tasks added: supervisor co-authorship and venue preference (Dec 9), venue pick (Dec 10), arXiv account (Dec 22), author approval, cover letter and submission (Jan).
- AI policy: IEEE, Elsevier and Frontiers forbid AI authorship and require disclosure of AI-assisted writing. Check the chosen venue's exact policy.

### Dec 9 tasks done early (Claude, 2026-12-08)

- Environment: `imagehash` 4.3.2 installed. RTX 3050 6 GB, PyTorch 2.14 + CUDA working; TensorFlow, timm and Kaggle CLI not installed (not needed if PyTorch is chosen).
- Search log + forward-citation check: `references/search_log_2026-12-08.md`. 15 OpenAlex queries; Haikal (26 citing works) and Abiyyu (6) forward citations. No controlled augmentation × training-data-amount study was found; the scoped novelty claim holds. Google Scholar blocked automated access: repeat the key queries by hand before submission. New related papers: Ramadan 2024 (wheat, IEEE Access), an EfficientNetV2B3 rice augmentation study (2025), and Villamar-Barros 2026 (maize, AgriEngineering), a five-seed multi-source benchmark with external cohorts, methodologically very close to ours.
- Dataset candidates: `references/dataset_candidates.md`. Six Mendeley datasets, all CC BY 4.0 (checked via the Mendeley API). Proposed second dataset: RiceLeafDiseaseBD (9,769 field images, collected 2025). Proposed external test: field images from RiceLeafBD + RiceLeafDisease-BD5 + Dhan-Shomadhan, covering all 6 classes. Concern: the Kaggle primary dataset has an unknown licence and was "collected via the internet", so a perceptual-hash overlap check against each candidate is required before calling any of them independent.
- Venue shortlist: `paper/venue_shortlist.md`, fees and speeds from publisher pages. Recommendation: Computers and Electronics in Agriculture via the no-fee subscription route; then Smart Agricultural Technology; IEEE Access (USD 2,160, binary review) if IEEE is preferred; AgriEngineering (CHF 1,800) as the cheaper open-access option.
- Decision sheet: `configs/protocol_decisions.md`, recommendations for D1–D9 (including two new items: per-seed nested subsets and evaluation resizing) and additions A1–A4, A11, A12. Main proposed changes from spec v0.3: PyTorch instead of Keras; two-stage fine-tuning (1e-3 head, then 1e-4 for the last ~30% of blocks, up to 60 epochs, patience 10); group-aware split for near-duplicates; policy arm gets the same flips as basic; H1 non-inferiority margin of 2 macro-F1 points.
- Still to do: data audit and overlap check (waiting on downloads). Decisions are due Thu Dec 10.

### Downloads done (2026-12-08, evening)

- All datasets are in `data/raw/`; details in `data/raw/DOWNLOADS.md`. Kaggle primary: 2,628 images (6 × 438), downloaded with `kagglehub` without a login. Mendeley: RiceLeafDiseaseBD (9,769), RiceLeafBD (1,560), RiceLeafDisease-BD5 (3,150), Dhan-Shomadhan (1,106). Every Mendeley archive matched its published SHA-256 hash.
- RiceLeafDiseaseBD passes the single-label check (no image has boxes of two classes), so it stays the proposed second dataset.
- Count mismatches to resolve in the audit: BD5 has 3,150 images but its page says 2,545; RiceLeafBD has 5 more BLB images than its page states.
- Haikal et al. 2024: SSRN preprint (24 pp.) saved as `top5_papers_lit_review/2_...pdf`; all 5 top papers are now present. Cite the published Crop Protection version.
- ORCID iD recorded in `paper/author_details.md` (no affiliation on the profile yet).
- Next (Claude): data audit and cross-dataset pHash overlap check.

### Data audit (2026-12-09)

- Full report: `logs/data_audit_2026-12-09.md`; code `src/audit/`; outputs `results/audit/`, figures `figures/audit/`.
- **Kaggle primary dataset: 47% copies.** About 1,382 distinct photos out of 2,628, mostly flipped or rotated copies used to pad every class to 438 (Leaf scald has only ~148 distinct photos). Kaggle's own validation folder has copies of 64% of its images in train. A random 80/10/10 split (the Abiyyu & Rahardi protocol) puts a copy of ~65% of test images into training, so their 95.8% is likely inflated.
- No overlap between Kaggle and any Mendeley dataset (every hash match inspected was false). All 18,213 files decode.
- pHash calibration by eye: d=0 always true, d=2 mostly, d=4 mixed, d=6 mostly false; all cross-class matches false. Rule adopted: link pairs within a class only, d≤2 for counting, d≤4 for split groups (linking at d≤6 chained 909 Kaggle images into one group).
- RiceLeafBD provenance problem: its BLB and BS images look downloaded from Facebook (file names, no EXIF), while Healthy images are camera photos, so source and class are confounded. Proposed: use it for Healthy only and add Sethy 2020 for BLB/BS.
- New decisions added to the sheet: D10 deduplicate Kaggle, D11 per-seed 70/15/15 group splits, D12 EXIF orientation, D13 external-test composition, D14 optional leaky-protocol replication (10 runs). For the user on Thu Dec 10.

### Sethy 2020 added (2026-12-09)

- Downloaded Sethy et al. 2020 (Mendeley 10.17632/fwcj7stb8r.2, CC BY 4.0, 179 MB, SHA-256 matches) into `data/raw/sethy2020/`, at the user's request, for decision D13.
- 5,932 files but only ~366 distinct photos: the rest are augmented copies (verified by eye; file-name numbers are not photo IDs).
- One genuine overlap: Kaggle `brown_spot (328).jpg` is a Sethy photo, which confirms the Kaggle set includes web-collected images. That group is excluded from the external test.
- External test under D13: 2,401 distinct photos, all 6 classes, 5 sources (BLB 75, BS 149, H 970, LB 735, LS 74, NBS 398).

### Title option (2026-12-10)

- The author liked a candidate title: "How Much Does Data Augmentation Help with Limited Data? A Controlled Comparison of Basic, Policy-Based and Mixed-Sample Augmentation for Rice Leaf Disease Classification". Saved as the preferred option in the spec and decision sheet; not adopted until checked with the supervisor and the final results (decide by Dec 19).

### Draft splits (2026-12-10)

- Wrote `src/data/splits.py`: group-aware, class-stratified splits from the audit outputs (split unit = same-class pHash<=4 group), nested class-stratified training fractions per seed, and the D13 external test. Each output CSV has a JSON summary with counts and the SHA-256 of the audit files it was built from.
- Drafts under the recommended D10/D11 settings (deduplicated Kaggle, 70/15/15, a new split per seed 42/123/456/789/2026): 1,382 photos; about 965 train / 208 val / 210 test per seed; ~99 training images at 10%. External test: 2,401 (same as the audit).
- `tests/test_splits.py` (9 tests, all pass): counts match the audit; no group or same-class near-copy (d<=4) crosses splits; split sizes near the ratios; fractions nested and stratified; deterministic per seed; fixed-split mode keeps one test set; external set disjoint from Kaggle (bytes and d<=6) and follows the D13 rules; cross-class identical files excluded.
- Drafts only: regenerate into `data/splits/` once the D10/D11 decisions are made (the script takes the ratios, dedup and per-seed choices as options).

### Protocol decisions made (2026-12-10)

- The author decided every item on `configs/protocol_decisions.md` in a multiple-choice session, all as recommended: D1–D14, A1 (5 seeds), A3 (corruptions), A4 (calibration with temperature scaling), A11 (RiceLeafDiseaseBD), A12 (EfficientNet-B0), D14 (10 leaky-protocol runs). Run budget: 250 runs.
- Venue deferred: the author and supervisor will choose it after all experiments, based on the outcome. The draft is written venue-neutral until then.
- Final splits written to `data/splits/`: `kaggle/` (1,382 photos, ~965/208/210 per seed), `riceleafdiseasebd/` (9,161 photos), `kaggle_leaky_d14/` (2,628 files, 2,100/264/264, the prior paper's protocol), `external/` (2,401). Added a `--leaky` option for D14. 11 tests pass.

### Spec v1.0 LOCKED (2026-12-10) - milestone M1

- Wrote `configs/research_spec.md` v1.0 from the decisions; v0.3 archived in `configs/archive/`. It fixes exact pipelines, models and weights, schedule, splits, run plan (250 runs), metrics, corruption severities, analysis plan and the H1/H2 tests, before any training.
- Settings fixed while writing (not open choices in the sheet): MobileNetV3 weights IMAGENET1K_V2; unfrozen modules `features[11:]` (MobileNetV3) and `features[6:]` (EfficientNet-B0); run-order shuffle seed 20261210; corruption severities; inference timing at batch 1, fp32.
- Noted: "last ~30% of blocks" unfreezes 94% (MobileNetV3) and 79% (EfficientNet-B0) of backbone parameters, because the late blocks are widest. Kept as decided; stated in the spec.
- Corrected the A3 note: the AutoAugment ImageNet policy has no brightness operation, so brightness corruption is "seen" only for basic and mixed-sample.

### Training code written (2026-12-10, evening)

- `src/data/cache.py`: every image decoded once (EXIF orientation applied), resized whole to 256x256 and checked against its audit SHA-256. Caches: Kaggle 2,628, external 2,401, RiceLeafDiseaseBD 9,161 (`data/processed/cache/`, 2.8 GB).
- `src/data/pipelines.py` (4 arms + evaluation transform), `src/models.py` (both models, two-stage freezing, BatchNorm frozen), `src/metrics.py` (macro-F1, AUC, per-class F1, ECE/NLL/Brier, temperature scaling, corruptions), `src/train.py` (one run: training with fp16, early stopping, best-val-loss checkpoint, wall-clock and NVML energy, inference time, test/external/corruption evaluation, config snapshot with code hash), `src/run_plan.py` (250-run plan, fixed order, runner that retries a failed run with the same seed and logs it).
- Pilot splits for seed 7 created (`data/splits/pilot/`); pilot and smoke runs never evaluate test, external or corruption data. The test/external/corruption code was checked with an untrained model on validation images only.
- Tests: 30 pass (11 splits, 19 pipeline). Smoke runs (1+1 epochs) pass for MobileNetV3/mixed/Kaggle, EfficientNet-B0/policy/Kaggle, MobileNetV3/basic/RiceLeafDiseaseBD.
- Spec 1.0.1: run order puts the 64 cuttable runs last (before any run).
- Rough timing from the smoke runs: ~2-3 s per epoch on Kaggle at 100%, ~10x that on RiceLeafDiseaseBD at 100%. The pilot measures it properly.

### Biology-check figures, analysis script, paper skeleton (2026-12-10, late)

- `figures/augmentation/aug_examples_{kaggle,riceleafdiseasebd}.png` (`src/figures/augmentation_examples.py`): one random training leaf per class under each arm. Observations in `logs/biology_check_2026-12-10.md`: basic keeps lesions everywhere; AutoAugment's ImageNet policy often inverts or solarizes colours; CutMix can paste over the lesion. Awaiting the author's sign-off.
- `src/analysis/analyze.py`: the pre-registered analysis (16 paired contrasts with t-intervals, d_z, Holm; two-level bootstrap; H1 non-inferiority with δ = 2 and cost; H2; exchange rate; secondary tables; D14; completeness vs the run plan). Written before any result; tested on synthetic data with a known effect (`tests/test_analysis.py`). 34 tests pass in total.
- `paper/draft/manuscript.md`: venue-neutral skeleton. Methods and data-audit sections drafted from spec v1.0; results are placeholders; list of references to add to the .bib.
- Pilot so far (seed 7): Kaggle runs take 22-124 s of training; an identical rerun reproduced the same epochs and validation macro-F1; RiceLeafDiseaseBD at 100% takes ~15 s per epoch.

### Pilot finished (2026-12-10 22:31)

- 9/9 runs, no failures, all stopped early (16-38 epochs). Identical reruns are bit-exact (same logits). Worker count fixed at 2 (fastest; GPU-bound). Estimated total for 250 runs: ~13-15 h, no cut needed. Details: `logs/pilot_2026-12-10.md`.

### Biology check signed off (2026-12-10)

- The author kept all four augmentation arms as locked. Spec §5.5 records it; the colour changes (AutoAugment) and lesion covering (CutMix) will be reported with the example figures.

### Pre-registration tag and main runs started (2026-12-10 22:45)

- Commit 08a89ac tagged `prereg-v1.0` (protocol v1.0 locked; no test, external or corruption result existed). Copyrighted PDFs, Office lock files and smoke outputs added to .gitignore.
- Started the 250-run plan in the background (`python -I src/run_plan.py run --limit 250`, log `logs/main_runs.log`). Run 1 (main, mnv3 mixed 25% seed 42) finished in 57 s with all outputs present (test, external by source, 12 corruption cells, checkpoint, 2 workers, correct split file).

### Correction (2026-12-10)

- The external test set comes from **4** sources (Sethy, Dhan-Shomadhan, RiceLeafBD, BD5), not 5 as written in earlier entries, the audit log, the decision sheet, spec §3.3 and the draft. Corrected in all of them (spec erratum 1.0.2). Images, rules and the 2,401 count are unchanged.

### Result figure scripts (2026-12-10, night)

- `src/figures/results_figures.py`: figures 1-7 (macro-F1 vs training fraction, per-class F1 change, cost, confusion, reliability, corruption, external by source). Written before any result and drawn only on synthetic data (`src/analysis/synthetic.py`); the titles carry "SYNTHETIC DATA" whenever the SYNTHETIC marker file is present. Fixed overlaps found by eye (legends, end labels, tick labels). `tests/test_figures.py` added; 35 tests pass.
- `src/figures/gradcam.py`: figure 8 (Grad-CAM, one random test leaf per class, seed-42 split, 100% checkpoints, single-hue blue overlay). `--code-check` draws it from the pilot validation images with the ImageNet backbone and a seeded random head, writes to `figures/_synthetic_test/`, and printed "maps with signal: 24 of 24". The real figure needs the main checkpoints.
- Figures are saved as PNG (250 dpi) + SVG: PDF export is blocked on this laptop by Windows Application Control (fontTools DLL). SVG converts to PDF at submission time if a venue asks for it.
- Main runs at this point: 17/250 done, no retries.

### References added (2026-12-10, night)

- 18 entries added to `references/research_project.bib` (30 in total): the 15 listed in the draft (Sethy as paper + dataset) plus Savary et al. 2019 (rice yield losses) and Barz & Denzler 2020 (CIFAR near-duplicates) for two placeholders that had no source.
- Checked against primary records: journal DOIs on Crossref, Mendeley datasets on DataCite, preprints on arXiv, ICML pages on PMLR, the ICLR venue from the arXiv comment, the NeurIPS venue from Semantic Scholar. DBLP and JSTOR answered with bot checks and were not used.
- Not checked online (marked AUTHOR CHECK in the .bib): the Kaggle uploader's full display name, and Holm 1979 (standard citation, no DOI).
- All `[CITE]` placeholders in `paper/draft/manuscript.md` now hold Pandoc `[@key]` citations; every cited key exists in the .bib.

### One-command results pipeline (2026-12-10, late night)

- `tools/make_results.py`: preflight → pre-registered analysis → figures 1-7 → Grad-CAM → MANIFEST.md (git commit, timings, SHA-256 of each output). On synthetic data the whole thing takes ~40 s with B = 10,000.
- Preflight checks every planned run: present, config matches the plan, all sections (12 corruption cells, 4 external sources), finite logits, checkpoint, split file hash unchanged, single GPU and software version set. It refuses to run the analysis on real results unless all 250 runs are present; the only allowed gap is the pre-registered cut (cuttable runs, `--accept-cut`). Tested in `tests/test_make_results.py`.
- Found while building it: each run's `code_sha256` fingerprints all of `src/`, so adding figure scripts during the runs gives 5 distinct values so far. The training code itself (`train.py`, `models.py`, `metrics.py`, `data/`, `run_plan.py`) is byte-identical to `prereg-v1.0`; the preflight checks this against the tag and reports it. The pipeline lives in `tools/` so it doesn't change the fingerprint again; no more files go into `src/` until the runs finish.
- Run on the real (incomplete) results it stopped at the preflight as intended: 27/250 present, nothing analysed.

### README and requirements (2026-12-11, ~00:30)

- README rewritten for the locked design (it still described the 48-run v0.3 plan): design and blocks, hypotheses, datasets with licences, step-by-step reproduction, results pipeline, integrity notes. `requirements.txt` pins the versions every run recorded.
- Checked: all 16 split files rebuild byte-identically with the README's commands; CLI flags, links and paths match the code.
- Found: 10 committed figures contain thumbnails of Kaggle images (audit comparison sheets with `kaggle`, `aug_examples_kaggle.png`), in history since 08a89ac. No remote exists, so nothing has been published. Listed under "Before a public release" in the README; how to leave them out is the author's decision.

### Introduction and related work drafted (2026-12-11, ~01:00)

- `paper/draft/manuscript.md` §1 and §2 are now prose (about 815 words each), marked as drafts for the author to rewrite. No result of this study is used.
- Each claim was checked before writing: Ravindran, Geiping, Abiyyu, Huang, Gheorghiu and AutoAugment against the full-text extracts; Balestriero (arXiv), Villamar-Barros and Barz & Denzler (Crossref) and Savary (Nature page) against their abstracts; Haikal against the abstract as recorded in the literature review (no public abstract record). Audit numbers from `logs/data_audit_2026-12-09.md`; training sizes from the seed-42 split summary.
- Corrections found on the way: the outline listed Cao et al. 2023 as a rice study (it is a general mixed-sample survey; moved to the surveys); the .bib note for Gheorghiu et al. described MixUp/CutMix comparisons that the paper does not report (note corrected). A sentence claiming advanced augmentation costs more to train was removed: no checked source supports it, and the study measures it.
- Savary et al. cover pathogens *and pests*; the text says so.

### Methods section checked against spec and code (2026-12-11, ~01:30)

Every setting in manuscript §3 was compared with spec v1.0 and with the code that ran (`pipelines.py`, `models.py`, `train.py`, `metrics.py`, `splits.py`, `analyze.py`). The code matches the spec everywhere checked; the draft had gaps, now fixed (18 edits):
- Missing from the draft: the external-test rule that drops any group within pHash 6 of a Kaggle image (104 files); the exchange-rate analysis; 9,161 distinct images used from RiceLeafDiseaseBD; bootstrap details (10,000, percentile); unadjusted p alongside Holm; 4 df; dropout kept; checkpoint over both stages; patience counted on stage-2 epochs; seeding and determinism settings; corruption levels; inference-time protocol.
- Imprecise: "last 30% of blocks" (now 6 of 17 modules for MobileNetV3-Large, 3 of 9 for EfficientNet-B0; parameter shares 93.5% and 78.7% recomputed from the models); RiceLeafBD contributes healthy *camera* images only.
- Placeholders filled (not test results): biology-check outcome (spec §5.5); pilot rerun result (bit-exact).
- Points a reader would miss, now stated: (1) training time and energy run from the first training batch to the end of stage 2 and include the per-epoch validation pass (spec §10 definition); (2) "seen" brightness corruptions (×1.4-2.2) all lie beyond the training colour jitter (×0.8-1.2): the type is seen, the levels are not; (3) results depend on the DataLoader worker count (pilot: 20/21/28 epochs at 2/4/6 workers for one config), which is why it is fixed at 2; (4) the pilot's bit-exact rerun used 4 workers, not the 2 used in the main runs. The planned from-scratch rerun of one main condition (ROADMAP Dec 21) should be done at 2 workers to confirm reproducibility for the setting actually used.
- Exchange rate reports "≤10%" when none at 10% already matches an arm (spec only names "not reached"); the draft describes both. Descriptive analysis; no change to the code.

### Manuscript number filler (2026-12-11, ~02:00)

- `tools/fill_results.py`: fills `{{...}}` tokens in `paper/draft/manuscript.md` from `results/analysis/` into `manuscript_filled.md` (the draft keeps its tokens). Single values with formats, `ci:` macros ("+x.x points (95% CI a to b)"), and generated tables (summary, contrasts, H1, H2, exchange rate, D14). Stops if any token has no value; refuses to run without the MANIFEST.md that make_results writes after a passing preflight; output from synthetic results gets a SYNTHETIC banner and can never be written into `paper/`. Typographic minus signs for negative numbers. Now the last step of `tools/make_results.py`.
- Manuscript §4 rewritten around 29 tokens with neutral placeholder sentences ("was", not "improved"); interpretation is left to the author after the results session. The 3 remaining `[RESULT]` markers are in the abstract and conclusion, which the author writes.
- `make_results.py --synthetic` now adds synthetic D14 runs (built in tools/, not src/, so the run fingerprint is untouched), giving 250 synthetic runs, the same shape as the real plan. Full synthetic pipeline: preflight, analysis, figures and filling all pass.
- Tests: `tests/test_fill_results.py` (exact values, minus signs, unknown keys and empty tables fail, source untouched, synthetic guard, manifest guard). 38 tests pass.

## 2026-12-11 08:40: run plan paused for travel

Stopped the run plan on purpose at 173/250 so the laptop could sleep unplugged while being carried. Nothing failed. The run in progress, a11 `mnv3_munna_mixed_f100_s123` (attempt 1, 174th in the order), had written only its config; it has no metrics.json, so the runner counts it as not done and will train it again from the start with the same seed when it restarts. No run spans the sleep, so no timing or energy value includes it. The restart appends to `logs/main_runs.log` instead of overwriting it.

## 2026-12-11 11:35: power loss and sleep during runs 193-194

The charger lost power at 10:58 (loose plug or power cut). On battery the idle sleep timer is 5 minutes (only the plugged-in settings were changed for the runs), so the laptop slept from 11:01 to 11:30 and woke when power returned and the lid was opened. The runner survived and carried on; nothing crashed.

Affected runs, found by checking every finished run's window against the power events since the first run (22:44 on Dec 10; no earlier battery period overlaps any run) and every epoch time against its run's median:
- a11 `mnv3_munna_none_f100_s789` (194th): epoch 8 logged 1,723 s against a median of 9 s, because the clock counted the sleep. Training time and energy are wrong.
- a12 `effb0_kaggle_none_f100_s789` (193rd): its last minute, including evaluation and the inference-time measurement, ran on battery, where the GPU may be throttled.

Plan: after run 250, move both runs' outputs (results, experiment folder, checkpoint) to an archive folder, not delete them, and train both again with the same seed and settings. Their accuracy metrics should come out identical (identical reruns are bit-exact); check by comparing the SHA-256 of the logits files, without reading any values. Report the reruns' time and energy, and record this as a deviation in spec §16.

## 2026-12-11 13:05: Kaggle uploader checked

Kaggle page for `dedeikhsandwisaputra/rice-leafs-disease-dataset`: owner and only collaborator Dede Ikhsan Dwi Saputra; version 1, last updated 9 June 2022 (the page's hover date); licence Unknown; no author list, DOI or suggested citation. BibTeX entry updated (author, year 2022). The page says 2,627 images; our download has 2,628 readable .jpg files (6 × 438, SHA-256 checked), the same count Abiyyu & Rahardi report, so the page's figure is Kaggle's own count. No change to the data.

## 2026-12-11 12:35: run plan paused again for travel

Stopped on purpose at 213/250 before the laptop was unplugged. The run in progress, a11 `mnv3_munna_mixed_f050_s789` (214th), had written only its config, so it will be trained again from the start with the same seed on restart. No run spans the sleep. The watcher and the lid-restore helper were stopped too and will be restarted with the runner; the lid setting (plugged in: Do nothing) is unchanged.

## 2026-12-11 15:36: all 250 runs done; runs 193 and 194 rerun

- Run 250 finished at 15:27. The lid helper restored the plugged-in lid-close action to Sleep at 15:28 (checked with `powercfg /qh`: AC 1). No failed attempts (`logs/run_failures.csv` was never created). Charger connected from 12:45 to the end, no sleep, and no new epoch-time outliers.
- Runs 193 and 194 (affected by the 10:58 power cut) were archived and retrained with the same seed. Logits are byte-identical to the originals; only training time, energy and inference time changed (run 194's energy went from 187.2 Wh to 2.27 Wh). Recorded as deviation D-1 in `logs/deviations.md`.
- Still to do: decide whether to restore plugged-in sleep and hibernate timeouts (author's choice), then run `tools/make_results.py`.

## 2026-12-11 15:38: results pipeline run

- `python -I tools/make_results.py`: preflight PASS (250/250 present and complete, none broken or unplanned). Analysis, figures 1–8 and `paper/draft/manuscript_filled.md` written (29 tokens filled; 3 free-text [RESULT] placeholders left for the author). Log: `logs/make_results_2026-12-11.log`.
- Outcome as pre-registered: H1 not supported at 10/25/50% (basic not shown non-inferior to mixed; vs policy only at 50%; basic not cheaper than policy at 25/50%). H2 not supported: policy − mixed is negative at 10% (−3.59, CI −9.56 to 2.39) and at every fraction. Only Holm-significant primary contrast: mixed − basic at 25% (+1.99, p_Holm 0.046).
- Reporting note: the H1 "Cheaper" flag compares median times and energies, as spec §12 says, while "Time ratio" is the median of per-seed ratios. They can disagree (10%, basic vs policy: medians 34.6 s vs 36.3 s, but the median per-seed ratio is 1.11). Explain this in the paper.
- External macro-F1 is 0.25–0.33 for every arm (all 6 classes present in the 2,401 images), so the drop is real domain shift, not a missing-class artefact.

## 2026-12-11 16:30: Results and Discussion drafted

- `paper/draft/manuscript.md` v0.3: Section 4 (Results) written over the existing tokens and Section 5 (Discussion, 5.1–5.8) drafted; Limitations extended (five seeds, early-stopping epochs, unsearched AutoAugment policy, single-source external classes, implementation-dependent cost, D-1). Every number is a token; 144 tokens fill.
- `tools/fill_results.py`: new keys `run.*` (per-cell mean, median and SD from all_runs.csv), `vsnone.*` (points versus none), `ext.*` (external accuracy and macro-F1 by source, per-class external F1) and `extconf.*` (external confusion shares). Tests: 38 passed.
- §3.5: the D-1 reruns (2 workers, from scratch) reproduced their logits byte for byte, which covers the planned check that reruns with 2 workers are exact. A separate rerun of a main condition is now optional.
- Found while writing: on the external set, narrow brown spot (BD5 only) and leaf scald (Dhan-Shomadhan only) are almost never recognised (F1 ≤ 7% for every arm); mixed predicts 68.5% of external narrow brown spot images as leaf blast. Class and source are confounded there.

## 2026-12-11 16:45: abstract drafted

- Abstract (about 255 words) and keywords written in `paper/draft/manuscript.md`, with every number as a token (151 tokens fill). The only `[RESULT` string left is the one in the conventions line, which explains the marker.

## 2026-12-11 16:55: exploratory extension started; sensitivity analysis; CC BY figures

- Author asked to address four weaknesses (5 seeds, small dataset, one main model, Kaggle licence).
- Plan written and committed before any extension run: `configs/extension_ten_seeds.md` (commit c338b08). Seeds 101, 202, 303, 404, 505; main block only; 80 runs; exploratory; pre-registered verdicts stay final; no further seeds after seeing results. New split files only (seed 42 regenerated byte-identical, so each seed's split is independent).
- `tools/run_extension.py` runs the unchanged `src/train.py` with its seed check widened, moves outputs to `results/extension_ten_seeds/`. Started 16:46; log `logs/extension_runs.log`. Keep-awake held by the app; lid must stay open (lid-close is Sleep again).
- `tools/analyze_extension.py --check` reproduced the registered main contrasts exactly (registered runs only). It ran for about 20 s of CPU at 16:51 while extension run `mnv3_kaggle_none_f025_s101` was training; that run's time may be very slightly inflated.
- `tools/sensitivity.py` -> `results/exploratory/sensitivity.csv`: at 10% the minimum detectable difference is 5.2–9.5 points with 5 seeds and 3.1–5.6 with 10; the H1 non-inferiority test cannot reach 80% power at 10% even with 10 seeds.
- Figures: the augmentation-example figure in the paper now uses RiceLeafDiseaseBD (CC BY 4.0); `tools/gradcam_cc.py` will make a CC BY Grad-CAM figure after the extension (run later so it does not compete with extension timing).
- Kaggle licence request: the author posted it in the dataset's Discussion tab on 2026-12-11 (draft file deleted). Waiting for a reply.

## 2026-12-11 17:40: figures and tables numbered; Conclusion; reviewer prep

- Manuscript: every figure and table numbered with captions (6 main figures, 4 supplementary; 7 main tables, 4 supplementary); a Figure captions section with file paths and CC BY credits; Section 7 Conclusion drafted (Declarations is now Section 8).
- Found and fixed while doing this: the D14 comparison also trains on more files (2,100, many copies, vs about 965 distinct) and tests on different images, so its "inflation" is the effect of the whole protocol. Caveat added to 4.1, 5.6 and Limitations. Also added a limitation on background software adding timing noise.
- The primary dataset was never cited in the text; added [@saputra_kaggle_riceleafs] in 3.1. All other cited keys exist in the bib.
- `paper/draft/reviewer_objections.md`: 14 likely objections with answers and evidence locations.
- Figure 1: working note cropped off the checked image (no regeneration, so the images are exactly those the author checked): figures/augmentation/aug_examples_riceleafdiseasebd_paper.png. Author kit written: paper/draft/author_kit.md (message to professor, Google Scholar searches to repeat, cover letter template).
- Repeat literature search (Google Scholar blocked again; OpenAlex, forward citations, Exa): novelty claim holds. Added Bahri et al. 2025 (CutMix/MixUp lowered accuracy for tomato) to 5.2 and the bib (bahri2025cutmix; first author's family name to be checked). Search log updated.
- Manifests renamed so the two can't be confused: results/analysis/MANIFEST_REAL_RESULTS.md (real, title says REAL) and results/_synthetic_pipeline/analysis/MANIFEST_SYNTHETIC_CODE_TEST.md (code test, title says NOT RESULTS). make_results.py writes these names from now on and deletes any other manifest in the folder; fill_results.py reads them.

### 2026-12-11 18:45 — presentation deck and practice questions

- Extension runner had stopped at 48/80 when the previous session ended; restarted about 18:30 (the cut-off run mnv3_kaggle_policy_f025_s505 parked in results/extension_ten_seeds/_failed/ and redone). Marker in logs/extension_runs.log.
- Presentation: paper/presentation/rice_augmentation_talk.pptx (12 slides, native PowerPoint charts, speaker notes), built by paper/presentation/build_deck.js from the numbers in manuscript_filled.md. Only CC BY images (Figure 1, RiceLeafDiseaseBD); no Kaggle image. Title slide and repository link are left in [brackets] for the author.
- Timing note: the deck was built and rendered with PowerPoint for checking between about 18:30 and 18:45, during extension runs 49 to 58; this adds a little CPU load to those runs' wall-clock times. Exploratory runs only, and cost is summarised with medians.
- Practice questions: paper/draft/practice_questions.md (17 questions with short answers; complements reviewer_objections.md).

### 2026-12-11 — code licence

- Author chose the MIT License for the code; author name given as Keshab Upadhyay. Added LICENSE (copyright (c) 2026 Keshab Upadhyay); README now has a Licence section saying MIT covers the project's own code only, not dataset images, trained model files or the manuscript text. Code availability statement, Authors line, author_details.md, cover letter template and title slide updated with the name. Licence for released results and split files still open (CC BY 4.0 suggested).
- Affiliation given: Sunway College Kathmandu, in partnership with Birmingham City University (UK). Added to the Authors line, author_details.md, cover letter template and title slide; department/programme and BCU's preferred wording to be checked with the supervisor.
- Note: rendering the deck for checking (PowerPoint automation, 19:09) closed a PowerPoint window the author had open with the deck; the saved file was unchanged (last written 18:54 by the build). The render helper now refuses to run while PowerPoint is open.
- Author details: email keshabupadhayaya5@gmail.com (paper and cover letter); surname spelling confirmed as "Upadhyay"; no funding; no competing interests; sole author in the CRediT statement until the supervisor answers about co-authorship.
- Programme: BSc (Hons) Computer Science with Artificial Intelligence, first year; added to author_details.md. Extension runner had stopped again at 70/80 when the previous session ended; restarted 19:19.
- 19:30 Author clarified the paper is for public release (journal and preprint), not a module submission. GitHub account CodeToAI-Studio; suggested repository https://github.com/CodeToAI-Studio/rice-leaf-augmentation (not created yet) added to the availability statements, cover letter template, title deck and README. Email may appear publicly: CITATION.cff added. Acknowledgements drafted (supervisor name to fill; college; dataset creators; open-source developers). Suggested wording for the author's own role added to the AI use statement, flagged to keep only what is true. Deck rendered with PowerPoint for checking during the extension runs (brief CPU load).

### 2026-12-11 19:45 — ten-seed extension finished; Grad-CAM

- Extension: 80/80 runs done, no failures (two partial runs from the two runner stops are parked in results/extension_ten_seeds/_failed/ and were redone from scratch). Analysis: python -I tools/analyze_extension.py -> results/extension_ten_seeds/analysis/ (160 main-block runs).
- Ten-seed results written into 4.9 with Supplementary Tables S5 and S6 (exploratory). Mixed still highest at every fraction (85.6% at 10%, 97.2% at 100%). Holm-significant over ten seeds: basic − none at 25%, mixed − basic at 25%, policy − mixed at 100%. Policy − mixed negative at every fraction. H1 still fails everywhere; basic is no longer non-inferior to policy at 50% (lower bound −2.1, vs −1.3 with five seeds). Pre-registered verdicts unchanged.
- Grad-CAM on CC BY images: python -I tools/gradcam_cc.py -> figures/results/fig8_gradcam_riceleafdiseasebd.{png,svg} (24/24 maps with signal), checked by eye; paragraph written in 4.8 (Supplementary Figure S4).
- make_results.py --synthetic failed at the manuscript step because synthetic results have no exploratory analyses; fill_results.py now writes "[exploratory: not in the code test]" for sens/x10 tokens in synthetic mode only (real mode still fails on any missing token); new test added. Synthetic run passes and writes MANIFEST_SYNTHETIC_CODE_TEST.md; the real manifest is untouched. pytest: 39 passed.
- Slide 11 updated with the ten-seed result.

### 2026-12-11 — pre-submission check (step A)

- Checked tokens, typed numbers, citations, cross-references, figure/table numbering, figure files and typography; report in paper/draft/presubmission_check.md. All passed. Fixed: -ise/-ize consistency (5 words), "first author" -> "author". Updated reviewer_objections.md (objections 1 and 12) and practice_questions.md (new question 17) with the ten-seed results. Open for the author: length (~8,700 words), abstract 264 words, "we" vs single author, 15 [AUTHOR] gaps, three bib checks, figure resolution, clean public release.

### 2026-12-11 — public release copy (step B)

- tools/make_release.py builds the public copy in ../rice-leaf-augmentation: clones the repository, keeps only allowed files in every commit (git filter-branch), keeps commit dates, messages and the prereg-v1.0 tag, purges removed data, adds PROVENANCE.md (removed files and the original-to-public commit map) and FIGURES.md, and checks the result. Nothing is pushed.
- First build failed its own check: the builder listed a private string literally. Moved the list to the gitignored .release_private_strings and amended the builder commit (0fbedcd -> 712ad91, never pushed) so the string is in no commit.
- Final build: 20 commits, 1,537 files, prereg-v1.0 = be17d04 (was 08a89ac). Checks passed: only allowed files in every commit, no removed image reachable, training code identical to the tag, no private strings. Independent check: no Kaggle image, paper/ or private notes in any commit. Full test suite in the public copy: 39 passed.
- Local Windows paths (user folder name) remain in four logs and the .bib note; left as they are.
- tools/make_results.py now skips the manuscript step when paper/draft/manuscript.md is absent (public copy before publication).
- Author chose CC BY 4.0 for the split files, audit outputs, run results, analysis outputs and project-made figures: LICENSE-DATA.md added (with the CC BY images inside some figures credited), README licence section and the data availability statement updated, builder allows LICENSE-DATA.md.

### 2026-12-11 — LaTeX, PDF and Word versions (step C, arXiv part)

- paper/latex/build_paper.py turns manuscript_filled.md into main.tex and supplement.tex (pandoc 3.8, natbib/plainnat), main.docx (pandoc citeproc, for comments) and, with --pdf, main.pdf, supplement.pdf and arxiv_source.zip (main.tex, main.bbl, supplement.tex, refs.bib, figures). Output in paper/latex/out/ (gitignored). Draft mode shows [AUTHOR] notes in red; --final refuses to build while any remain.
- Main figures are placed after the paragraph that first mentions them (order matches the paper's numbering); supplementary figures and tables go to the supplement, numbered S1...
- MiKTeX 25.12 installed (user scope, winget) after the author chose it; pdfLaTeX, the engine arXiv uses. Packages install on first use.
- Fixed during the build: affiliation line too wide for the title block; short table cells wrapping (natural widths for tables that fit, content-proportional widths and smaller type for wide ones); the reference list printed private note fields from the .bib (the PDF now uses a cleaned copy without note/file fields; the .bib itself is unchanged); BibTeX lowercasing AutoAugment, CutMix, mixup, CNNs in titles.
- Result: main.pdf 23 pages, supplement.pdf 6 pages, 31 references, no undefined citations or references; remaining overfull lines are under 7 pt (Table 5 header).
- 21:00 Public copy pushed to https://github.com/CodeToAI-Studio/Rice-Leaf-Augmentation (master, 21 commits, tag prereg-v1.0 at be17d04); the first repo the author created used SHA-256 and could not take the SHA-1 history, so it was recreated. [AUTHOR] notes filled from the author's answers: Prabigya Acharya (Undergraduate Research Coordinator, Sunway College Kathmandu) is second author, CRediT Supervision; Keshab Upadhyay is corresponding author; affiliation now names the Research & Incubation Center; checkpoints withheld (available on request); all four other AI tools confirmed used; no other acknowledgements; labelling-cost note dropped. Declarations changed to "the first author" or "the authors". Holm 1979 confirmed on OpenAlex; Bahri et al. kept in the publisher's name form. build_paper.py now writes one title-page block per author. Three notes remain: Zenodo DOI, the "revised in their own words" sentence (true only after the rewrite), and the venue's AI policy.
- 2026-12-12: Added `tools/leak_simulation.py` so the leakage figure can be rerun from the released `results/audit/dup_groups.csv` (the 2026-12-09 figure came from a one-off calculation that was not saved). Over 200 seeded splits, stratified 80/10/10: 64.8% of test images have a copy in training (range 54.5–72.7%); plain: 64.9% (55.9–72.6%). The paper now says "65% (range 55–73%)" instead of "56–72%", matching the script; the mean is unchanged. README step 3 lists the command.
- 2026-12-15/16: Duplicate-augmentation extension (`configs/extension_duplicates.md`, suggested by the supervisor; plan committed in 1350790 before any run, runner and split files in d4913de and methods text in e8502c4 while the runs were in progress). Reproducibility check passed first: seed 42 baseline retrained through the new runner gave byte-identical test logits. 95 runs, 21:59 on the 15th to 01:28 on the 16th, no failures or retries; every run's split hash and code hash match (code identical to the registered runs). The GPU ran 2–3 times slower per image for the first three runs than for the rest, so training times are not compared. Result: no condition changed test macro-F1 measurably (100% conditions −0.9 to +0.7 points; smallest Holm-adjusted p 0.205; all copies together 0.00, 95% CI −1.8 to 1.8); no dose trend; exact repeats did as well as flipped or rotated copies on test (+0.3, −0.2). External: rotated copies 3.8 points above repeats (descriptive). E1–E4: no measurable gain, E2–E4 not supported. Analysis output is byte-identical on rerun. Paper: Sections 3.8, 4.10, 5.8 (recommendations now 5.9), Supplementary Tables S7–S8, Figure S5; one sentence each in 5.6, limitations and the conclusion draft; abstract unchanged. `tools/fill_results.py` gained `dup.*` keys and `{{table:dup}}`, so no number in the new section is copied by hand. Supervisor summary: `paper/supervisor/duplicate_extension_results.{md,docx,pdf}`.
