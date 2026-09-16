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
- [x] Documented hypothesis, metrics, and AI-agent integrity rules
- [x] Identified terms still needing deeper study
- [x] Locked official title and corrected dataset/hypothesis from full research brief

### What I learned

- The study is a **factorial experiment**: augmentation (3 levels) × training-data fraction (4 levels) × seeds (3) = 36 runs.
- **10/25/50/100%** refers to subsampling the **training split only**, after a fixed 80/10/10 stratified split — not the whole dataset.
- **Rice Leaf Disease (Kaggle)** is the primary dataset: small, balanced, agricultural, under-studied for this RQ.
- **MobileNetV3-Large** is the fixed model (~5.4M params, Colab Free compatible).
- The **hypothesis** is: basic ≥ advanced under limited data (10–50%), with lower computational cost.
- `research_spec.md` is the **contract** for any AI agent — it must not be changed to chase better numbers.

### What remains unclear

- Exact fine-tuning strategy for MobileNetV3-Large (how many layers to unfreeze) — not in the frozen spec yet; decide before coding and lock it if it becomes a fixed rule.
- Exact MixUp/CutMix/AutoAugment hyperparameters (α, policies) — need a fixed recipe before training starts.
- Whether ROC-AUC uses one-vs-rest macro average — confirm in evaluation code.
- Inference-time device must be identical across all 36 runs (Colab T4 class).
- Exact per-class counts after 80/10/10 on Rice Leaf Disease — inspect after download.

### Possible AI-agent errors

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

**Day 2:** Find 2–3 recent research papers on rice leaf disease classification (preferably using transfer learning or data augmentation), save them in Zotero, and analyze their structure (abstract, methods, results, limitations).
