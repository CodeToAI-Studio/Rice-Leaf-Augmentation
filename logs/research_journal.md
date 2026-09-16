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

- Exact fine-tuning strategy for MobileNetV3-Large (how many layers to unfreeze) — not specified in Day 1 spec; need to decide before coding and add to spec if it becomes a fixed rule.
- Whether ROC-AUC will use sklearn's `multi_class='ovr'` with macro average — need to confirm in evaluation code.
- GPU/device for inference-time benchmarking — must be consistent across all 36 runs.
- Class balance in RiceLeafDiseaseBD after 80/10/10 split — need to inspect once data is downloaded (Day 3+).

### Possible AI-agent errors

| Risk | Why it matters | Mitigation |
|------|----------------|------------|
| Leaking test images into training | Inflates all metrics | I will verify split indices are saved and disjoint before any training |
| Applying augmentation to val/test | Invalid comparison | Agent must read `research_spec.md` §5 and §10; I will spot-check dataloader code |
| Changing hyperparameters after poor results | Invalidates study | Spec is frozen; I reject any PR that modifies `research_spec.md` without my approval |
| Reporting only the best seed | Cherry-picking | Spec requires mean ± std across seeds 42, 123, 456 |
| Swapping model architecture | Different research question | Spec locks MobileNetV3-Large |
| Silent batch-size reduction | Changes effective learning dynamics | Spec says log OOM and stop, not silently change batch size |
| Using full dataset when 10% is specified | Wrong experimental cell | I will verify subsample counts match expected stratified fractions |

### What I will verify (human checkpoint)

- [ ] Split script produces exactly 80/10/10 stratified partitions with no overlap
- [ ] 10% subsample actually uses ~10% of train split per class (not 10% of whole dataset)
- [ ] Augmentation pipelines match spec definitions (none/basic/advanced)
- [ ] Test set is never augmented and is only evaluated once per run
- [ ] All three seeds produce logged outputs in `experiments/`
- [ ] Metrics match definitions: macro F1 (unweighted), ROC-AUC (ovr macro)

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
