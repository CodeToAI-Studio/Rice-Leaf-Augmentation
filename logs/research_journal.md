# Research Journal

---

## 2026-09-16 — Catch-up Day 1: Research Foundation

### Completed work

- [x] Answered all 9 research-understanding questions in `day1_research_understanding.md`
- [x] Created full project directory structure (`data/`, `src/`, `configs/`, etc.)
- [x] Wrote `README.md` with five-sentence research summary
- [x] Wrote frozen experiment specification in `configs/research_spec.md`
- [x] Documented hypothesis, metrics, and AI-agent integrity rules
- [x] Identified terms still needing deeper study

### What I learned

- The study is a **factorial experiment**: augmentation (3 levels) × training-data fraction (4 levels) × seeds (3) = 36 runs.
- **10/25/50/100%** refers to subsampling the **training split only**, after a fixed 80/10/10 stratified split — not the whole dataset.
- **RiceLeafDiseaseBD** is ideal because it matches the deployment scenario: smartphone photos, Bangladesh field conditions, expert-validated labels, six disease classes.
- **MobileNetV3-Large** balances accuracy and inference speed for mobile deployment — inference time is an explicit metric, not an afterthought.
- The **hypothesis** is scarcity-driven: augmentation helps most when data is limited (10–25%), and advanced > basic > none; gaps should shrink at 100%.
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

Rice farmers in Bangladesh need early, accurate disease detection from smartphone photos, but collecting large labeled datasets in the field is expensive and slow. This study asks whether data augmentation can compensate when only 10–100% of the available training data is labeled, using MobileNetV3-Large on the RiceLeafDiseaseBD dataset (6 classes, ~9,769 field images). We run a controlled 3×4 factorial experiment: three augmentation levels (none, basic, advanced) crossed with four training-data fractions (10%, 25%, 50%, 100%), with an 80/10/10 stratified split and three random seeds. Performance is measured by test-set accuracy, macro F1, ROC-AUC, and inference time — with no test-set augmentation and no changes to the experimental design after results are seen. The expected contribution is practical guidance on which augmentation strategy to use under real-world labeling constraints, supporting deployable disease-detection tools for resource-limited agricultural settings.

### 2-minute explanation practice (done in session)

**Problem → Gap → Experiment → Metrics → Contribution**

*Problem:* Rice leaf diseases reduce yields in Bangladesh; farmers need fast diagnosis from phone photos but cannot easily collect thousands of labeled images.

*Gap:* Prior work applies one augmentation recipe and reports one result — we do not know systematically which augmentation level works at which data budget.

*Experiment:* Train MobileNetV3-Large on RiceLeafDiseaseBD with three augmentation levels and four training-data sizes (10–100%), fixed 80/10/10 split, three seeds, 36 total runs.

*Metrics:* Test accuracy, macro F1, ROC-AUC, and inference time — chosen to capture overall performance, class balance, ranking quality, and deployability.

*Contribution:* Actionable guidance for building mobile disease classifiers when labeling is limited — which augmentation to use and when extra labeling stops mattering.

### Next task

**Day 2:** Find 2–3 recent research papers on rice leaf disease classification (preferably using transfer learning or data augmentation), save them in Zotero, and analyze their structure (abstract, methods, results, limitations).
