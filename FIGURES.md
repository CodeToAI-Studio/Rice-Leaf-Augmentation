# Figures in the paper and their files

The figure files keep the names the scripts give them; this table maps them to the paper's numbering.

| Paper | File |
|---|---|
| Figure 1 | `figures/augmentation/aug_examples_riceleafdiseasebd_paper.png` (images: Munna et al., RiceLeafDiseaseBD, CC BY 4.0) |
| Figure 2 | `figures/results/fig1_macro_f1_vs_fraction.{png,svg}` |
| Figure 3 | `figures/results/fig3_cost.{png,svg}` |
| Figure 4 | `figures/results/fig2_per_class_f1_change.{png,svg}` |
| Figure 5 | `figures/results/fig6_corruption.{png,svg}` |
| Figure 6 | `figures/results/fig7_external.{png,svg}` |
| Supplementary Figure S1 | `figures/audit/class_counts.png` |
| Supplementary Figure S2 | `figures/results/fig4_confusion.{png,svg}` |
| Supplementary Figure S3 | `figures/results/fig5_reliability.{png,svg}` |
| Supplementary Figure S4 | `figures/results/fig8_gradcam_riceleafdiseasebd.{png,svg}` (images: Munna et al., RiceLeafDiseaseBD, CC BY 4.0) |
| Supplementary Figure S5 | `figures/results/fig9_duplicate_dose.{png,svg}` (exploratory duplicate extension) |

`tools/make_results.py` also writes `figures/results/fig8_gradcam.*` (the same maps on primary-dataset
images) from your own download; it is not distributed because that dataset's licence is not stated.
