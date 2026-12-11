# Analysis report (generated)

Runs found: 160. Missing from the plan: 0. Not in the plan: 0.

## main: Primary contrasts (inferential, Holm over 16)

Differences in test macro-F1 points, paired by seed.

| Fraction | Contrast | Seeds | Mean | 95% CI low | 95% CI high | Boot low | Boot high | d_z | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.10 | basic - none | 10 | 2.38 | -0.72 | 5.49 | -0.69 | 5.22 | 0.55 | 0.1169 | 0.8180 |
| 0.10 | policy - basic | 10 | -2.74 | -5.71 | 0.24 | -5.48 | 0.17 | -0.66 | 0.0673 | 0.6054 |
| 0.10 | mixed - basic | 10 | 1.35 | -0.97 | 3.67 | -0.83 | 3.78 | 0.42 | 0.2212 | 1.0000 |
| 0.10 | policy - mixed | 10 | -4.09 | -6.62 | -1.55 | -6.70 | -1.60 | -1.15 | 0.0054 | 0.0697 |
| 0.25 | basic - none | 10 | 2.17 | 1.15 | 3.19 | 0.71 | 3.70 | 1.52 | 0.0010 | 0.0154 |
| 0.25 | policy - basic | 10 | 0.08 | -1.24 | 1.40 | -1.51 | 1.63 | 0.04 | 0.8943 | 1.0000 |
| 0.25 | mixed - basic | 10 | 1.85 | 0.85 | 2.86 | 0.57 | 3.17 | 1.32 | 0.0025 | 0.0343 |
| 0.25 | policy - mixed | 10 | -1.77 | -2.91 | -0.64 | -3.26 | -0.41 | -1.12 | 0.0063 | 0.0759 |
| 0.50 | basic - none | 10 | 0.70 | -0.66 | 2.05 | -0.79 | 2.25 | 0.37 | 0.2764 | 1.0000 |
| 0.50 | policy - basic | 10 | 0.31 | -1.50 | 2.11 | -1.50 | 2.10 | 0.12 | 0.7098 | 1.0000 |
| 0.50 | mixed - basic | 10 | 1.49 | -0.19 | 3.17 | -0.12 | 3.24 | 0.63 | 0.0765 | 0.6120 |
| 0.50 | policy - mixed | 10 | -1.18 | -2.42 | 0.06 | -2.60 | 0.16 | -0.68 | 0.0601 | 0.6007 |
| 1.00 | basic - none | 10 | 0.24 | -0.93 | 1.41 | -1.05 | 1.51 | 0.15 | 0.6518 | 1.0000 |
| 1.00 | policy - basic | 10 | -0.40 | -1.47 | 0.66 | -1.60 | 0.82 | -0.27 | 0.4153 | 1.0000 |
| 1.00 | mixed - basic | 10 | 1.17 | 0.26 | 2.09 | 0.19 | 2.22 | 0.91 | 0.0178 | 0.1956 |
| 1.00 | policy - mixed | 10 | -1.58 | -2.39 | -0.76 | -2.60 | -0.58 | -1.38 | 0.0018 | 0.0271 |

### main: H1 (non-inferiority, δ = 2 points; basic must also be cheaper)

| Fraction | basic−policy CI low | NI vs policy | Cheaper | Time ratio | basic−mixed CI low | NI vs mixed | Cheaper | Time ratio | H1 holds |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | -0.24 | True | no | 1.15 | -3.67 | False | yes | 0.71 | False |
| 0.25 | -1.40 | True | no | 1.40 | -2.86 | False | yes | 0.60 | False |
| 0.50 | -2.11 | False | no | 1.98 | -3.17 | False | yes | 0.53 | False |

### main: H2 (policy − mixed)

| Fraction | policy − mixed | CI low | CI high | Sign changes at |
|---|---|---|---|---|
| 0.10 | -4.09 | -6.62 | -1.55 | – |
| 0.25 | -1.77 | -2.91 | -0.64 | – |
| 0.50 | -1.18 | -2.42 | 0.06 | – |
| 1.00 | -1.58 | -2.39 | -0.76 | – |

### main: exchange rate

| Arm | Fraction | Arm macro-F1 | 'none' needs |
|---|---|---|---|
| basic | 0.10 | 0.84 | 14% |
| basic | 0.25 | 0.91 | 35% |
| basic | 0.50 | 0.94 | 59% |
| basic | 1.00 | 0.96 | not reached |
| policy | 0.10 | 0.82 | <=10% |
| policy | 0.25 | 0.91 | 36% |
| policy | 0.50 | 0.94 | 64% |
| policy | 1.00 | 0.96 | 96% |
| mixed | 0.10 | 0.86 | 17% |
| mixed | 0.25 | 0.93 | 47% |
| mixed | 0.50 | 0.95 | 85% |
| mixed | 1.00 | 0.97 | not reached |
