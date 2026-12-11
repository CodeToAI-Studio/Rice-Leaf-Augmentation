# Analysis report (generated)

Runs found: 80. Missing from the plan: 0. Not in the plan: 0.

## main: Primary contrasts (inferential, Holm over 16)

Differences in test macro-F1 points, paired by seed.

| Fraction | Contrast | Seeds | Mean | 95% CI low | 95% CI high | Boot low | Boot high | d_z | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.10 | basic - none | 5 | 1.50 | -4.80 | 7.80 | -3.29 | 5.75 | 0.30 | 0.5455 | 1.0000 |
| 0.10 | policy - basic | 5 | -1.49 | -8.51 | 5.52 | -6.22 | 3.31 | -0.26 | 0.5863 | 1.0000 |
| 0.10 | mixed - basic | 5 | 2.10 | -1.77 | 5.96 | -0.67 | 5.32 | 0.67 | 0.2065 | 1.0000 |
| 0.10 | policy - mixed | 5 | -3.59 | -9.56 | 2.39 | -8.02 | 0.41 | -0.75 | 0.1706 | 1.0000 |
| 0.25 | basic - none | 5 | 2.60 | 0.53 | 4.67 | 0.55 | 4.84 | 1.56 | 0.0250 | 0.3750 |
| 0.25 | policy - basic | 5 | -0.10 | -2.24 | 2.03 | -2.27 | 2.01 | -0.06 | 0.9001 | 1.0000 |
| 0.25 | mixed - basic | 5 | 1.99 | 1.14 | 2.84 | 0.62 | 3.43 | 2.90 | 0.0029 | 0.0464 |
| 0.25 | policy - mixed | 5 | -2.09 | -4.53 | 0.34 | -4.36 | 0.01 | -1.07 | 0.0750 | 1.0000 |
| 0.50 | basic - none | 5 | 1.00 | -2.11 | 4.12 | -1.31 | 3.50 | 0.40 | 0.4221 | 1.0000 |
| 0.50 | policy - basic | 5 | 0.35 | -0.64 | 1.33 | -1.12 | 1.78 | 0.44 | 0.3858 | 1.0000 |
| 0.50 | mixed - basic | 5 | 0.80 | -1.88 | 3.49 | -1.29 | 2.96 | 0.37 | 0.4528 | 1.0000 |
| 0.50 | policy - mixed | 5 | -0.46 | -2.73 | 1.81 | -2.45 | 1.41 | -0.25 | 0.6054 | 1.0000 |
| 1.00 | basic - none | 5 | 0.54 | -1.65 | 2.73 | -1.33 | 2.47 | 0.31 | 0.5322 | 1.0000 |
| 1.00 | policy - basic | 5 | -0.18 | -2.27 | 1.91 | -1.78 | 1.74 | -0.11 | 0.8183 | 1.0000 |
| 1.00 | mixed - basic | 5 | 0.97 | -0.94 | 2.88 | -0.64 | 2.62 | 0.63 | 0.2320 | 1.0000 |
| 1.00 | policy - mixed | 5 | -1.15 | -2.47 | 0.16 | -2.60 | 0.28 | -1.09 | 0.0718 | 1.0000 |

### main: H1 (non-inferiority, δ = 2 points; basic must also be cheaper)

| Fraction | basic−policy CI low | NI vs policy | Cheaper | Time ratio | basic−mixed CI low | NI vs mixed | Cheaper | Time ratio | H1 holds |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | -5.52 | False | yes | 1.11 | -5.96 | False | yes | 0.51 | False |
| 0.25 | -2.03 | False | no | 1.36 | -2.84 | False | yes | 0.57 | False |
| 0.50 | -1.33 | True | no | 2.02 | -3.49 | False | yes | 0.51 | False |

### main: H2 (policy − mixed)

| Fraction | policy − mixed | CI low | CI high | Sign changes at |
|---|---|---|---|---|
| 0.10 | -3.59 | -9.56 | 2.39 | – |
| 0.25 | -2.09 | -4.53 | 0.34 | – |
| 0.50 | -0.46 | -2.73 | 1.81 | – |
| 1.00 | -1.15 | -2.47 | 0.16 | – |

### main: exchange rate

| Arm | Fraction | Arm macro-F1 | 'none' needs |
|---|---|---|---|
| basic | 0.10 | 0.84 | 13% |
| basic | 0.25 | 0.91 | 38% |
| basic | 0.50 | 0.94 | 65% |
| basic | 1.00 | 0.96 | not reached |
| policy | 0.10 | 0.82 | 10% |
| policy | 0.25 | 0.91 | 37% |
| policy | 0.50 | 0.94 | 72% |
| policy | 1.00 | 0.96 | not reached |
| mixed | 0.10 | 0.86 | 17% |
| mixed | 0.25 | 0.93 | 52% |
| mixed | 0.50 | 0.94 | 81% |
| mixed | 1.00 | 0.97 | not reached |
