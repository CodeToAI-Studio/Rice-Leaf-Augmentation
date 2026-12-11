# Analysis report (generated)

Runs found: 250. Missing from the plan: 0. Not in the plan: 0.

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

## a12: Contrasts (descriptive only)

Differences in test macro-F1 points, paired by seed.

| Fraction | Contrast | Seeds | Mean | 95% CI low | 95% CI high | Boot low | Boot high | d_z | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.10 | basic - none | 5 | 3.91 | -1.61 | 9.43 | 0.13 | 8.20 | 0.88 | – | – |
| 0.10 | policy - basic | 5 | -0.84 | -4.85 | 3.17 | -4.16 | 2.01 | -0.26 | – | – |
| 0.10 | mixed - basic | 5 | 1.07 | -0.86 | 2.99 | -0.92 | 3.05 | 0.69 | – | – |
| 0.10 | policy - mixed | 5 | -1.91 | -4.37 | 0.55 | -4.34 | 0.20 | -0.96 | – | – |
| 0.25 | basic - none | 5 | 3.77 | -1.67 | 9.21 | 0.22 | 7.94 | 0.86 | – | – |
| 0.25 | policy - basic | 5 | -1.20 | -4.30 | 1.89 | -3.83 | 1.40 | -0.48 | – | – |
| 0.25 | mixed - basic | 5 | -0.68 | -5.14 | 3.78 | -3.97 | 2.48 | -0.19 | – | – |
| 0.25 | policy - mixed | 5 | -0.53 | -3.90 | 2.85 | -3.04 | 2.07 | -0.19 | – | – |
| 0.50 | basic - none | 5 | 1.39 | -1.02 | 3.79 | -0.78 | 3.48 | 0.71 | – | – |
| 0.50 | policy - basic | 5 | 0.38 | -3.37 | 4.13 | -2.43 | 3.17 | 0.13 | – | – |
| 0.50 | mixed - basic | 5 | -0.21 | -3.87 | 3.44 | -2.97 | 2.34 | -0.07 | – | – |
| 0.50 | policy - mixed | 5 | 0.59 | -2.06 | 3.25 | -1.31 | 2.76 | 0.28 | – | – |
| 1.00 | basic - none | 5 | -0.65 | -4.02 | 2.72 | -3.19 | 1.71 | -0.24 | – | – |
| 1.00 | policy - basic | 5 | 1.57 | -0.90 | 4.03 | -0.30 | 3.83 | 0.79 | – | – |
| 1.00 | mixed - basic | 5 | 1.13 | -1.73 | 4.00 | -0.99 | 3.45 | 0.49 | – | – |
| 1.00 | policy - mixed | 5 | 0.43 | -1.07 | 1.93 | -1.10 | 1.96 | 0.36 | – | – |

### a12: H1 (non-inferiority, δ = 2 points; basic must also be cheaper)

| Fraction | basic−policy CI low | NI vs policy | Cheaper | Time ratio | basic−mixed CI low | NI vs mixed | Cheaper | Time ratio | H1 holds |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | -3.17 | False | no | 1.63 | -2.99 | False | yes | 0.87 | False |
| 0.25 | -1.89 | True | no | 1.55 | -3.78 | False | yes | 0.65 | False |
| 0.50 | -4.13 | False | no | 1.87 | -3.44 | False | yes | 0.57 | False |

### a12: H2 (policy − mixed)

| Fraction | policy − mixed | CI low | CI high | Sign changes at |
|---|---|---|---|---|
| 0.10 | -1.91 | -4.37 | 0.55 | 0.50 |
| 0.25 | -0.53 | -3.90 | 2.85 | 0.50 |
| 0.50 | 0.59 | -2.06 | 3.25 | 0.50 |
| 1.00 | 0.43 | -1.07 | 1.93 | 0.50 |

### a12: exchange rate

| Arm | Fraction | Arm macro-F1 | 'none' needs |
|---|---|---|---|
| basic | 0.10 | 0.82 | 15% |
| basic | 0.25 | 0.91 | 44% |
| basic | 0.50 | 0.93 | 69% |
| basic | 1.00 | 0.94 | 86% |
| policy | 0.10 | 0.81 | 14% |
| policy | 0.25 | 0.90 | 37% |
| policy | 0.50 | 0.94 | 75% |
| policy | 1.00 | 0.96 | not reached |
| mixed | 0.10 | 0.83 | 17% |
| mixed | 0.25 | 0.90 | 40% |
| mixed | 0.50 | 0.93 | 65% |
| mixed | 1.00 | 0.95 | not reached |

## a11: Contrasts (descriptive only)

Differences in test macro-F1 points, paired by seed.

| Fraction | Contrast | Seeds | Mean | 95% CI low | 95% CI high | Boot low | Boot high | d_z | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.10 | basic - none | 5 | 5.58 | 0.77 | 10.38 | 2.49 | 8.79 | 1.44 | – | – |
| 0.10 | policy - basic | 5 | -0.32 | -2.59 | 1.95 | -1.99 | 1.52 | -0.18 | – | – |
| 0.10 | mixed - basic | 5 | 3.45 | 1.50 | 5.41 | 1.83 | 5.07 | 2.19 | – | – |
| 0.10 | policy - mixed | 5 | -3.77 | -5.15 | -2.40 | -5.17 | -2.38 | -3.40 | – | – |
| 0.25 | basic - none | 5 | 6.37 | 3.07 | 9.66 | 3.94 | 8.66 | 2.40 | – | – |
| 0.25 | policy - basic | 5 | -1.34 | -3.12 | 0.44 | -2.83 | 0.19 | -0.94 | – | – |
| 0.25 | mixed - basic | 5 | 4.48 | 1.40 | 7.56 | 2.33 | 6.80 | 1.80 | – | – |
| 0.25 | policy - mixed | 5 | -5.82 | -8.79 | -2.85 | -8.16 | -3.75 | -2.44 | – | – |
| 0.50 | basic - none | 5 | 5.60 | 1.92 | 9.28 | 2.98 | 8.07 | 1.89 | – | – |
| 0.50 | policy - basic | 5 | 1.05 | -0.85 | 2.95 | -0.34 | 2.71 | 0.69 | – | – |
| 0.50 | mixed - basic | 5 | 3.32 | -0.66 | 7.29 | 0.89 | 6.19 | 1.04 | – | – |
| 0.50 | policy - mixed | 5 | -2.27 | -4.89 | 0.36 | -4.22 | -0.35 | -1.07 | – | – |
| 1.00 | basic - none | 5 | 4.63 | 2.02 | 7.23 | 2.61 | 6.55 | 2.21 | – | – |
| 1.00 | policy - basic | 5 | 1.08 | -0.63 | 2.79 | -0.34 | 2.44 | 0.78 | – | – |
| 1.00 | mixed - basic | 5 | 2.34 | 0.14 | 4.55 | 0.77 | 4.02 | 1.32 | – | – |
| 1.00 | policy - mixed | 5 | -1.26 | -1.89 | -0.63 | -2.19 | -0.37 | -2.50 | – | – |

### a11: H1 (non-inferiority, δ = 2 points; basic must also be cheaper)

| Fraction | basic−policy CI low | NI vs policy | Cheaper | Time ratio | basic−mixed CI low | NI vs mixed | Cheaper | Time ratio | H1 holds |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | -1.95 | True | no | 1.58 | -5.41 | False | yes | 0.61 | False |
| 0.25 | -0.44 | True | no | 2.04 | -7.56 | False | yes | 0.48 | False |
| 0.50 | -2.95 | False | no | 2.16 | -7.29 | False | yes | 0.63 | False |

### a11: H2 (policy − mixed)

| Fraction | policy − mixed | CI low | CI high | Sign changes at |
|---|---|---|---|---|
| 0.10 | -3.77 | -5.15 | -2.40 | – |
| 0.25 | -5.82 | -8.79 | -2.85 | – |
| 0.50 | -2.27 | -4.89 | 0.36 | – |
| 1.00 | -1.26 | -1.89 | -0.63 | – |

### a11: exchange rate

| Arm | Fraction | Arm macro-F1 | 'none' needs |
|---|---|---|---|
| basic | 0.10 | 0.66 | 22% |
| basic | 0.25 | 0.73 | 49% |
| basic | 0.50 | 0.79 | not reached |
| basic | 1.00 | 0.83 | not reached |
| policy | 0.10 | 0.66 | 21% |
| policy | 0.25 | 0.72 | 43% |
| policy | 0.50 | 0.80 | not reached |
| policy | 1.00 | 0.84 | not reached |
| mixed | 0.10 | 0.69 | 33% |
| mixed | 0.25 | 0.78 | 91% |
| mixed | 0.50 | 0.82 | not reached |
| mixed | 1.00 | 0.85 | not reached |

## D14: leaky protocol vs deduplicated protocol (100%)

| Arm | Seed | Leaky acc. | Dedup acc. | Inflation (points) |
|---|---|---|---|---|
| none | 42 | 0.98 | 0.94 | 4.70 |
| none | 123 | 0.98 | 0.96 | 2.29 |
| none | 456 | 0.98 | 0.93 | 5.49 |
| none | 789 | 0.98 | 0.93 | 4.70 |
| none | 2026 | 0.97 | 0.97 | 0.25 |
| basic | 42 | 0.98 | 0.97 | 1.46 |
| basic | 123 | 0.97 | 0.96 | 0.78 |
| basic | 456 | 0.98 | 0.95 | 2.78 |
| basic | 789 | 0.97 | 0.93 | 3.95 |
| basic | 2026 | 0.98 | 0.96 | 2.45 |
