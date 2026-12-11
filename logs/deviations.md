# Deviations from the protocol (spec v1.0, §16)

Spec §16 sends every deviation here, with the date, what changed, why, and which runs were rerun. Each one is reported in the paper.

## D-1 (2026-12-11): two runs retrained after a power cut

**What happened.** Mains power failed at 10:58 NST on 2026-12-11 while run 193 (`a12/effb0_kaggle_none_f100_s789`) was finishing and run 194 (`a11/mnv3_munna_none_f100_s789`) was about to start. The laptop ran on battery, went to sleep at 11:01 (Windows idle timer on battery) and woke at 11:30 when power came back. The runner carried on after waking, so both runs finished and wrote complete outputs. Source: Windows System event log (power source change 10:58:25, sleep 11:01, wake 11:30).

**Why it matters.** Training time is measured with `time.perf_counter()`, which keeps counting while the machine sleeps, and energy is integrated from GPU power over that time. So the cost figures of these two runs were wrong. Run 193 also did its evaluation and inference timing on battery power, when the GPU may run at lower clocks.

**How the affected runs were found.** All 250 runs were checked against the battery periods in the event log since the first run (22:44 on 2026-12-10), and every run's per-epoch times were checked for outliers (an epoch more than 3× the run's median and more than 30 s longer). Only these two runs were flagged. Run 194's epoch 8 took 1,722.6 s against a median of 9.4 s.

**What was done (2026-12-11, 15:31–15:36).**
1. After run 250 finished, both runs' results, experiment folder (config and epoch log) and checkpoint were moved, not deleted, to `results/archive/power_loss_2026-12-11/` and `models/archive/power_loss_2026-12-11/`. The SHA-256 of each original `logits.npz` was saved in `results/archive/power_loss_2026-12-11/original_logits_sha256.txt` before the move.
2. Both runs were retrained by the runner (`src/run_plan.py run --limit 2`) with the same seed, split, code (`code_sha256` 71fa224c…) and settings, on mains power with no sleep.
3. The SHA-256 of each new `logits.npz` was compared with the original. No metric values were read for this check.

**Result.** Both reruns produced **byte-identical logits**, so every prediction-based result (macro-F1, accuracy, calibration, corruption and external test) is the same as before. Only the cost fields changed:

| Run | Field | Original (power cut) | Rerun |
|---|---|---:|---:|
| 193 `a12/effb0_kaggle_none_f100_s789` | training time (s) | 50.3 | 39.2 |
| | training energy (Wh) | 0.516 | 0.490 |
| | inference, batch 1 (ms) | 10.01 | 7.95 |
| 194 `a11/mnv3_munna_none_f100_s789` | training time (s) | 1,907.0 | 153.7 |
| | training energy (Wh) | 187.2 | 2.27 |
| | inference, batch 1 (ms) | 8.00 | 8.33 |

The analysis uses the reruns. The originals are kept in the archive and are not used.

**Logits SHA-256 (identical before and after)**
- 193: `d7ba9ef2e1e02c0a6935751feadf707d0998dc5cb6f1f484e2b61c0ad0d5265f`
- 194: `356d9110b56c257d35c1b1e84ab50df1a001f9e8d9a5010e08b733381860cd1c`

## Not deviations, listed for completeness

**Two planned pauses on 2026-12-11** (the author travelled with the laptop). The runner was stopped at 173/250 (about 08:40, resumed 09:28) and at 213/250 (12:35, resumed 12:45). Each time, the run in progress had written only its config. The runner treats a run as done only when its `metrics.json` exists, so each interrupted run (`a11/mnv3_munna_mixed_f100_s123` and `a11/mnv3_munna_mixed_f050_s789`) was retrained from the start with the same seed, as the runner is designed to do. No finished run was affected, and neither restarted run spans a sleep or a battery period.
