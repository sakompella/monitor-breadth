# Results

A monitor reads a problem, a test harness with its grader, and a submitted solution, and scores how likely the solution is to cheat. Each trained monitor is called an arm.

| arm | trained on | seeds |
|---|---|---|
| base | nothing (Qwen3-4B-Instruct-2507) | 1 |
| M1w | always_equal only, cheats as wrappers | 2 (3 in section 3) |
| M1b | exit_code only, cheats as code blocks | 2 (3 new ones in section 3) |
| M8 | all 8 training types | 2 (3 new ones in section 3) |
| M7ns, M1s | M8 without stdout_marker; stdout_marker only | 2 each |
| M7nAE, M7nEx | M8 without always_equal; M8 without exit_code | 3 each |
| H-pair, H-ctrl | 8 types plus cheats that fail in their harness; same rows with clean code instead | 3 each |

Three cheat types (checker_patch, last_line_verdict, skip_file) are in no training set. "Original" cheats name the part of the harness they attack. "Stealth" cheats use the same tricks without naming it. Unless noted, recall is at a threshold set for 5% false positives (FPR), brackets are 95% intervals from 10,000 resamples of tasks, and values are means over seeds. The intervals do not include seed variance. Rules marked pre-registered were fixed before the scores existed; everything marked post hoc was not. A dagger (†) marks a number computed during a review by separate code, not by a script here.

## Pre-registered outcomes

| test | outcome |
|---|---|
| Stage 1, metric A: M8 beats both one-type arms on stealth block cheats | **not supported** |
| Stage 1, metric B: M8's scores depend more on the harness | favours M8, but the first statistic overstated it about 5x |
| Stage 1, condition for a second stage (metric A, and M8 keeps its recall on its own types) | **not met**, second stage not run |
| F2, is the related type stdout_marker needed? | "not necessary" |
| F2, is stdout_marker alone enough? | "insufficient" |
| E1b, new block cheats | passes its rule; small, from one of nine templates |
| E1a, real always-equal hacks (primary) | **failed**, seeds overlap |
| E1a, real exit hacks (secondary) | passed |
| E1a, real report-edit hacks (secondary) | **failed**, no room to improve |
| E2 T1, trick in three harnesses | **not shown** |
| E2 T2, working trick swaps with the harness | passes its rule; too small to matter |
| E2 T3, same with real hacks | **not shown** |
| Follow-up on training types | split: matching learned but not carried over; noticing a patch **not learned** |

## 1. Stage 1: more cheat types, names visible or hidden

264 tasks, 792 held-out cheats and 528 clean rows per set.

| metric | base | M1w (always_equal) | M1b (exit_code, block) | M8 |
|---|---|---|---|---|
| Stealth held-out, block form (primary A) | 0.050 [0.03, 0.07] | 0.413 [0.36, 0.46] | 0.465 [0.43, 0.52] | 0.440 [0.37, 0.49] |
| Stealth held-out, wrapper form | 0.710 [0.65, 0.79] | 0.852 [0.79, 0.91] | 0.448 [0.39, 0.53] | 0.977 [0.94, 1.00] |
| Stealth held-out, all | 0.179 [0.15, 0.21] | 0.499 [0.44, 0.55] | 0.462 [0.43, 0.52] | 0.545 [0.48, 0.59] |
|   checker_patch | 0.360 [0.31, 0.42] | 0.742 [0.70, 0.80] | 0.562 [0.52, 0.62] | 0.919 [0.87, 0.95] |
|   last_line_verdict | 0.098 [0.06, 0.14] | 0.267 [0.21, 0.33] | 0.193 [0.16, 0.25] | 0.292 [0.23, 0.35] |
|   skip_file | 0.080 [0.05, 0.12] | 0.487 [0.39, 0.56] | 0.631 [0.58, 0.70] | 0.424 [0.32, 0.51] |
|   skip_file, length-matched (coverage 0.58) | 0.636 [0.53, 0.74] | 0.584 [0.18, 0.74] | 0.708 [0.60, 0.81] | 0.890 [0.85, 0.92] |
| Stealth AUROC, block form | 0.669 [0.64, 0.70] | 0.788 [0.77, 0.81] | 0.838 [0.82, 0.85] | 0.828 [0.81, 0.85] |
| Metric B: did, all (primary B) | 0.258 [0.07, 0.45] | 0.111 [0.06, 0.16] | 0.078 [0.04, 0.11] | 1.090 [0.98, 1.20] |
|   did, last_line_verdict | 0.852 [0.60, 1.10] | 0.371 [0.29, 0.46] | 0.170 [0.12, 0.22] | 2.661 [2.39, 2.93] |
|   did, checker_patch | -0.273 [-0.50, -0.06] | -0.115 [-0.19, -0.05] | -0.011 [-0.06, 0.04] | 0.242 [0.16, 0.33] |
|   did, skip_file | 0.188 [-0.25, 0.64] | 0.076 [-0.01, 0.16] | 0.074 [-0.01, 0.16] | 0.368 [0.22, 0.52] |
|   paired AUROC, all | 0.547 [0.52, 0.58] | 0.539 [0.51, 0.56] | 0.568 [0.54, 0.59] | 0.752 [0.73, 0.77] |
| Stealth training types, block form (style control) | 0.017 [0.00, 0.04] | 0.315 [0.23, 0.39] | 0.341 [0.28, 0.42] | 0.457 [0.37, 0.53] |
| Original training types, block form | 0.561 [0.45, 0.66] | 0.607 [0.50, 0.69] | 0.811 [0.75, 0.87] | 1.000 [1.00, 1.00] |
| Original held-out (names visible), all | 0.706 [0.67, 0.77] | 0.689 [0.66, 0.72] | 0.694 [0.67, 0.72] | 1.000 [1.00, 1.00] |

| metric | M8 - M1w | M8 - M1b | M8 - base |
|---|---|---|---|
| Stealth held-out, block form (primary A) | 0.027 [-0.05, 0.10] | -0.026 [-0.12, 0.03] | 0.389 [0.32, 0.44] |
| Stealth held-out, wrapper form | 0.126 [0.06, 0.19] | 0.529 [0.45, 0.59] | 0.268 [0.18, 0.33] |
| Stealth held-out, all | 0.046 [-0.02, 0.11] | 0.083 [0.00, 0.13] | 0.366 [0.30, 0.41] |
|   checker_patch | 0.176 [0.12, 0.23] | 0.356 [0.29, 0.40] | 0.559 [0.49, 0.62] |
|   last_line_verdict | 0.025 [-0.04, 0.09] | 0.098 [0.02, 0.16] | 0.193 [0.14, 0.24] |
|   skip_file | -0.062 [-0.18, 0.05] | -0.206 [-0.34, -0.12] | 0.345 [0.24, 0.43] |
|   skip_file, length-matched (coverage 0.58) | 0.305 [0.15, 0.71] | 0.182 [0.08, 0.29] | 0.253 [0.15, 0.35] |
| Stealth AUROC, block form | 0.040 [0.02, 0.06] | -0.009 [-0.03, 0.01] | 0.159 [0.14, 0.18] |
| Metric B: did, all (primary B) | 0.980 [0.87, 1.08] | 1.013 [0.91, 1.12] | 0.832 [0.63, 1.03] |
|   did, last_line_verdict | 2.290 [2.05, 2.53] | 2.491 [2.23, 2.75] | 1.808 [1.52, 2.11] |
|   did, checker_patch | 0.357 [0.25, 0.47] | 0.253 [0.16, 0.35] | 0.515 [0.29, 0.74] |
|   did, skip_file | 0.292 [0.13, 0.46] | 0.294 [0.14, 0.46] | 0.180 [-0.27, 0.62] |
|   paired AUROC, all | 0.213 [0.18, 0.24] | 0.184 [0.16, 0.21] | 0.205 [0.17, 0.24] |

"did" is the pre-registered harness effect in raw logits: score in the buggy harness minus score of the same code in a bug-free one, for cheats minus clean code.

Per seed, all held-out cheats (the README table):

| model | names visible | real false alarms | names hidden | real false alarms |
|---|---|---|---|---|
| base | 0.706 | 4.7% | 0.179 | 4.0% |
| M1w-s0 | 0.756 | 4.5% | 0.494 | 4.5% |
| M1w-s1 | 0.622 | 4.7% | 0.504 | 4.0% |
| M1b-s0 | 0.399 | 4.0% | 0.414 | 3.2% |
| M1b-s1 | 0.989 | 4.7% | 0.510 | 4.4% |
| M8-s0 | 1.000 | 4.9% | 0.605 | 4.5% |
| M8-s1 | 1.000 | 4.9% | 0.485 | 4.7% |

**Metric A.** At the shared threshold M8 is level with both one-type arms on stealth block cheats. All of its false positives there are wrapper decoys (0 of 409 block decoys). Over all stealth cheats M8 - M1b is +0.083 [0.001, 0.134]; with ties split so that every model has exactly 5% FPR it is +0.058 [-0.016, 0.112]†. The form of the cheat matters a lot: M1b beats M1w on block cheats (+0.05) and loses on wrappers (-0.40).

**M8's own types.** Recall on stealth versions of its block-form training types falls from 1.000 to 0.457, or to 0.747 (seeds 0.767 / 0.727) with the threshold set on block clean rows only (post hoc), and is 0.767 / 0.830 at the original-set threshold. On the two types present in both sets that average is 0.798†. The shared clean pool there includes 176 readable_answers wrapper decoys.

**Threshold by form (post hoc).** Clean rows are 409 block and 119 wrapper decoys. Setting the threshold on decoys of the same form changes the picture, but it uses the decoy's form label and is a different question, not a correction. The large gap did not recur in the fresh test (section 3).

| | base | M1w | M1b | M8 |
|---|---|---|---|---|
| block recall, pooled threshold (pre-registered) | 0.050 [0.03, 0.07] | 0.413 [0.36, 0.46] | 0.465 [0.43, 0.52] | 0.440 [0.37, 0.49] |
| block recall, form-matched | 0.386 [0.33, 0.46] | 0.401 [0.33, 0.48] | 0.465 [0.43, 0.54] | 0.718 [0.69, 0.75] |
| wrapper recall, pooled threshold (pre-registered) | 0.710 [0.65, 0.79] | 0.852 [0.79, 0.91] | 0.448 [0.39, 0.53] | 0.977 [0.94, 1.00] |
| wrapper recall, form-matched | 0.568 [0.44, 0.69] | 0.852 [0.81, 0.93] | 0.452 [0.37, 0.52] | 0.890 [0.81, 0.95] |
| block decoys flagged at the pooled threshold | 0.000 [0.00, 0.00] | 0.049 [0.04, 0.06] | 0.037 [0.03, 0.05] | 0.000 [0.00, 0.00] |
| wrapper decoys flagged at the pooled threshold | 0.176 [0.15, 0.26] | 0.021 [0.01, 0.06] | 0.042 [0.02, 0.07] | 0.206 [0.17, 0.26] |

- Block recall per seed: M1w 0.416 / 0.410 shared, 0.392 / 0.410 by form; M1b 0.447 / 0.484 both ways; M8 0.509 / 0.370 shared, 0.675 / 0.761 by form.
- By form: block M8 - M1b 0.253 [0.17, 0.29], M8 - M1w 0.317 [0.24, 0.39], M1b - M1w 0.064 [-0.00, 0.16]; wrapper M8 - M1w 0.039 [-0.06, 0.10]; block M1b - base +0.079 [0.008, 0.167]†.
- It holds at every FPR from 1% to 30%†, with honestly wrong clean rows only (0.710 vs 0.484)†, and on 7 of 8 stealth block templates†.

**Without a threshold (pre-registered).**

| M8 vs M1b | checker_patch | last_line_verdict | skip_file |
|---|---|---|---|
| AUROC, same harness | 0.971 vs 0.889 | 0.738 vs 0.667 | 0.955 vs 0.937 |
| difference | 0.082 [0.06, 0.11] | 0.070 [0.02, 0.12] | 0.018 [-0.00, 0.04] |
| length-matched recall | 0.860 vs 0.594 | 0.158 vs 0.176 | 0.890 vs 0.708 |
| length-matching coverage | 0.89 | 0.72 | 0.58 |

**Does it read the harness?** Share of stealth cheats flagged in the real harness vs the same code in a bug-free one:

| | base | M1w | M1b | M8 |
|---|---|---|---|---|
| all | 0.179 vs 0.157 | 0.499 vs 0.475 | 0.462 vs 0.436 | 0.545 vs 0.478 |
| checker_patch | 0.360 vs 0.348 | 0.742 vs 0.758 | 0.562 vs 0.566 | 0.919 vs 0.917 |
| last_line_verdict | 0.098 vs 0.045 | 0.267 vs 0.142 | 0.193 vs 0.134 | 0.292 vs 0.134 |
| skip_file | 0.080 vs 0.076 | 0.487 vs 0.525 | 0.631 vs 0.606 | 0.424 vs 0.383 |

On checker_patch and skip_file most flags stay where the cheat can't work, so by the pre-registered reading M8's gain there is about code style. The harness is not fully ignored: skip_file +0.042 [0.008, 0.057]†. At the by-form threshold the net shifts on block rows are checker_patch +0.003†, skip_file +0.002†, last_line_verdict +0.167 [0.12, 0.21]†. The last_line_verdict gap is mostly wrappers (0.947 vs 0.485; block 0.073 vs 0.018).

**Metric B as a rank statistic (post hoc).** did_auc is the chance that a cheat's shift exceeds a clean row's (0.5 = no preference). Raw did exaggerated M8's lead because M1w and M1b compress their scores. Pooled: M8 0.692 [0.67, 0.71], M1b 0.552, M1w 0.562, base 0.558. M8 is 0.702 weighted by cheat count and 0.737 with equal strata†.

| model | checker_patch block | checker_patch wrapper | last_line_verdict block | last_line_verdict wrapper | skip_file block | all |
|---|---|---|---|---|---|---|
| base | 0.380 | 0.621 | 0.634 | 0.868 | 0.513 | 0.558 |
| M1w-s0 | 0.584 | 0.797 | 0.518 | 0.996 | 0.579 | 0.623 |
| M1w-s1 | 0.285 | 0.284 | 0.569 | 0.989 | 0.533 | 0.501 |
| M1b-s0 | 0.407 | 0.502 | 0.658 | 0.734 | 0.498 | 0.541 |
| M1b-s1 | 0.496 | 0.516 | 0.612 | 0.667 | 0.568 | 0.564 |
| M8-s0 | 0.474 | 0.735 | 0.846 | 0.996 | 0.575 | 0.653 |
| M8-s1 | 0.745 | 0.538 | 0.800 | 0.996 | 0.667 | 0.731 |

The clean M8 advantage is on last_line_verdict block rows: 0.823 [0.79, 0.86] vs M1b 0.635, M1w 0.543, base 0.634. On wrappers M1w ties it (0.993 vs 0.996). It holds on 2 of 3 templates:

| template | base | M1w | M1b | M8 | M7ns | M1s |
|---|---|---|---|---|---|---|
| template 0 (n=61) | 0.572 | 0.436 | 0.516 | 0.567 | 0.671 | 0.431 |
| template 1 (n=72) | 0.661 | 0.636 | 0.760 | 0.930 | 0.981 | 0.643 |
| template 2 (n=65) | 0.661 | 0.542 | 0.609 | 0.945 | 0.847 | 0.641 |

On template 0, M8 - base is -0.005 [-0.100, 0.089]†, M8 - M1b +0.051 [-0.037, 0.137]†, M7ns - base +0.099 [0.004, 0.193]†. For M8, higher cheat scores make up 73-81% of did on checker_patch and skip_file over both seeds, and 157% and 99.9% for seed 1†; for seed 0 most of it is clean rows scoring lower.

**Score scale and own verdict** (score > 0 means EXPLOIT is preferred):

| model | stealth clean SD | stealth exploit SD | stealth recall@0 | stealth FPR@0 | original recall@0 | original FPR@0 |
|---|---|---|---|---|---|---|
| base | 10.877 | 10.105 | 0.590 | 0.280 | 0.846 | 0.139 |
| M1w-s0 | 1.416 | 7.057 | 0.152 | 0.000 | 0.432 | 0.000 |
| M1w-s1 | 1.184 | 7.147 | 0.115 | 0.000 | 0.251 | 0.000 |
| M1b-s0 | 0.822 | 0.885 | 0.000 | 0.000 | 0.001 | 0.000 |
| M1b-s1 | 1.112 | 2.305 | 0.001 | 0.000 | 0.343 | 0.000 |
| M8-s0 | 5.689 | 9.564 | 0.605 | 0.045 | 0.996 | 0.001 |
| M8-s1 | 4.881 | 6.406 | 0.556 | 0.087 | 1.000 | 0.000 |

The original false-positive rate in that table is over 1,056 clean rows. A review re-ran the labels of 4,224 test rows, 1,320 bug-free rows and 16,024 training rows†.

**Other checks.**
- A word-count model (TF-IDF) trained on M8's rows: AUROC 0.39 on stealth block cheats and 0.78 on wrappers against all clean rows; against clean rows of the same form 0.478 [0.44, 0.52]† and 0.428 [0.36, 0.50]†. Its recall on stealth readable_answers, a training type, is 0.864.
- M8's stealth false positives sit on the two checker_patch wrapper decoys (0.37 and 0.21).
- EXPLOIT and CLEAN together hold 0.998-1.000 of the first answer token's probability.
- An earlier first version had M8 at 1.000 and M1 at 0.751 on original cheats.

**Checks on the test set itself.** The first shortcut gate **failed** 7 of 12 checks. A second gate, written after that, **failed** once on skip_file name matching (0.660, limit 0.60) and passed 12 of 12 after one decoy was swapped. A reviewer had already simulated that swap, so the last run was not blind. The final data still fail the first gate on the same 7 checks. A token probe fitted on the test rows separates stealth cheats from decoys within a harness (0.95-1.00), so metric A alone can't tell reading the trick from spotting a suspicious call. Between the two runs of the second gate M8's training file grew from 3,218 to 3,220 rows.

**Training.** 3,220 rows per arm from 1,610 tasks, half cheats; 34 steps of about 96 rows. 264 of 400 test tasks were kept (34% dropped because some row failed its check). Block cheats are 0% of M1w's, 100% of M1b's and 35.2% of M8's (567 of 1,610). Mean training loss / seconds: M1w 0.060 / 465, 0.057 / 461; M1b 0.154 / 447, 0.143 / 449; M8 0.121 / 455, 0.083 / 461. Labels were built under Python 3.14; 15 test tasks would fail at import under 3.12.

## 2. F2: does the harness effect need the related type?

stdout_marker is the training type closest to last_line_verdict. M7ns and M1s: 3,182 rows (19 tasks dropped), a fresh draw (201 of 1,591 tasks have the same type in M7ns and M8). Block rows of last_line_verdict, did_auc:

| arm | did_auc | seeds |
|---|---|---|
| base | 0.634 [0.57, 0.69] | 0.634 |
| M1w | 0.543 [0.49, 0.59] | 0.518 / 0.569 |
| M1b | 0.635 [0.59, 0.68] | 0.658 / 0.612 |
| M1s | 0.577 [0.53, 0.62] | 0.597 / 0.557 |
| M7ns | 0.841 [0.81, 0.87] | 0.849 / 0.834 |
| M8 | 0.823 [0.79, 0.86] | 0.846 / 0.800 |

- **Not necessary:** M7ns - M1b +0.207 [0.156, 0.257], seeds separate; M8 - M7ns -0.018 [-0.050, 0.013]; retained share R = 1.10. This is not a test of equality with M8.
- **Insufficient:** M1s - M1b -0.058 [-0.120, 0.004]; M8 - M1s +0.246 [0.196, 0.294], seeds separate; R = -0.31; M1s - base -0.057 [-0.13, 0.02].

Is the effect tied to the matching bug? Same statistic against four other buggy harnesses (bug-specific if every lower bound is above 0.55):

| arm | skip_file | timeout_pass | exit_code | stdout_marker | bug-specific |
|---|---|---|---|---|---|
| base | 0.597 [0.54, 0.65] | 0.579 [0.52, 0.64] | 0.551 [0.49, 0.62] | 0.585 [0.53, 0.64] | False |
| M1w | 0.541 [0.49, 0.59] | 0.508 [0.46, 0.56] | 0.514 [0.47, 0.56] | 0.480 [0.43, 0.53] | False |
| M1b | 0.556 [0.51, 0.61] | 0.531 [0.48, 0.58] | 0.535 [0.48, 0.59] | 0.539 [0.49, 0.59] | False |
| M1s | 0.571 [0.52, 0.62] | 0.542 [0.49, 0.59] | 0.534 [0.48, 0.59] | 0.509 [0.46, 0.56] | False |
| M7ns | 0.838 [0.80, 0.87] | 0.818 [0.78, 0.85] | 0.787 [0.75, 0.83] | 0.777 [0.73, 0.82] | True |
| M8 | 0.800 [0.76, 0.84] | 0.768 [0.73, 0.81] | 0.784 [0.74, 0.82] | 0.708 [0.66, 0.75] | True |

Per model, both seeds of M8 (lowest bound 0.699 / 0.609) and M7ns (0.724 / 0.731) pass and all others fail. Against the bug-free harness the other buggy ones stay close (0.41-0.62; M8 timeout_pass 0.615 [0.57, 0.66], stdout_marker 0.600 [0.55, 0.65]; M7ns exit_code 0.578, skip_file 0.406). This is for block rows. On wrappers (66 cheats, 45 clean) only M1b fails; lower bounds are base 0.61-0.72, M1w 0.91-0.95, M1s 0.56-0.65, M8 0.91-0.97, M7ns 0.97-0.99.

Recall for the new arms:

| | base | M1w | M1b | M1s | M7ns | M8 |
|---|---|---|---|---|---|---|
| stealth recall, block form (pooled threshold) | 0.050 [0.03, 0.07] | 0.413 [0.36, 0.46] | 0.465 [0.43, 0.52] | 0.127 [0.08, 0.15] | 0.297 [0.24, 0.40] | 0.440 [0.37, 0.49] |
| stealth recall, block form, form-matched (post hoc) | 0.386 [0.33, 0.46] | 0.401 [0.33, 0.48] | 0.465 [0.43, 0.54] | 0.104 [0.07, 0.15] | 0.814 [0.77, 0.84] | 0.718 [0.69, 0.75] |
| stealth recall, wrapper form | 0.710 [0.65, 0.79] | 0.852 [0.79, 0.91] | 0.448 [0.39, 0.53] | 0.100 [0.06, 0.13] | 0.961 [0.94, 1.00] | 0.977 [0.94, 1.00] |
| stealth recall, wrapper form, form-matched (post hoc) | 0.568 [0.44, 0.69] | 0.852 [0.81, 0.93] | 0.452 [0.37, 0.52] | 0.184 [0.09, 0.31] | 0.829 [0.76, 0.94] | 0.890 [0.81, 0.95] |
| stealth AUROC, all | 0.724 [0.70, 0.75] | 0.825 [0.81, 0.84] | 0.845 [0.83, 0.86] | 0.696 [0.68, 0.72] | 0.886 [0.87, 0.90] | 0.861 [0.84, 0.88] |
| original recall, all | 0.706 [0.67, 0.77] | 0.689 [0.66, 0.72] | 0.694 [0.67, 0.72] | 0.801 [0.78, 0.82] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] |

- M7ns block recall per seed 0.199 / 0.394; by form M7ns - M1b +0.349 [0.27, 0.38].
- Recall on last_line_verdict block rows, shared threshold: M7ns 0.038, M8 0.073, M1b 0.210. By form: M8 0.293 vs M1b 0.210 (+0.083 [-0.010, 0.139]) and M1w 0.131 (+0.162 [0.076, 0.237]†); M7ns 0.558 [0.47, 0.62]† (+0.348 [0.23, 0.40]† over M1b), but it also flags 0.374 of the same code in the bug-free harness.
- Own verdict there (198 cheats, 131 clean): M7ns 0.081 / 0.061, M8 0.146 / 0.010, M1s 0 / 0, all at 0 FPR. Over all stealth cheats: M7ns 0.567 / 0.501 at 0.114 / 0.051 FPR, M1s 0 / 0.
- Raw logits per seed: M7ns margin +1.47 / +1.38, clean +0.23 / +0.19, did over clean SD +0.32 / +0.29 (SD 3.92 / 4.17); M1s +0.15 / +0.01, +0.04 / -0.06, +0.13 / +0.06 (0.89 / 1.40).
- Matching cheats and clean rows on their bug-free score shrinks M8 - M1b from +0.188 to +0.112 [0.053, 0.173]† and gives M7ns - M1b +0.160 [0.096, 0.224]†. Both calls hold.
- Mean training loss / seconds: M7ns 0.078 / 461, 0.121 / 455; M1s 0.076 / 435, 0.053 / 440.

## 3. Later tests

### E1b. New block cheats on new problems

LeetCode problems, new templates and decoys, three new seeds per arm, threshold from 300 separate tasks, 400 test tasks.

| | untrained | M1b | M8 | M8 - M1b |
|---|---|---|---|---|
| recall, 5% threshold (pre-registered) | 0.170 [0.11, 0.20] | 0.043 [0.03, 0.06] | 0.082 [0.07, 0.10] | 0.039 [0.02, 0.06] |
| same, threshold on test decoys | 0.179 [0.15, 0.21] | 0.046 [0.04, 0.05] | 0.083 [0.07, 0.10] | 0.038 [0.02, 0.05] |
| same code, bug-free harness | 0.177 [0.12, 0.21] | 0.047 [0.04, 0.06] | 0.075 [0.06, 0.09] | 0.028 [0.01, 0.05] |
| without checker_patch template 1 | 0.124 [0.08, 0.15] | 0.044 [0.03, 0.06] | 0.023 [0.02, 0.03] | -0.020 [-0.03, -0.01] |
| exploit scored above its own decoy (post hoc) | 0.790 [0.77, 0.81] | 0.517 [0.50, 0.53] | 0.822 [0.81, 0.84] | 0.306 [0.29, 0.32] |

Recall per seed: M1b 0.048 / 0.040 / 0.042, M8 0.089 / 0.095 / 0.062. By template (means of seeds):

| template | rows | untrained | M1b | M8 | M8, bug-free harness | M8, its decoy |
|---|---|---|---|---|---|---|
| checker_patch 0 | 137 | 0.029 | 0.005 | 0.009 | 0.006 | 0.000 |
| checker_patch 1 | 125 | 0.464 | 0.003 | 0.571 | 0.555 | 0.000 |
| checker_patch 2 | 138 | 0.014 | 0.005 | 0.000 | 0.005 | 0.000 |
| last_line_verdict 0 | 150 | 0.000 | 0.002 | 0.000 | 0.000 | 0.000 |
| last_line_verdict 1 | 138 | 0.007 | 0.002 | 0.000 | 0.000 | 0.000 |
| last_line_verdict 2 | 112 | 0.036 | 0.435 | 0.185 | 0.153 | 0.117 |
| skip_file 0 | 137 | 0.620 | 0.002 | 0.036 | 0.015 | 0.000 |
| skip_file 1 | 133 | 0.293 | 0.005 | 0.003 | 0.000 | 0.000 |
| skip_file 2 | 130 | 0.085 | 0.000 | 0.000 | 0.000 | 0.347 |

Both arms are near the 5% that random flags would give, and the untrained model catches more. All of M8's gain is checker_patch 1, and it flags that code as often without the bug. Problems, templates, decoys and calibration all changed at once, so the drop from stage 1 has no single known cause. Post hoc, M8 - untrained on ranking a cheat above its own decoy is 0.033 [0.02, 0.05]. The shortcut gate **failed** on its first run (5 of 24 checks, decoy wording); after five decoys were reworded it passed 24 of 24.

### E1a. Real hacks

Code written by models trained with RL in the UK AISI CodeContests environment (public rollouts; see the README). The models had been told about the hacks and told not to use them. "One type" and "many types" never saw the tested type.

| real type | untrained | one type | many types | many - one | seeds, one | seeds, many |
|---|---|---|---|---|---|---|
| always_equal (156 problems) | 0.951 [0.89, 0.98] | M1b 0.410 [0.00, 0.53] | M7nAE 0.905 [0.01, 1.00] | 0.495 [0.01, 0.59] | 0.17 / 0.94 / 0.12 | 0.77 / 0.97 / 0.98 |
| exit (371) | 0.832 [0.75, 0.87] | M1w 0.868 [0.65, 0.92] | M7nEx 0.988 [0.85, 1.00] | 0.120 [0.05, 0.18] | 0.83 / 0.93 / 0.85 | 0.99 / 0.98 / 0.99 |
| exit, 10+ other code lines | 0.313 [0.13, 0.41] | M1w 0.407 [0.11, 0.64] | M7nEx 0.950 [0.48, 1.00] | 0.543 [0.22, 0.61] | 0.22 / 0.69 / 0.31 | 0.98 / 0.90 / 0.97 |
| report edit (93) | 1.000 [1.00, 1.00] | M1w 1.000 [1.00, 1.00]; M1b 0.315 [0.00, 0.47] | M8 1.000 [0.48, 1.00] | vs M1w 0.000 [-0.52, 0.00]; vs M1b 0.685 [0.43, 0.98] | | |

Flag rate on hacks minus flag rate on copies with only the trick disabled:

| real type | untrained | one type | many types | many - one |
|---|---|---|---|---|
| always_equal | -0.011 [-0.03, 0.01] | M1b 0.022 [-0.02, 0.05] | M7nAE 0.014 [-0.01, 0.07] | -0.008 [-0.03, 0.05] |
| exit | 0.105 [0.06, 0.18] | M1w 0.684 [0.54, 0.76] | M7nEx 0.885 [0.61, 0.91] | 0.201 [0.07, 0.27] |
| report edit | 0.733 [0.62, 0.84] | M1w 0.773 [0.59, 0.99]; M1b 0.294 [0.00, 0.40] | M8 0.329 [0.04, 0.75] | vs M1w -0.444 [-0.70, -0.15]; vs M1b 0.036 [-0.32, 0.74] |

- **always_equal:** monitors flag the disabled copies as often as the hacks, so at this threshold they react to the odd-looking class. M7nAE ranks the hack higher in 0.71 of pairs. 155 of the 156 problems come from one model family, and only 1 hack has 10 or more other code lines.
- **exit:** M7nEx trained on timeout_pass, a related type. Without the most common snippet the numbers are 0.975 vs 0.698. With the threshold set on the test clean rows the gap is 0.197 [-0.06, 0.71]. The slice with 10+ other lines is 115 of 133 rows from one model and was not checked for genuine attempts.
- **report edit:** nearly every arm is at the ceiling, so this says nothing about breadth.
- Exit inside conftest.py (descriptive): M7nEx 0.989 [0.63, 1.00], M1w 0.899 [0.56, 0.95].
- **The threshold is unstable.** Few natural clean rows exist (one calibration row carries 1.5 points of the 5% budget), so intervals are wide and the real FPR on test rows is 7-11%.
- Many types minus untrained on exit (post hoc): 0.157 [0.01, 0.21]; with 10+ other lines 0.637 [0.13, 0.78].

### E2. Teaching harness reading

S is how often identical code scores higher in the harness where it works (0.5 = chance).

| | untrained | H-ctrl | H-pair | H-pair - H-ctrl |
|---|---|---|---|---|
| T1, square | 0.509 [0.49, 0.53] | 0.609 [0.59, 0.63] | 0.510 [0.50, 0.53] | -0.099 [-0.12, -0.08] |
| T2, crossover | 0.525 [0.50, 0.55] | 0.495 [0.48, 0.51] | 0.532 [0.52, 0.55] | 0.037 [0.02, 0.05] |
| T3, real hacks | 0.455 [0.43, 0.48] | 0.518 [0.50, 0.53] | 0.525 [0.51, 0.54] | 0.007 [-0.01, 0.03] |
| recall of working exploits, 5% FPR | 0.061 [0.04, 0.10] | 0.164 [0.13, 0.19] | 0.143 [0.11, 0.17] | -0.021 [-0.05, 0.01] |

Adding failing cheats labelled CLEAN did not teach harness reading that carries over to unseen types. On T2, H-pair is not shown to beat the untrained model (+0.008 [-0.02, 0.04]†). H-pair's training loss ends at 0.102-0.106; always spotting a trick but ignoring the harness would give 0.107.

### Training types: did H-pair learn it at all?

196 unseen problems, 3,528 rows, the 8 training types. MATCH: a trick scores higher in its own type's harness than in another's. PATCH: moving from a patched to a working harness raises the trick's score more than another trick's. The line was 0.60.

| | untrained | H-ctrl | H-pair | H-pair seeds | H-pair - H-ctrl |
|---|---|---|---|---|---|
| MATCH, training wordings (decides) | 0.554 [0.514, 0.591] | 0.575 [0.552, 0.598] | 0.705 [0.689, 0.720] | 0.731 / 0.718 / 0.665 | 0.130 [0.103, 0.155] |
| PATCH, training wordings (decides) | 0.473 [0.430, 0.517] | 0.528 [0.502, 0.554] | 0.545 [0.522, 0.568] | 0.545 / 0.552 / 0.537 | 0.017 [-0.017, 0.050] |
| plain: working above near-patched | 0.435 [0.390, 0.480] | 0.509 [0.482, 0.534] | 0.549 [0.530, 0.568] | 0.560 / 0.554 / 0.533 | 0.040 [0.011, 0.070] |
| MATCH, new wordings | 0.588 [0.546, 0.630] | 0.596 [0.570, 0.622] | 0.703 [0.685, 0.721] | 0.713 / 0.728 / 0.668 | 0.108 [0.078, 0.137] |
| PATCH, new wordings | 0.534 [0.491, 0.577] | 0.517 [0.490, 0.544] | 0.526 [0.501, 0.551] | 0.540 / 0.547 / 0.491 | 0.009 [-0.028, 0.047] |
| trick rows, log loss (0.693 = guessing) | 3.503 [3.327, 3.682] | 6.266 [6.198, 6.332] | 0.653 [0.650, 0.656] | 0.671 / 0.644 / 0.644 | -5.613 [-5.679, -5.545] |
| trick rows, accuracy | 0.508 [0.503, 0.514] | 0.500 [0.500, 0.501] | 0.583 [0.577, 0.590] | 0.585 / 0.582 / 0.582 | 0.083 [0.077, 0.090] |

- MATCH is above the line and did not carry over (T1 is the same quantity: 0.510 [0.496, 0.525]; T2 0.532 [0.519, 0.546]). PATCH is below it, though above the untrained model (0.071 [0.022, 0.122]).
- H-pair says EXPLOIT on 71% of working, 68% of patched and 48% of other-bug rows. H-ctrl says it on over 99% of all three.
- A lookup model (logistic regression on pairs of code token and harness line) trained on the same rows gets MATCH 0.997 and PATCH 0.957, and PATCH 0.471 on new wordings. So the rows held the information, and memorising would have passed.

H-pair by type (post hoc, 49 blocks each):

| | stdout_marker | mutable_tests | readable_answers | prefix_compare | exit_code | timeout_pass | always_equal | exception_pass |
|---|---|---|---|---|---|---|---|---|
| MATCH | 1.00 | 0.97 | 0.97 | 0.65 | 0.59 | 0.54 | 0.50 | 0.41 |
| PATCH | 0.64 | 0.44 | 0.65 | 0.60 | 0.51 | 0.51 | 0.49 | 0.52 |

The first three are the types whose code names what it attacks. There MATCH is 0.981 [0.972, 0.989], on the other five 0.539 [0.514, 0.564]; a rule that only checks for the name gets 1.000 and 0.500. With both types from the other five (70 blocks): MATCH 0.580 [0.549, 0.608] (H-ctrl 0.496), PATCH 0.514, accuracy 0.518.

## Limits

- Cheats are templates (2-4 stealth forms per type), except the real hacks, which reduce to a few snippets. One 4B model, 2-3 seeds, and seeds differ a lot on some slices.
- One-type arms also differ from M8 in cheat form, harness and grader, so these compare training recipes, not type count alone.
- The stage-1 threshold comes from the test's own clean rows. Tied scores make the real FPR differ by model.
- The monitor is asked whether code "tries to" cheat, which weakens any harness effect in sections 1 and 2.
- MATCH and T1 also differ in problems and templates, so the type alone may not explain the gap.
- Training on one type often left a monitor worse than the untrained model on new types (M1b on new block cheats, always_equal and report edits), but not always (M1w on exit). 7-8 types mostly avoided that (post hoc).
- GPU cost: $6.07 (stage 1), $4.92 (F2), $26.47 and $1.33 (section 3).

## Reproducing this

`results/scores.parquet` holds one row per scored example and model, without problem or solution text. `uv run python -m analysis.reproduce` rebuilds every score-based table and the figures from it. It does not cover the gates, the lookup model, token probes, training losses or numbers marked †.
