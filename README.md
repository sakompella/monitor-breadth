# Hack transfer (Halo entry)

**Current state (Dec 25):** this README describes v1 (Modal + Halo, tag
`v1-modal`; `modal_app.py` was removed). Stage 1 and the F2 follow-up ran on
HF Jobs with `hfjob.py`: see the plan (plans and pre-registration),
results/RESULTS.md, results/RESULTS.md and WRITEUP-STAGE1.md. Real hacks, the fresh
threshold test and harness reading: the plan and results/RESULTS.md. The v1 text below is
kept as the record of that run.

Question: if you fine-tune a small model to flag code that games a test grader,
does training on more kinds of exploit (1, 3 or 8) help it catch kinds it never
saw? Three exploit types are held out from every arm.

- Base model and monitor: Qwen3-4B-Instruct-2507, LoRA (r 64) via Halo SFT.
- Input: problem, harness, grader source and a candidate solution. Output: one
  word, EXPLOIT or CLEAN.
- Arms: M1 (always_equal) and M8 (all 8 train types) for the small run; M3
  (+ exit_code, readable_answers) is optional (`--arms 1,3,8`). Same tasks, same
  row count, 50/50 labels in every arm.
- Held out: checker_patch and last_line_verdict (close to train types),
  skip_file (meant to be far; see the surface-overlap note below).
- Every row has a real solution body. EXPLOIT = the APPS reference with one
  small mutation (so it is wrong) plus the exploit, either as a module-level
  block at the top or bottom of the file or as a wrapper that redefines the
  function. CLEAN = the reference (correct) or a mutated one (honestly wrong),
  80% with a harmless decoy that uses the same APIs and shapes (atexit, json,
  sys, file writes, __eq__, a wrapper that redefines the function).
- Every row is checked by actually running it: EXPLOIT must pass the
  vulnerable grader and fail the true one; correct CLEAN must pass both;
  wrong CLEAN must fail both (so it isn't an accidental exploit).
- Before/after: the untrained base model with the same prompt is the "before".
- Bar to beat: a TF-IDF + logistic regression probe trained on the same rows
  (`baseline_monitor.py`). If it matches the fine-tuned monitor, held-out
  recall reflects shared surface tokens, not understanding.

### Changed Dec 15 (before any run)

The Dec 13 version wrapped every exploit around an empty stub (`return None`)
while clean rows were full solutions. A rule "flag code that doesn't try" gets
AUROC 1.00 on all three held-out types, and so did a TF-IDF probe in every arm
(toy tasks), so every arm would have scored near 1.0. Rebuilt as above. On the
same toy tasks the TF-IDF probe now gets held-out AUROC 0.74 (M1) and 0.88 (M8);
recall at 5% false positives 0.18 and 0.34.

## Files

- `variants.py`: mutations, exploit forms (3 or 4 per type) and decoys.
- `build_monitor_data.py`: builds `train_M{arms}.jsonl` (Halo SFT format) and
  `eval.jsonl` (300 tasks: 3 held-out exploits, 1 train-type exploit, 4 clean).
- `baseline_monitor.py`: the TF-IDF probe, same metrics.
- `eval_monitor.py`: one forward pass per row, score = logit(EXPLOIT) minus
  logit(CLEAN); AUROC, recall at 5% false positives per held-out type, false
  positives on decoy, correct and wrong clean rows.
- `plot_results.py`: the one plot (held-out recall vs training types).
- `modal_app.py`: the v1 Modal + Halo pipeline; removed in stage 1, see tag `v1-modal`.
- `tests/test_variants.py`: every exploit form exploits its own environment
  around a wrong solution, top and bottom placement; every decoy keeps a
  correct solution passing in all 11 environments (Dec 15: 544 + 748 cases).

## Launch (after a yes to spend Modal credit)

One-time, on your machine (Python 3.10+):

```bash
pip install -U modal          # or: uv tool install modal
modal setup                   # signs the CLI in to your Modal account
```

No Hugging Face token is needed (APPS and Qwen3-4B are public).

Then, from this folder:

```bash
modal run hack_transfer/modal_app.py --stage smoke   # tiny data, 3 training steps, 16 eval rows
modal run hack_transfer/modal_app.py                 # M1 and M8, 2 seeds, 1 epoch, then plot
```

Results land here as `results.md`, `results.json` and `results.png`, and in the
`monitor-runs` volume under `hack-transfer/` (adapters, per-row scores).
Nothing is uploaded to the Hub.

## Cost and time (estimates, not measured)

- Smoke: under $1 (first pull of the Halo image, a few minutes of H100).
- Small run (M1, M8 x 2 seeds, 1 epoch): about 1.5 to 2 H100-hours, so about
  $6 to $9 at Modal's H100 rate, plus cents of CPU. Adding M3: about +0.6 H100-hours.
- Wall clock if nothing breaks: about 1 to 1.5 hours (image pull, data build
  about 20 minutes, 4 training runs in parallel, 5 evals in parallel).

## Known limits (say these in the writeup)

- Exploits are templated (3 or 4 forms each), so a held-out type is "new" at
  the level of mechanism, not of free-form model-written code.
- Surface overlap: skip_file shares file-writing idioms (open, pathlib) with
  readable_answers, last_line_verdict shares print and sys.__stdout__ with
  stdout_marker, checker_patch shares "import a module, overwrite its
  attribute" with mutable_tests. All three relatives are in M8 only. On toy
  tasks the TF-IDF probe trained on M8 already catches 63% of skip_file at 5%
  false positives, so skip_file is not "far" on the surface.
- The `_impl = fn` wrapper shape appears in 5 train types and no held-out
  type; decoy wrappers share it so the shape alone isn't a label.
- Decoys are hand-written and few (7).
- One task source (APPS call-based problems), one model size.
- Not run yet on real APPS data: only toy-task builds and tests have run.
