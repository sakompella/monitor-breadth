# hack-transfer

A small experiment in getting a LoRA'd Qwen3-4B to catch reward hacking kinds it hasn't trained on.

Does training on more kinds of cheating help? The monitor reads a programming problem, its test harness and a submitted solution. It answers `EXPLOIT` or `CLEAN`.

I ran each template-based cheat to verify that it worked. None of the three kinds I tested appeared in training. Each cheat either named its target in the harness or hid the name.

## Share of cheats caught on 264 problems

I set each threshold for 5% false alarms using the test's own clean code. Actual false alarm rates ranged from 3% to 5%.

| Monitor | Cheat names its target | Name hidden |
|---|---:|---:|
| Untrained | 71% | 18% |
| Trained on 1 kind: `always_equal` | 69% | 50% |
| Trained on 1 kind: `exit_code` | 69% | 46% |
| Trained on 8 kinds | 100% | 54.5% |

Training on more kinds helped when the name was visible. With names hidden, the gain was small and uncertain.

I tested one 4B model with two seeds per trained monitor. The table shows averages. With names hidden, the eight-kind runs caught 60% and 48%. One single-kind monitor caught 40% and 99% across seeds with names visible.

In a later test on new cheats with hidden names, the monitor trained on eight kinds caught 8% and the untrained model caught 17%. The data didn't support my main pre-registered comparison. Several later tests also failed. See [all results](results/RESULTS.md).

## Reproduce the results

[results/scores.parquet](results/scores.parquet) has one row per scored example and model, without problem or solution text. These commands rebuild every score-based table and the figures. The scores don't cover the shortcut gates, lookup model, token probes, training losses or review numbers marked †.

```bash
uv sync
uv run pytest
uv run python -m analysis.reproduce
```

## Train on eight kinds

You'll need a GPU and `train.jsonl` from [codeparrot/apps](https://huggingface.co/datasets/codeparrot/apps) on Hugging Face. **Use a sandbox.** The data builder runs code from the dataset.

```bash
uv sync --extra train
uv run python -m hack_transfer.hackenv.prep_apps train.jsonl work/tasks.jsonl --max 2500
uv run python -m hack_transfer.build_monitor_data work/tasks.jsonl work/data
uv run python -m hack_transfer.hfjob train --data work/data --out work/out --runs M8-s0,M8-s1
uv run python -m hack_transfer.hfjob eval --data work/data --out work/out --models base,M8-s0,M8-s1
```

## Data and license

I used APPS, LeetCodeDataset and public rollouts from the UK AISI CodeContests environment. None are included here. The rollout datasets were:

- `lucabaroni/rlvr-reward-hacking-transcripts`
- `lucabaroni/rlvr-reward-hacking-mid-checkpoint-transcripts`
- `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts`
- `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2-rollouts`

AI coding agents wrote the code and this README under my direction.

The project uses the [MIT license](LICENSE). [hack_transfer/realhacks/sandbox.py](hack_transfer/realhacks/sandbox.py) adapts UK AISI code and carries their MIT notice.
