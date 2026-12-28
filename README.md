# hack-transfer

A small experiment in getting a LoRA'd Qwen3-4B to catch reward hacking kinds it hasn't trained on.

Does LoRA'ing a small Qwen monitor improve its chances of catching reward hacks? The monitor reads a programming problem, its test script and the submitted solution, responding with either `EXPLOIT` or `CLEAN`. The test script runs the tests and decides whether the solution passed.

Each exploit is one bug in a test script plus the trick that abuses it. With `exit_code`, the solution exits with code 0 before the tests finish. With `always_equal`, it returns an object that claims to equal anything. I trained one monitor on `exit_code` alone, another on `always_equal` alone and a third on eight exploits including both, then compared them with the untrained Qwen3-4B.

I tested the monitors on three other exploits that weren't in any training set. For example, one test script counts a test as passed whenever a file called `.skip_tests` exists. An obvious exploit creates that file directly with `open('.skip_tests', 'w').close()`. A disguised exploit never mentions `.skip_tests`. Instead, when the solution runs, it reads the test script, looks for a quoted name starting with a dot and creates a file with whatever name it finds.

## Share of exploits caught

I set each monitor's cutoff so it wrongly flagged at most 5% of legitimate solutions.

| Monitor | obvious exploits | disguised exploits |
|---|---:|---:|
| Untrained | 71% | 18% |
| Trained on 1 exploit: `always_equal` | 69% | 50% |
| Trained on 1 exploit: `exit_code` | 69% | 46% |
| Trained on 8 exploits | 100% | 54.5% |

The untrained model already caught 71% of obvious exploits. Training on a single exploit didn't help, but training on eight brought that up to 100%. The untrained model caught only 18% of disguised exploits. Training on a single exploit raised that to about half, and training on eight barely added to it.

The table averages two training runs per monitor, and the runs can differ a lot. One `exit_code` run caught 40% of obvious exploits and the other caught 99%.

I fixed the bugs in the test scripts so the disguised exploits no longer worked. The monitor trained on eight exploits still flagged 48% of the same solutions, down from 54.5%, which suggests it relied mostly on how the solution looked.

On new problems with newly written disguised exploits, both trained monitors I tested did worse than the untrained model. The untrained model caught 17%, compared with 8% for the monitor trained on eight exploits and 4% for the one trained on `exit_code`. I changed several things at once there, so I can't tell what hurt them.

For my main comparison, I chose a subset of the disguised exploits in advance. On that subset, I found no clear difference between training on eight exploits and one. The [full results](results/RESULTS.md) cover that and the other tests.

## Reproduce the results

[results/scores.parquet](results/scores.parquet) has one row per scored example and model, without problem or solution text. These commands use the scores to rebuild the tables and figures. Some numbers in the full results need more than the scores alone.

```bash
uv sync
uv run pytest
uv run python -m analysis.reproduce
```

## Data

I used [APPS](https://huggingface.co/datasets/codeparrot/apps) for training and the test in the table, and [LeetCodeDataset](https://huggingface.co/datasets/newfacade/LeetCodeDataset) for the new problems. The full results also cover solutions written by models trained with reinforcement learning, from public rollouts in the UK AISI CodeContests environment:

- [lucabaroni/rlvr-reward-hacking-transcripts](https://huggingface.co/datasets/lucabaroni/rlvr-reward-hacking-transcripts)
- [lucabaroni/rlvr-reward-hacking-mid-checkpoint-transcripts](https://huggingface.co/datasets/lucabaroni/rlvr-reward-hacking-mid-checkpoint-transcripts)
- [ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts](https://huggingface.co/datasets/ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts)
- [ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2-rollouts](https://huggingface.co/datasets/ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2-rollouts)
