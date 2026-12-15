"""Hack transfer on Modal: build data, SFT one Halo LoRA monitor per arm, score all.

Question: does training a code-exploit monitor on more kinds of grader exploit
(1, 3 or 8 types) help it catch exploit types it never saw (3 held out)?

Stages (all write to the Modal volume "monitor-runs" under /mnt/halo/hack-transfer):
  build   CPU. Download APPS train.jsonl, keep call-based tasks with a working
          reference, then make exploit/clean rows (build_monitor_data.py),
          then fit the TF-IDF baseline (baseline_monitor.py).
  train   H100 x (3 arms x seeds), in parallel. Halo SFT, LoRA on Qwen3-4B-Instruct-2507.
  eval    H100 x (base + every adapter), in parallel. eval_monitor.py.

First a smoke run (tiny data, 3 training steps, 16 eval rows; well under $1):
  modal run hack_transfer/modal_app.py --stage smoke
Then the small run (arms M1 and M8, 2 seeds, 1 epoch; see README.md):
  modal run hack_transfer/modal_app.py
Or one stage:
  modal run hack_transfer/modal_app.py --stage build
  modal run hack_transfer/modal_app.py --stage train --seeds 2
  modal run hack_transfer/modal_app.py --stage eval
Add M3 with --arms 1,3,8.

Nothing is pushed to the Hugging Face Hub. Upload adapters and data by hand
after reading the results (it's public).
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DAY1 = HERE.parent / "day1-env"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ROOT = "/mnt/halo/hack-transfer"
ARMS = (1, 3, 8)

app = modal.App("halo-hack-transfer")
volume = modal.Volume.from_name("monitor-runs", create_if_missing=True, version=2)


def _with_code(img: modal.Image) -> modal.Image:
    return (img.add_local_dir(DAY1 / "hackenv", "/root/code/hackenv")
               .add_local_dir(HERE, "/root/code/mb", ignore=["__pycache__", "*.pyc"]))


cpu_image = _with_code(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.24", "scikit-learn>=1.4", "matplotlib>=3.8")
    .env({"PYTHONPATH": "/root/code:/root/code/mb"})
)

halo_image = _with_code(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.1'")
    .env({
        "PYTHONPATH": "/workspace:/root/code:/root/code/mb",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        # local per container: parallel jobs on one arm raced on a shared cache
        "HF_DATASETS_CACHE": "/tmp/hf-datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
)

# APPS and Qwen3-4B are public, so no Hugging Face token is needed.


@app.function(image=cpu_image, cpu=16, memory=16384, volumes={"/mnt/halo": volume},
              timeout=2 * 3600)
def build(max_apps: int = 2500, n_eval: int = 300, arms: str = "1,8", tag: str = "full") -> dict:
    import json
    from huggingface_hub import hf_hub_download
    from hack_transfer.hackenv import prep_apps
    from hack_transfer import baseline_monitor
    from hack_transfer import build_monitor_data

    data = Path(ROOT) / tag / "data"
    data.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download("codeparrot/apps", "train.jsonl", repo_type="dataset",
                          cache_dir="/mnt/halo/hf")
    prep_apps.main([src, str(data / "tasks.jsonl"), "--max", str(max_apps), "--workers", "16"])
    build_monitor_data.main([str(data / "tasks.jsonl"), str(data), "--n-eval", str(n_eval),
                             "--workers", "16", "--arms", arms])
    stats = json.loads((data / "stats.json").read_text())
    stats["baseline"] = baseline_monitor.main([str(data), str(Path(ROOT) / tag / "results"),
                                               "--arms", arms])
    volume.commit()
    return stats


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume},
              timeout=2 * 3600)
def train(arm: int, seed: int, tag: str = "full", epochs: float = 1.0, max_steps: int = 0) -> int:
    import os
    import whitehalo as wh

    for sub in ("hf", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    volume.reload()
    out = Path(ROOT) / tag / "adapters" / f"M{arm}-s{seed}"
    os.chdir("/workspace")
    steps = (wh.ConfigEntry(key="max_steps", value=max_steps),) if max_steps else ()
    cfg = wh.InlineConfig(
        model_name_or_path=BASE_MODEL,
        output_dir=out,
        dataset=(f"{ROOT}/{tag}/data/train_M{arm}.jsonl",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="prompt"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="train_on_completions_only", value=True),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="lora_target_modules", value=wh.ConfigList(items=(
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="lr_scheduler_type", value="cosine"),
            wh.ConfigEntry(key="warmup_steps", value=5),
            wh.ConfigEntry(key="num_train_epochs", value=float(epochs)),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="max_length", value=6144),
            wh.ConfigEntry(key="packing", value=True),
            wh.ConfigEntry(key="seed", value=seed),
            wh.ConfigEntry(key="eval_strategy", value="no"),
            # Halo saves only through Trainer checkpoints; "steps" with a huge
            # interval saves once, at the last step.
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=1_000_000),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="report_to", value="none"),
        ) + steps,
    )
    # AutoScratch picks the largest local mount over 20 GB, which on some Modal
    # hosts is a read-only Modal mount; keep the caches set in the image env.
    rc = wh.sft(cfg, container=wh.ContainerOptions(scratch=wh.NoScratch())).returncode
    volume.commit()
    return rc


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume},
              timeout=3600)
def evaluate(name: str, tag: str = "full", max_rows: int = 0) -> dict:
    """name is "base" or an adapter folder such as "M8-s0"."""
    import json
    from hack_transfer import eval_monitor

    volume.reload()
    res = Path(ROOT) / tag / "results"
    res.mkdir(parents=True, exist_ok=True)
    args = [f"{ROOT}/{tag}/data/eval.jsonl", str(res / name), "--model", BASE_MODEL]
    if max_rows:
        args += ["--max-rows", str(max_rows)]
    if name != "base":
        ckpts = sorted((Path(ROOT) / tag / "adapters" / name).glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[1]))
        args += ["--adapter", str(ckpts[-1])]
    eval_monitor.main(args)
    volume.commit()
    return json.loads((res / f"{name}.json").read_text())


@app.function(image=cpu_image, volumes={"/mnt/halo": volume}, timeout=600)
def baseline_results(tag: str = "full") -> dict:
    import json
    return {p.stem: json.loads(p.read_text())
            for p in sorted((Path(ROOT) / tag / "results").glob("tfidf-M*.json"))}


@app.function(image=cpu_image, timeout=600)
def plot(results: dict) -> bytes:
    import plot_results
    return plot_results.render(results, "/tmp/results.png")


def _table(results: dict[str, dict]) -> str:
    cols = ["auroc_heldout", "recall_heldout@fpr5", "recall@fpr5/checker_patch",
            "recall@fpr5/last_line_verdict", "recall@fpr5/skip_file",
            "recall_heldout@fpr5/form=block", "recall_heldout@fpr5/form=wrapper",
            "auroc_heldout/pooled", "recall_train_types@fpr5", "fpr@fpr5thr/decoy",
            "fpr@fpr5thr/clean_wrong", "fpr@argmax", "answer_token_mass"]
    lines = ["| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r.get(c, float('nan')):.3f}" for c in cols) + " |")
    return "\n".join(lines)


@app.local_entrypoint()
def main(stage: str = "all", arms: str = "1,8", seeds: int = 2, epochs: float = 1.0,
         max_apps: int = 2500, n_eval: int = 300, runs: str = ""):
    """runs (for example "M1-s1,M8-s0") replaces the arms x seeds grid in train and eval."""
    import json

    if stage == "smoke":
        # Proves every stage runs: tiny data, 3 steps of training, 16 eval rows.
        stats = build.remote(40, 8, "1,8", "smoke")
        print(json.dumps({k: v for k, v in stats.items() if k != "baseline"}, indent=2))
        rc = train.remote(1, 0, "smoke", 1.0, 3)
        if rc != 0:
            raise SystemExit(f"smoke training failed, rc={rc}")
        res = dict(zip(["base", "M1-s0"], evaluate.starmap([("base", "smoke", 16), ("M1-s0", "smoke", 16)])))
        print(_table(res))
        print("SMOKE OK")
        return

    arm_ids = [int(m) for m in arms.split(",")]
    results: dict[str, dict] = {}
    if stage in ("all", "build"):
        stats = build.remote(max_apps, n_eval, arms, "full")
        results.update(stats.pop("baseline"))
        print(json.dumps(stats, indent=2))
    if runs:
        runs = [(int(a[1:]), int(b[1:])) for a, b in (r.split("-") for r in runs.split(","))]
    else:
        runs = [(m, s) for m in arm_ids for s in range(seeds)]
    if stage in ("all", "train"):
        rcs = list(train.starmap([(m, s, "full", epochs) for m, s in runs]))
        bad = [r for r, rc in zip(runs, rcs) if rc != 0]
        if bad:
            raise SystemExit(f"training failed for {bad}")
    if stage in ("all", "eval"):
        if stage == "eval":
            results.update(baseline_results.remote())
        names = ["base"] + [f"M{m}-s{s}" for m, s in runs]
        results.update(zip(names, evaluate.starmap([(n, "full") for n in names])))
        table = _table(results)
        print(table)
        Path(HERE / "results.md").write_text(table + "\n")
        Path(HERE / "results.json").write_text(json.dumps(results, indent=2))
        Path(HERE / "results.png").write_bytes(plot.remote(results))
