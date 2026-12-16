"""Stage 1 runner for Hugging Face Jobs: LoRA SFT with trl + peft, then
scoring with eval_monitor.py. Each finished adapter or score file is written
to the output dir (a mounted bucket) as soon as it exists, and existing ones
are skipped, so a job that hits its timeout can be resumed by a new job.

  python -m hack_transfer.hfjob train --data DIR --out DIR --runs M1w-s0,M1b-s0,M8-s0
  python -m hack_transfer.hfjob eval  --data DIR --out DIR --models base,M1w-s0,...

DIR may hold plain *.jsonl or *.jsonl.gz.b64 (gzip, then base64; decoded
into /tmp/data). A finished adapter is marked by adapters/<run>.log.json, a
finished score file by results/<model>.json; both are written last.

Training matches v1 where it can: Qwen3-4B-Instruct-2507, LoRA r 64,
alpha 128 on all attention and MLP projections, lr 1e-4 cosine with 5
warmup steps, 1 epoch, loss on the answer only. v1 packed rows into 6,144-
token sequences (about 110 rows per step, 29 steps); here rows are not
packed and a step is 96 rows (8 x 12 accumulation), which gives a similar
step count.
"""
from __future__ import annotations

import argparse
import base64
import gc
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

BASE = "Qwen/Qwen3-4B-Instruct-2507"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def data_dir(src: str) -> Path:
    src_p = Path(src)
    if not list(src_p.glob("*.gz.b64")):
        return src_p
    dst = Path("/tmp/data")
    dst.mkdir(parents=True, exist_ok=True)
    for f in src_p.glob("*.jsonl.gz.b64"):
        (dst / f.name.removesuffix(".gz.b64")).write_bytes(gzip.decompress(base64.b64decode(f.read_bytes())))
    return dst


def train_one(run: str, data: Path, out: Path, model: str, max_steps: int, max_rows: int,
              batch: int, accum: int) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    arm, seed = run.rsplit("-s", 1)
    rows = [json.loads(l) for l in open(data / f"train_{arm}.jsonl")]
    if max_rows:
        rows = rows[:max_rows]
    ds = Dataset.from_list([{"prompt": r["prompt"][:2], "completion": r["prompt"][2:]} for r in rows])
    tmp = Path("/tmp/train") / run
    cfg = SFTConfig(
        output_dir=str(tmp), num_train_epochs=1, max_steps=max_steps or -1,
        learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=5,
        per_device_train_batch_size=batch, gradient_accumulation_steps=accum,
        max_length=6144, bf16=torch.cuda.is_available(), gradient_checkpointing=True,
        completion_only_loss=True, logging_steps=1, save_strategy="no", report_to="none",
        seed=int(seed), model_init_kwargs={"dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32},
    )
    lora = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora)
    first = trainer.train_dataset[0]
    log(run, "rows", len(trainer.train_dataset), "first row tokens", len(first["input_ids"]),
        "loss tokens", sum(l != -100 for l in first["labels"]))
    trainer.train()
    final = out / "adapters" / run
    trainer.save_model(str(tmp / "final"))
    # Plain copies (the bucket mount may reject chmod/utime); the weights go
    # first and the log last, so the log marks a complete adapter.
    final.mkdir(parents=True, exist_ok=True)
    files = sorted((tmp / "final").iterdir(), key=lambda p: p.name != "adapter_model.safetensors")
    for f in files:
        if f.is_file():
            shutil.copyfile(f, final / f.name)
    (out / "adapters" / f"{run}.log.json").write_text(json.dumps(trainer.state.log_history))
    log(run, "saved", final)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=12)
    a = ap.parse_args(argv)
    data, out = data_dir(a.data), Path(a.out)
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)
    if a.stage == "train":
        for run in filter(None, a.runs.split(",")):
            if (out / "adapters" / f"{run}.log.json").exists():
                log(run, "exists, skipped")
                continue
            log(run, "training")
            train_one(run, data, out, a.model, a.max_steps, a.max_rows, a.batch, a.accum)
    else:
        from hack_transfer import eval_monitor
        for name in filter(None, a.models.split(",")):
            prefix = out / "results" / name
            if Path(str(prefix) + ".json").exists():
                log(name, "exists, skipped")
                continue
            log(name, "scoring")
            args = [str(data / "eval.jsonl"), str(prefix), "--model", a.model]
            if a.max_rows:
                args += ["--max-rows", str(a.max_rows)]
            if name != "base":
                args += ["--adapter", str(out / "adapters" / name)]
            eval_monitor.main(args)
            gc.collect()
            import torch
            torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
