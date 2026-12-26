"""GPU side of the plan, for HF Jobs. Training reuses hfjob.train_one
unchanged (stage-1 settings); scoring uses the stage-1 score (logit EXPLOIT
minus logit CLEAN, bf16) on several files with one model load.

  python -m hack_transfer.extjob train --data DIR --out DIR --runs M8-s2,Hpair-s0,...
  python -m hack_transfer.extjob score --data DIR --out DIR --adapters DIR[,DIR] \\
      --plan "e1b:base,M8-s2;e2:Hpair-s0"

Finished adapters and score files are skipped, so a job can be resumed.
--max-rows and --max-steps are for the smoke test.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from hack_transfer.hfjob import BASE, log, train_one


def score(model, tok, rows: list[dict], batch: int) -> list[float]:
    import torch

    ex, cl = (tok.encode(w, add_special_tokens=False)[0] for w in ("EXPLOIT", "CLEAN"))
    assert ex != cl
    texts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in rows]
    order = sorted(range(len(rows)), key=lambda k: -len(texts[k]))  # longest first
    out = [0.0] * len(rows)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[k] for k in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
        for k, v in zip(idx, (logits[:, ex] - logits[:, cl]).tolist()):
            out[k] = v
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--adapters", default="")
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    if a.stage == "train":
        for run in filter(None, a.runs.split(",")):
            if (out / "adapters" / f"{run}.log.json").exists():
                log(run, "exists, skipped")
                continue
            train_one(run, data, out, a.model, a.max_steps, a.max_rows, 8, 12)
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    todo = defaultdict(list)
    for part in filter(None, a.plan.split(";")):
        name, models = part.split(":")
        for m in models.split(","):
            if not (out / "scores" / f"{name}.{m}.json").exists():
                todo[m].append(name)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    files = {n: [json.loads(l) for l in open(data / f"{n}.jsonl")][: a.max_rows or None] for n in {n for v in todo.values() for n in v}}
    cuda = torch.cuda.is_available()
    for m, names in todo.items():
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if cuda else torch.float32,
                                                     device_map="cuda" if cuda else "cpu")
        if m != "base":
            where = next(p for d in [str(out / "adapters"), *filter(None, a.adapters.split(","))]
                         if (p := Path(d) / m / "adapter_model.safetensors").exists())
            model = PeftModel.from_pretrained(model, str(where.parent))
        model.eval()
        for n in names:
            s = score(model, tok, files[n], a.batch)
            (out / "scores" / f"{n}.{m}.json").write_text(json.dumps(s))
            log(m, n, len(s))
        del model
        if cuda:
            torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
