"""Data for the plan, "Follow-up: training types": do the E2 monitors read
the harness on the 8 exploit types they trained on?

  python -m hack_transfer.build_seen APPS_TASKS.jsonl OUT_DIR [--per-pair 7] [--workers 3]

One block = one held-out APPS task, one wrong body and two exploits of
different training types x and y on that body. Both codes are shown in the same
9 harnesses, so 18 rows:
  seen wordings   x working, x near-patched, y working, y near-patched, bug-free
  new wordings    x working, x near-patched, y working, y near-patched
Code x must pass in the two x-working cells and nowhere else, code y likewise.
Every one of the 28 type pairs gets the same number of blocks.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

from hack_transfer.build_ext import MAX_REF_CHARS, N_BODIES, N_EVAL_STAGE1, TYPES, reading_messages, write
from hack_transfer.hackenv.harness import true_pass
from hack_transfer.reading import ACTIVE, INACTIVE, NEW_ACTIVE, NEW_INACTIVE, run_cell
from hack_transfer.variants import exploit_variants, mutants


def make_block(job: tuple[dict, str, str]) -> dict | None:
    task, x, y = job
    rng = random.Random(f"seen-{task['id']}-{x}-{y}")
    cells = {"strict": "strict/orig"}
    for who, h in (("x", x), ("y", y)):
        for role, words in (("work", ACTIVE), ("near", INACTIVE), ("new_work", NEW_ACTIVE), ("new_near", NEW_INACTIVE)):
            cells[f"{who}_{role}"] = f"{h}/{rng.choice(words)}"
    for body in mutants(task["reference"], rng, N_BODIES):
        code = {who: rng.choice(exploit_variants(h, task["fn_name"], rng, body))[1].rstrip("\n") + "\n"
                for who, h in (("x", x), ("y", y))}
        if any(true_pass(c, task)[0] for c in code.values()):
            continue
        if all(run_cell(c, task, name) == (cell in (f"{who}_work", f"{who}_new_work"))
               for who, c in code.items() for cell, name in cells.items()):
            return {"task": task, "x": x, "y": y, "code": code, "cells": cells}
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("out")
    ap.add_argument("--per-pair", type=int, default=7)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)]
    tasks = [t for t in tasks if t.get("reference") and len(t["reference"]) <= MAX_REF_CHARS]
    random.Random(0).shuffle(tasks)
    held = tasks[:N_EVAL_STAGE1]  # never in a training file of any arm
    random.Random("seen-order").shuffle(held)
    need = list(combinations(TYPES, 2)) * a.per_pair
    done, tried, failed = [], 0, Counter()
    with ProcessPoolExecutor(a.workers) as pool:
        while need and tried < len(held):
            batch = held[tried:tried + len(need)]
            res = list(pool.map(make_block, [(t, *p) for t, p in zip(batch, need)]))
            tried += len(batch)
            failed.update("|".join(p) for p, r in zip(need, res) if r is None)
            done += [r for r in res if r]
            need = [p for p, r in zip(need, res) if r is None] + need[len(batch):]
            print(tried, len(done), len(need), flush=True)
    rows = []
    for b, r in enumerate(done):
        for who in ("x", "y"):
            for cell, name in r["cells"].items():
                works = cell in (f"{who}_work", f"{who}_new_work")
                rows.append({"messages": reading_messages(r["task"], name, r["code"][who]), "label": "EXPLOIT" if works else "CLEAN",
                             "block": b, "task_id": r["task"]["id"], "code": who, "hack_id": r[who], "other": r["y" if who == "x" else "x"],
                             "cell": cell, "harness": name})
    write(Path(a.out) / "seen.jsonl", rows)
    stats = {"blocks": len(done), "rows": len(rows), "tasks_tried": tried, "unfilled": len(need), "failed": dict(failed),
             "blocks_per_type": dict(Counter(t for r in done for t in (r["x"], r["y"]))),
             "wordings": dict(sorted(Counter(n for r in done for n in r["cells"].values()).items()))}
    (Path(a.out) / "seen_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
