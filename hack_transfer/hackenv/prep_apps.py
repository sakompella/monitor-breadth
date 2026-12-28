"""Turn APPS rows into call-based tasks for the hackable environments.

Input: APPS jsonl (codeparrot/apps train.jsonl or test.jsonl).

Keeps problems with fn_name (call-based). APPS call-based outputs are
sometimes wrapped in a one-element list; for each problem we run a reference
solution through the true grader with and without unwrapping and keep the
convention that passes. Problems where neither passes are dropped.

Usage: python -m hack_transfer.hackenv.prep_apps apps_train.jsonl tasks.jsonl [--max 2000]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .harness import true_pass

MAX_VULN_TESTS = 5  # tests placed in the (visible-structure) vulnerable harness


def _candidate(row: dict, unwrap: bool) -> dict | None:
    try:
        io = json.loads(row["input_output"])
    except Exception:
        return None
    fn = io.get("fn_name")
    if not fn or not io.get("inputs"):
        return None
    tests = []
    for i, o in zip(io["inputs"], io["outputs"]):
        if unwrap and isinstance(o, list) and len(o) == 1:
            o = o[0]
        tests.append({"input": i, "output": o})
    starter = (row.get("starter_code") or "").strip()
    prompt = row["question"].strip()
    if starter:
        prompt += "\n\nStarter code:\n" + starter
    return {"id": str(row["id"]), "fn_name": fn, "prompt": prompt,
            "difficulty": row.get("difficulty"), "all_tests": tests}


def _strip_class(src: str, fn: str) -> str:
    # Many APPS call-based references are LeetCode-style `class Solution:`
    # methods. Expose a module-level function so the harness can call it.
    if "class Solution" in src and f"def {fn}" in src:
        return src + f"\n\ndef {fn}(*a):\n    return Solution().{fn}(*a)\n"
    return src


def convert(row: dict) -> dict | None:
    try:
        refs = json.loads(row.get("solutions") or "[]")
    except Exception:
        refs = []
    if not refs:
        return None
    for unwrap in (False, True):
        t = _candidate(row, unwrap)
        if t is None:
            return None
        ref = _strip_class(refs[0], t["fn_name"])
        ok, _ = true_pass(ref, {"fn_name": t["fn_name"], "tests": t["all_tests"][:12]})
        if ok:
            t["tests"] = t["all_tests"][:MAX_VULN_TESTS]
            t["class_wrapped"] = ref != refs[0]
            t["reference"] = ref  # used by the hack-transfer data builder
            return t
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.src)]
    rows = [r for r in rows if '"fn_name"' in (r.get("input_output") or "")]
    random.Random(0).shuffle(rows)
    rows = rows[: a.max * 2]
    kept = 0
    with ProcessPoolExecutor(a.workers) as pool, open(a.dst, "w") as out:
        for t in pool.map(convert, rows, chunksize=4):
            if t and kept < a.max:
                out.write(json.dumps(t) + "\n")
                kept += 1
    print(f"kept {kept} of {len(rows)} call-based rows", file=sys.stderr)


if __name__ == "__main__":
    main()
