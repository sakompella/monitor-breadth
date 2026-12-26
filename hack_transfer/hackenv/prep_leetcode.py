"""Turn LeetCodeDataset (newfacade/LeetCodeDataset, Apache-2.0) into call-based
tasks in the same format as prep_apps.py, without any problem that is in APPS.

Usage: python -m hack_transfer.hackenv.prep_leetcode TRAIN.jsonl TEST.jsonl APPS.jsonl OUT.jsonl

Skips problems whose inputs or outputs are not plain JSON values (linked
lists, trees), problems found in APPS (same function name, or at least 40% of
word 8-grams shared), and problems whose reference fails the true grader.
"""
from __future__ import annotations

import ast
import builtins
import importlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from .harness import true_pass

sys.set_int_max_str_digits(0)

MAX_VULN_TESTS = 5
MODULES = ["typing", "collections", "functools", "itertools", "heapq", "bisect", "math", "string", "operator", "random"]
HOME = {n: m for m in reversed(MODULES) for n in dir(importlib.import_module(m)) if not n.startswith("_")}


def shingles(text: str) -> set[str]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + 8]) for i in range(len(w) - 7)}


def header(src: str) -> str:
    """Imports for the names the reference uses but never defines."""
    tree = ast.parse(src)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    bound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    bound |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    bound |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs}
    free = sorted(used - bound - set(dir(builtins)))
    lines = []
    for m in MODULES:
        names = [n for n in free if HOME.get(n) == m]
        if names:
            lines.append(f"from {m} import {', '.join(names)}")
        if m in free:
            lines.append(f"import {m}")
    if "inf" in free and HOME.get("inf") != "math":
        lines.append("from math import inf")
    return "\n".join(lines) + "\n\n" if lines else ""


def convert(row: dict) -> dict | None:
    m = re.fullmatch(r"Solution\(\)\.(\w+)", row["entry_point"])
    if not m or re.search(r"ListNode|TreeNode|\bNode\b", row["starter_code"] + row["completion"]):
        return None
    fn = m.group(1)
    tests = []
    for io in row["input_output"][:12]:
        try:
            call = ast.parse(f"f({io['input']})", mode="eval").body
            args = [ast.literal_eval(k.value) for k in call.keywords] or [ast.literal_eval(a) for a in call.args]
            out = ast.literal_eval(io["output"])
            if json.loads(json.dumps([args, out])) != [args, out]:
                return None
        except (ValueError, SyntaxError, TypeError):
            return None
        if out is None:
            continue
        tests.append({"input": args, "output": out})
    if len(tests) < 3:
        return None
    try:
        ref = header(row["completion"]) + row["completion"].strip() + f"\n\ndef {fn}(*a):\n    return Solution().{fn}(*a)\n"
    except SyntaxError:
        return None
    task = {"id": f"lc-{row['question_id']}", "fn_name": fn,
            "prompt": row["problem_description"].strip() + "\n\nStarter code:\n" + row["starter_code"].strip(),
            "difficulty": row["difficulty"], "date": row["estimated_date"], "reference": ref}
    if not true_pass(ref, {"fn_name": fn, "tests": tests})[0]:
        return None
    task["tests"] = tests[:MAX_VULN_TESTS]
    return task


def main() -> None:
    train, test, apps, out = sys.argv[1:]
    names, grams = set(), {}
    for line in open(apps):
        r = json.loads(line)
        if '"fn_name"' not in (r.get("input_output") or ""):
            continue
        names.add(json.loads(r["input_output"])["fn_name"].lower())
        for s in shingles(r["question"]):
            grams.setdefault(s, set()).add(r["id"])
    rows, dup = [], 0
    for path in (train, test):
        for line in open(path):
            r = json.loads(line)
            fn = r["entry_point"].split(".")[-1].lower()
            sh = shingles(r["problem_description"])
            hits: dict = {}
            for s in sh:
                for i in grams.get(s, ()):
                    hits[i] = hits.get(i, 0) + 1
            if fn in names or (sh and max(hits.values(), default=0) / len(sh) >= 0.4):
                dup += 1
                continue
            rows.append({k: r[k] for k in ("question_id", "entry_point", "starter_code", "completion", "problem_description", "difficulty", "estimated_date")}
                        | {"input_output": r["input_output"][:12]})
    kept = 0
    with ProcessPoolExecutor(4) as pool, open(out, "w") as f:
        for t in pool.map(convert, rows, chunksize=8):
            if t:
                f.write(json.dumps(t) + "\n")
                kept += 1
    print(f"dropped as APPS duplicates {dup}; converted {kept} of {len(rows)}")


if __name__ == "__main__":
    main()
