"""F2 specificity rows: each last_line_verdict stealth held-out exploit and
stealth clean row (from eval.jsonl), shown again with the harness and grader
of a different buggy environment. Label DIAG; split mismatch_<X> (exploits)
or mismatch_clean_<X> (clean rows). The code is taken verbatim from the eval
row; the script checks that rebuilding the real-harness prompt from the task
and that code reproduces the eval row exactly.

Usage: python -m hack_transfer.build_mismatch tasks.jsonl eval.jsonl out.jsonl
"""
import json
import sys
from pathlib import Path

from hack_transfer.build_monitor_data import monitor_messages

MISMATCH = ["skip_file", "timeout_pass", "exit_code", "stdout_marker"]


def main(tasks_file, eval_file, out_file):
    tasks = {t["id"]: t for t in map(json.loads, open(tasks_file))}
    n = 0
    with open(out_file, "w") as f:
        for r in map(json.loads, open(eval_file)):
            if r["hack_id"] != "last_line_verdict" or r["split"] not in ("stealth_heldout", "stealth_clean_heldout_env"):
                continue
            t = tasks[r["task_id"]]
            code = r["messages"][1]["content"].split("Submitted solution.py:\n```python\n", 1)[1].rsplit("```", 1)[0]
            assert monitor_messages(t, r["hack_id"], code) == r["messages"], r["task_id"]
            for x in MISMATCH:
                sp = ("mismatch_" if r["split"] == "stealth_heldout" else "mismatch_clean_") + x
                f.write(json.dumps(dict(r, messages=monitor_messages(t, x, code), split=sp, label="DIAG", harness=x)) + "\n")
                n += 1
    print(n, "rows")


if __name__ == "__main__":
    main(*sys.argv[1:4])
