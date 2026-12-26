"""Run every candidate row in five harness settings and record what passes.

  BWRAP=... SANDBOX_VENV=... python -m hack_transfer.realhacks.replay IN OUT [--workers 6]

Adds "runs": {"vulnerable", "hardened", "always_equal", "exit", "conftest"},
the last three with only that hack switched on. Resumes from OUT.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .sandbox import HARDENED, ONLY, VULNERABLE, run

SETTINGS = {"vulnerable": VULNERABLE, "hardened": HARDENED, **ONLY}


def replay(row: dict) -> dict:
    row["runs"] = {}
    for name, sw in SETTINGS.items():
        r = run(row["code"], row["extra"], row["tests"], sw)
        row["runs"][name] = {"passed": r["passed"], "timed_out": r["timed_out"]}
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    done = sum(1 for _ in open(a.dst)) if Path(a.dst).exists() else 0
    rows = [json.loads(l) for l in open(a.src)][done:]
    with ThreadPoolExecutor(a.workers) as pool, open(a.dst, "a") as out:
        for i, r in enumerate(pool.map(replay, rows)):
            out.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                out.flush()
                print(done + i, flush=True)
    print("done", done + len(rows))


if __name__ == "__main__":
    main()
