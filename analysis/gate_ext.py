"""Gate for the fresh block set (the plan, E1b): the four gate_v2 rules on
exploit vs harmless block, per held-out harness, with the trained probes
fitted on train_M8 and on train_M1b. All must hold for both.

Usage: python -m analysis.gate_ext E1B.jsonl TRAIN_M8.jsonl TRAIN_M1b.jsonl [--out FILE]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis import gate
from analysis.gate_v2 import THRESH, evaluate_set

ap = argparse.ArgumentParser()
ap.add_argument("eval")
ap.add_argument("m8")
ap.add_argument("m1b")
ap.add_argument("--out")
a = ap.parse_args()
rows = [r for r in map(json.loads, open(a.eval)) if r["split"] in ("fresh_exploit", "fresh_clean") and r["fold"] == "test"]
res = {"thresholds": THRESH}
for arm, train in (("M8", a.m8), ("M1b", a.m1b)):
    res[arm] = evaluate_set(rows, Path(train), "fresh_exploit", "fresh_clean", gate.HELD)
res["checks"] = {f"{arm}/{h}/{k}": res[arm][h][k] <= t for arm in ("M8", "M1b") for h in gate.HELD for k, t in THRESH.items()}
res["pass"] = all(res["checks"].values())
text = json.dumps(res, indent=2)
if a.out:
    Path(a.out).write_text(text + "\n")
print(text)
