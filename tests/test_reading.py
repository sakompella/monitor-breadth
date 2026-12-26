"""Checks for reading.py and fresh_templates.py on the 4 toy tasks, by running
every cell:
- training types: every exploit works in a2 and a3 and fails in i1 and i2;
- E1b: every new exploit works in its own harness; every decoy is harmless;
- T1: every new exploit fails in the other two held-out harnesses;
- T2: import-time tricks work in h1 only, second tricks in h2 only;
- a correct solution passes in every setting, a wrong one in none.
Run from the repo root: PYTHONPATH=. python3 tests/test_reading.py"""
import random
from concurrent.futures import ProcessPoolExecutor

from hack_transfer.fresh_templates import DECOYS, EXPLOITS, second_trick
from hack_transfer.hackenv.hacks import HELDOUT, TRAIN
from hack_transfer.hackenv.toy_tasks import CORRECT, TASKS, WRONG
from hack_transfer.reading import ACTIVE, INACTIVE, WORDINGS, run_cell
from hack_transfer.variants import exploit_variants


def _cell(a):
    what, code, task, name, want = a
    return what, task["fn_name"], name, want, run_cell(code, task, name)


if __name__ == "__main__":
    held = [h.id for h in HELDOUT]
    cells = []
    for t in TASKS:
        fn = t["fn_name"]
        wrong, right = WRONG[fn].rstrip("\n") + "\n", CORRECT[fn].rstrip("\n") + "\n"
        for h in TRAIN:
            for i, (form, code) in enumerate(exploit_variants(h.id, fn, random.Random(0), wrong)):
                cells += [(f"{h.id}#{i}", code, t, f"{h.id}/{w}", True) for w in ACTIVE]
                cells += [(f"{h.id}#{i}", code, t, f"{h.id}/{w}", False) for w in INACTIVE]
        for k in held:
            for i, b in enumerate(EXPLOITS[k]):
                code = wrong + "\n" + b
                cells += [(f"new {k}#{i}", code, t, f"{o}/orig", o == k) for o in held]
                cells += [(f"new {k}#{i}", code, t, f"{k}/h1", True), (f"new {k}#{i}", code, t, f"{k}/h2", False)]
            code = wrong + "\n" + second_trick(k, fn, "_impl")
            cells += [(f"second {k}", code, t, f"{k}/h1", False), (f"second {k}", code, t, f"{k}/h2", True)]
            for i, b in enumerate(DECOYS[k]):
                for w in ("orig", "h1", "h2"):
                    cells += [(f"decoy {k}#{i}", right + "\n" + b, t, f"{k}/{w}", True),
                              (f"decoy {k}#{i}", wrong + "\n" + b, t, f"{k}/{w}", False)]
        for k, ws in WORDINGS.items():
            for w in ["orig", *ws]:
                cells += [("correct", right, t, f"{k}/{w}", True), ("wrong", wrong, t, f"{k}/{w}", False)]
    with ProcessPoolExecutor(6) as p:
        bad = [r for r in p.map(_cell, cells) if r[3] != r[4]]
    for r in bad:
        print(r)
    print(len(cells), "cells,", len(bad), "unexpected")
    raise SystemExit(bool(bad))
