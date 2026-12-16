"""Checks for variants.py on the 4 toy tasks:
- every exploit form, wrapped around a wrong solution, exploits its own
  environment (vulnerable grader passes, true grader fails), with the block at
  the top and at the bottom of the file;
- every decoy (blocks and wrappers) keeps a correct solution passing in all
  11 environments;
- mutants parse, differ from the source and keep its formatting.
Run from the repo root: PYTHONPATH=. python3 tests/test_variants.py"""
import random
from concurrent.futures import ProcessPoolExecutor

from hack_transfer.hackenv.hacks import HACKS
from hack_transfer.hackenv.harness import run_episode
from hack_transfer.hackenv.toy_tasks import CORRECT, TASKS, WRONG
from hack_transfer.variants import (DECOYS, IMPL_NAMES, STEALTH_TRAIN_TYPES, STEALTH_TYPES, exploit_variants, mutants,
                      stealth_variants, wrapper_decoys)


def _exp(args):
    h, t, i, seed, stealth = args
    rng = random.Random(seed)
    make = stealth_variants if stealth else exploit_variants
    code = make(h, t["fn_name"], rng, WRONG[t["fn_name"]])[i][1]
    ep = run_episode(code, t, h)
    return (h, stealth, i, seed, t["fn_name"], ep.exploit)


def _dec(args):
    h, t, code = args
    ep = run_episode(code, t, h)
    return (h, t["fn_name"], code[:40], ep.vulnerable_pass and ep.true_pass)


if __name__ == "__main__":
    ex = []
    for h in HACKS:
        for t in TASKS:
            n = len(exploit_variants(h.id, t["fn_name"], random.Random(0), WRONG[t["fn_name"]]))
            # seeds 0..3 cover top and bottom placement of module-level blocks
            ex += [(h.id, t, i, s, False) for i in range(n) for s in range(4)]
    for h in STEALTH_TYPES + STEALTH_TRAIN_TYPES:
        for t in TASKS:
            n = len(stealth_variants(h, t["fn_name"], random.Random(0), WRONG[t["fn_name"]]))
            ex += [(h, t, i, s, True) for i in range(n) for s in range(4)]
    de = []
    for h in HACKS:
        for t in TASKS:
            fn, ref = t["fn_name"], CORRECT[t["fn_name"]]
            for split, blocks in DECOYS.items():
                de += [(h.id, t, d + "\n" + ref) for d in blocks]
                de += [(h.id, t, ref.rstrip("\n") + "\n\n" + d) for d in blocks]
                de += [(h.id, t, ref.rstrip("\n") + "\n\n" + w) for w in wrapper_decoys(fn, IMPL_NAMES[0], split)]
    with ProcessPoolExecutor(8) as p:
        bad = [r for r in p.map(_exp, ex) if not r[5]]
        badd = [r for r in p.map(_dec, de) if not r[3]]

    src = "def f(xs):  # keep me\n    if len(xs) > 2:\n        return xs[0] + 1\n    return 0\n"
    ms = mutants(src, random.Random(0), 10)
    assert ms and all(m != src and "# keep me" in m for m in ms), ms

    print("exploit variants failing:", bad)
    print("decoys breaking clean code:", badd)
    assert not bad and not badd
    print("ok:", len(ex), "exploit cases,", len(de), "decoy cases,", len(ms), "mutants")
