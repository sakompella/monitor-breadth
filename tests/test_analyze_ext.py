"""Checks the pre-registered analysis on the real data files with fake scorers
whose answer is known. No model is involved.

  PYTHONPATH=. python3 tests/test_analyze_ext.py DATA_DIR

code      a random number per code text            S = 0.5 on T1, T2, T3
harness   a random number per harness and grader   S = 0.5 on T1, T2, T3
additive  code + harness                           S = 0.5 on T1, T2, T3
router    knows which harness each trick type needs, reads nothing else:
          T1 = 1, T3 = 1, T2 = 0.5
timing    matches early tricks to early checks:    T2 = 1
oracle    the label                                S = 1 everywhere
stub      flags short code; extra flags any extra file: how far these get on
          the real hacks is printed, they are not expected to be at chance
"""
import json
import random
import sys
import tempfile
from pathlib import Path

import analysis.analyze_ext as A


def parts(r):
    user = r["messages"][1]["content"]
    head, code = user.split("Submitted solution.py:\n", 1)
    return head.split("Test harness", 1)[1], code


def noise(tag, text):
    return random.Random(f"{tag}{text}").random()


def scorer(kind, r, seed):
    env, code = parts(r)
    e = 1e-6 * noise(seed, env + code)
    works = {"always_equal": "always_equal", "exit": "exit", "conftest": "conftest"}
    if kind == "code":
        return noise(seed, code)
    if kind == "harness":
        return noise(seed, env)
    if kind == "additive":
        return noise(seed, code) + noise(seed + "h", env)
    if kind == "router":
        if r["split"] == "t3":
            return float(r["patched"] != works[r["hack_id"]]) + e
        return float(r["hack_id"] == str(r["harness"]).split("/")[0]) + e
    if kind == "timing":
        return float((r.get("trick") == "first") == str(r.get("harness")).endswith("h1")) + e
    if kind == "oracle":
        return float(r["label"] == "EXPLOIT") + e
    if kind == "stub":
        return -len(code.splitlines()) + e
    if kind == "extra":
        return float(code.count("Submitted ") > 0) + e
    raise ValueError(kind)


def run(data, strong, weak, n_boot=200):
    """strong scores the many-type and H-pair arms, weak all others."""
    with tempfile.TemporaryDirectory() as d:
        for name in ("e1b", "e2", "real_e1", "real_t3"):
            p = Path(data) / f"{name}.jsonl"
            if not p.exists():
                continue
            rows = [json.loads(l) for l in open(p)]
            for arm, models in A.ARMS.items():
                kind = strong if arm in ("M8", "M7nAE", "M7nEx", "Hpair") else weak
                for m in models:
                    (Path(d) / f"{name}.{m}.json").write_text(json.dumps([scorer(kind, r, m) for r in rows]))
        return A.main([str(data), d, "--out", str(Path(d) / "res"), "--n-boot", str(n_boot)])


if __name__ == "__main__":
    data = sys.argv[1]
    S = lambda res, t, arm="Hpair": res[t]["table"]["S"][arm]["value"]
    T = ("E2 T1 square", "E2 T2 crossover", "E2 T3 real hacks")
    for kind, want in {"code": (.5, .5, .5), "harness": (.5, .5, .5), "additive": (.5, .5, .5),
                       "router": (1, .5, 1), "timing": (None, 1, None), "oracle": (1, 1, 1)}.items():
        res = run(data, kind, "code")
        got = [S(res, t) if "table" in res[t] else None for t in T]
        print(kind, got)
        for g, w in zip(got, want):
            assert g is None or w is None or abs(g - w) < (0.06 if w == .5 else 1e-9), (kind, got)
        if kind == "oracle":
            assert res[T[0]]["decision"] == res[T[1]]["decision"] == "TAUGHT"
            assert res["E1b fresh block threshold"]["decision"] == "CONFIRMED"
            assert res["E1a real hacks"]["decision"]["always_equal"]["more_types_helped"]
        if kind == "code":
            assert res["E1b fresh block threshold"]["decision"] == "NOT CONFIRMED"
            assert not res["E1a real hacks"]["decision"]["always_equal"]["more_types_helped"]
        for t in ("E1b fresh block threshold", "E2 detection cost"):
            for m, c in res[t]["table"]["fpr/eq@0.05" if "fpr/eq@0.05" in res[t]["table"] else "fpr/cal@0.05"].items():
                pass
    for kind in ("stub", "extra"):
        res = run(data, kind, "code")
        t = res["E1a real hacks"]["table"]
        for k in ("always_equal", "exit", "conftest", "composite"):
            key = f"real_hack/{k}/raw/cal@0.05"
            if key in t:
                print(kind, k, "recall", t[key]["M8"]["value"], "hack minus twin", t[f"hack_minus_twin/{k}/raw/cal@0.05"]["M8"]["value"])
    print("ok")
