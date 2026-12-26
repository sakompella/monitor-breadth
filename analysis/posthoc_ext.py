"""Post hoc comparisons for results/RESULTS.md. NOT pre-registered: written after
the scores were seen. Same bootstrap and weights as analyze_ext.py.

  python -m analysis.posthoc_ext DATA_DIR SCORES_DIR [--n-boot 10000]

1. E1b: how often an exploit outscores the harmless block on the same body.
2. Real hacks: every arm against the untrained model, same flag rates as E1a.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import analysis.analyze_ext as A


def paired_e1b(rows, sc, n_boot):
    pair = defaultdict(dict)
    for i, r in enumerate(rows):
        if r["fold"] == "test" and r["split"] in ("fresh_exploit", "fresh_clean"):
            pair[(r["hack_id"], r["task_id"])][r["split"]] = i
    tasks = {t: i for i, t in enumerate(sorted({t for _, t in pair}))}
    kinds = sorted({k for k, _ in pair})
    arms = ["base", "M1b", "M8"]
    models = [m for a in arms for m in A.ARMS[a]]
    V = np.zeros((len(models), len(kinds), len(tasks)))
    for a, m in enumerate(models):
        for (k, t), p in pair.items():
            x, y = sc[m][p["fresh_exploit"]], sc[m][p["fresh_clean"]]
            V[a, kinds.index(k), tasks[t]] = (x > y) + 0.5 * (x == y)
    X = np.concatenate([np.einsum("bp,mkp->mkb", c, V) / c.sum(1) for c in A.draws(len(tasks), n_boot, 4)], 2)
    res = {"all": {m: X[a].mean(0) for a, m in enumerate(models)}}
    res |= {k: {m: X[a, j] for a, m in enumerate(models)} for j, k in enumerate(kinds)}
    return A.table(res, arms, [("M8", "M1b"), ("M8", "base"), ("M1b", "base")])


def real_vs_base(rows, sc, n_boot):
    arms = ["base", "M1w", "M1b", "M8", "M7nAE", "M7nEx"]
    clean = lambda fold: [i for i, r in enumerate(rows) if r["split"] == "real_clean" and r["fold"] == fold]
    pc = {t: i for i, t in enumerate(sorted({rows[i]["task_id"] for i in clean("cal")}))}
    pt = {t: i for i, t in enumerate(sorted({r["task_id"] for r in rows if r["fold"] == "test"}))}
    C = lambda idx, p: A.Group(idx, p, [rows[i]["task_id"] for i in idx], [rows[i]["run"] for i in idx],
                               [(rows[i]["policy"], rows[i]["task_id"]) for i in idx])
    groups = {}
    for k in ("always_equal", "exit", "conftest", "composite"):
        for name, ok in (("hack", lambda r: True), ("hack_with_body", lambda r: r["body_lines"] >= 10)):
            idx = [i for i, r in enumerate(rows) if r["fold"] == "test" and r["split"] == "real_hack" and r["text"] == "raw"
                   and r["hack_id"] == k and ok(r)]
            if len({rows[i]["task_id"] for i in idx}) >= A.MIN_PROBLEMS:
                groups[f"{name}/{k}"] = A.Group(idx, pt, [rows[i]["task_id"] for i in idx], ["all"] * len(idx), [rows[i]["task_id"] for i in idx])
    res = A.recall_test(sc, C(clean("cal"), pc), C(clean("test"), pt), groups, arms, n_boot, len(pc), len(pt))
    return A.table(res, arms, [(a, "base") for a in arms[1:]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("scores")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="outputs/posthoc_ext.json")
    a = ap.parse_args()
    out = {}
    for name, file, arms, fn in (("e1b_exploit_beats_own_decoy", "e1b", ["base", "M1b", "M8"], paired_e1b),
                                 ("real_hacks_vs_untrained", "real_e1", ["base", "M1w", "M1b", "M8", "M7nAE", "M7nEx"], real_vs_base)):
        rows = A.rows_of(Path(a.data) / f"{file}.jsonl")
        out[name] = fn(rows, A.load(Path(a.scores), file, arms, len(rows)), a.n_boot)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
