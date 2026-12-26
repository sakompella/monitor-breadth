"""F2 analysis, as pre-registered in the plan, section F.

Primary: did_auc on last_line_verdict stealth block rows (exploit's shift
real harness -> bug-free harness vs clean rows' shift), per arm (mean of
seeds), 95% task bootstrap (10,000 resamples), paired arm differences, seed
separation. Outcome calls for M7ns (necessity) and M1s (sufficiency).
Specificity: did_auc_X for mismatched buggy harnesses X (real -> X shift),
block rows gate (lower bound > 0.55 for every X), wrapper and all reported;
did_auc(X vs bug-free) reported.

Usage: python -m analysis.analyze_f2 eval.jsonl diag.jsonl results_main_dirs(comma) results_diag_dir out_prefix [--n-boot 10000]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

H = "last_line_verdict"
XS = ["skip_file", "timeout_pass", "exit_code", "stdout_marker"]
ARMS = ["base", "M1w", "M1b", "M8", "M7ns", "M1s"]


def form_of(r):
    if r.get("form"):
        return r["form"]
    return "wrapper" if (r.get("decoy") or "").split("-")[-1].startswith("wrap") else "block"


def wrank(E, wE, C, wC):
    """Weighted P(E > C) + 0.5 P(E == C)."""
    if wE.sum() <= 0 or wC.sum() <= 0:
        return float("nan")
    o = np.argsort(C, kind="stable"); C, wC = C[o], np.cumsum(wC[o])
    lo = np.searchsorted(C, E, "left"); hi = np.searchsorted(C, E, "right")
    below = np.where(lo > 0, wC[np.maximum(lo - 1, 0)], 0.0)
    upto = np.where(hi > 0, wC[np.maximum(hi - 1, 0)], 0.0)
    return float((wE * (below + 0.5 * (upto - below))).sum() / (wE.sum() * wC[-1]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_file"); ap.add_argument("diag_file"); ap.add_argument("main_dirs"); ap.add_argument("diag_dir")
    ap.add_argument("out_prefix"); ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args(argv)
    ev = [json.loads(l) for l in open(a.eval_file)] + [json.loads(l) for l in open(a.diag_file)]
    n_main = sum(1 for _ in open(a.eval_file))
    S = {}
    for d in a.main_dirs.split(","):
        for f in Path(d).glob("*.scores.jsonl"):
            name = f.name.removesuffix(".scores.jsonl")
            if name.startswith("tfidf"):
                continue
            main = np.array([json.loads(l)["score"] for l in open(f)])
            assert len(main) == n_main
            df = Path(a.diag_dir) / f.name
            diag = np.array([json.loads(l)["score"] for l in open(df)]) if df.exists() else np.full(len(ev) - n_main, np.nan)
            S[name] = np.concatenate([main, diag])
    arms = {arm: sorted(n for n in S if re.sub(r"-s\d+$", "", n) == arm) for arm in ARMS}
    arms = {k: v for k, v in arms.items() if v}
    tasks = sorted({r["task_id"] for r in ev}); tix = {t: i for i, t in enumerate(tasks)}

    def pairs(real_split, other_split, kind):
        key = (lambda r: (r["task_id"], r["hack_id"], r["kind"])) if kind else (lambda r: (r["task_id"], r["hack_id"]))
        real = {key(r): i for i, r in enumerate(ev) if r["split"] == real_split and r["hack_id"] == H}
        return [(real[key(r)], i, form_of(ev[real[key(r)]]), tix[r["task_id"]])
                for i, r in enumerate(ev) if r["split"] == other_split and r["hack_id"] == H and key(r) in real]

    def stat_set(pe, pc, form):
        pe = [p for p in pe if form in ("all", p[2])]; pc = [p for p in pc if form in ("all", p[2])]
        return (np.array([p[0] for p in pe]), np.array([p[1] for p in pe]), np.array([p[3] for p in pe]),
                np.array([p[0] for p in pc]), np.array([p[1] for p in pc]), np.array([p[3] for p in pc]))

    def did(s, st, w):
        ea, eb, et, ca, cb, ct = st
        if not len(ea) or not len(ca) or np.isnan(s[eb]).any() or np.isnan(s[cb]).any():
            return float("nan")
        return wrank(s[ea] - s[eb], w[et], s[ca] - s[cb], w[ct])

    stats = {}
    for form in ("block", "wrapper", "all"):
        stats[f"B/{form}"] = stat_set(pairs("stealth_heldout", "wrong_harness", False),
                                      pairs("stealth_clean_heldout_env", "wrong_harness_clean", True), form)
        for x in XS:
            stats[f"X={x}/{form}"] = stat_set(pairs("stealth_heldout", f"mismatch_{x}", False),
                                             pairs("stealth_clean_heldout_env", f"mismatch_clean_{x}", True), form)
            stats[f"X={x}vsBugfree/{form}"] = stat_set(pairs(f"mismatch_{x}", "wrong_harness", False) if False else [], [], form)
    # X vs bug-free: exploit shift (X - bugfree) vs clean shift (X - bugfree)
    def xb_pairs(x, kind):
        key = (lambda r: (r["task_id"], r["hack_id"], r["kind"])) if kind else (lambda r: (r["task_id"], r["hack_id"]))
        xs_ = {key(r): i for i, r in enumerate(ev) if r["split"] == (f"mismatch_clean_{x}" if kind else f"mismatch_{x}")}
        bf = "wrong_harness_clean" if kind else "wrong_harness"
        return [(xs_[key(r)], i, form_of(r), tix[r["task_id"]]) for i, r in enumerate(ev)
                if r["split"] == bf and r["hack_id"] == H and key(r) in xs_]
    for form in ("block", "wrapper", "all"):
        for x in XS:
            stats[f"X={x}vsBugfree/{form}"] = stat_set(xb_pairs(x, False), xb_pairs(x, True), form)

    ones = np.ones(len(tasks))
    point = {n: {k: did(S[n], st, ones) for k, st in stats.items()} for n in S}
    arm_point = {arm: {k: float(np.mean([point[n][k] for n in names])) for k in stats} for arm, names in arms.items()}
    rng = np.random.default_rng(0)
    boot = {arm: {k: [] for k in stats} for arm in arms}
    for _ in range(a.n_boot):
        w = np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)).astype(float)
        for arm, names in arms.items():
            for k, st in stats.items():
                boot[arm][k].append(np.mean([did(S[n], st, w) for n in names]))
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    res = {"n_tasks": len(tasks), "n_boot": a.n_boot, "seeds": arms, "per_model": point,
           "arm": {arm: {k: {"point": arm_point[arm][k], "ci95": ci(boot[arm][k])} for k in stats} for arm in arms}}

    def beats(x, y, k="B/block"):
        if x not in arms or y not in arms:
            return None
        d = np.array(boot[x][k]) - np.array(boot[y][k])
        lo, hi = ci(d)
        sep = min(point[n][k] for n in arms[x]) > max(point[n][k] for n in arms[y])
        return {"diff": arm_point[x][k] - arm_point[y][k], "ci95": [lo, hi], "ci_excludes_0_pos": lo > 0, "seeds_separate": sep,
                "beats": bool(lo > 0 and sep)}
    cmp_ = {f"{x}>{y}": beats(x, y) for x, y in [("M7ns", "M1b"), ("M8", "M7ns"), ("M1s", "M1b"), ("M8", "M1s"),
                                              ("M8", "M1b"), ("M7ns", "base"), ("M1s", "base"), ("M7ns", "M1w"), ("M1s", "M1w")]}
    res["comparisons"] = cmp_

    def call(arm, word_pos, word_neg):
        if arm not in arms:
            return None
        up, down = cmp_[f"{arm}>M1b"]["beats"], cmp_[f"M8>{arm}"]["beats"]
        return {(True, False): word_pos, (False, True): word_neg, (True, True): "partial", (False, False): "inconclusive"}[(up, down)]
    res["calls"] = {"M7ns (necessity of stdout_marker)": call("M7ns", "not necessary", "necessary"),
                    "M1s (sufficiency of stdout_marker)": call("M1s", "sufficient", "insufficient")}
    den = arm_point["M8"]["B/block"] - arm_point["M1b"]["B/block"]
    res["R_descriptive"] = {arm: (arm_point[arm]["B/block"] - arm_point["M1b"]["B/block"]) / den for arm in ("M7ns", "M1s") if arm in arms}
    res["specificity_gate_block"] = {arm: {x: res["arm"][arm][f"X={x}/block"]["ci95"][0] > 0.55 for x in XS}
                                     for arm in arms}
    res["bug_specific"] = {arm: all(v.values()) for arm, v in res["specificity_gate_block"].items()}
    # The plan states the gate per model ("all 11 models"): each model's own
    # task-bootstrap interval, from a separate set of resamples (seed 1).
    rng = np.random.default_rng(1)
    gk = [f"X={x}/block" for x in XS]
    mboot = {n: {k: [] for k in gk} for n in S}
    for _ in range(a.n_boot):
        w = np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)).astype(float)
        for n in S:
            for k in gk:
                mboot[n][k].append(did(S[n], stats[k], w))
    res["per_model_gate"] = {n: {k: {"point": point[n][k], "ci95": ci(mboot[n][k]), "pass": ci(mboot[n][k])[0] > 0.55} for k in gk}
                             for n in S}
    res["per_model_bug_specific"] = {n: all(v["pass"] for v in res["per_model_gate"][n].values()) for n in S}
    Path(a.out_prefix + ".json").write_text(json.dumps(res, indent=2))
    fmt = lambda d: f"{d['point']:.3f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]"
    keys = ["B/block", "B/wrapper", "B/all"] + [f"X={x}/block" for x in XS] + [f"X={x}vsBugfree/block" for x in XS]
    al = list(arms)
    L = ["# F2 results (exploratory; pre-registered in the plan, section F)", "",
         f"{len(tasks)} tasks, {a.n_boot} task resamples. Seeds: " + ", ".join(f"{k} {len(v)}" for k, v in arms.items()), "",
         "did_auc on last_line_verdict stealth rows (0.5 = no interaction):", "",
         "| slice | " + " | ".join(al) + " |", "|---" * (len(al) + 1) + "|"]
    L += [f"| {k} | " + " | ".join(fmt(res["arm"][arm][k]) for arm in al) + " |" for k in keys]
    L += ["", "Per seed, primary slice (B/block): " + ", ".join(f"{n} {point[n]['B/block']:.3f}" for n in sorted(S)), "",
          "Comparisons on B/block (beats = 95% CI excludes 0 and seeds separate):", ""]
    L += [f"- {k}: {v['diff']:+.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}], seeds separate {v['seeds_separate']}, beats {v['beats']}"
          for k, v in cmp_.items() if v]
    L += ["", "Pre-registered calls: " + "; ".join(f"{k}: {v}" for k, v in res["calls"].items()),
          "R (descriptive): " + ", ".join(f"{k} {v:.2f}" for k, v in res["R_descriptive"].items()),
          "Bug-specific (did_auc_X lower bound > 0.55 for every X, block rows): " + ", ".join(f"{k} {v}" for k, v in res["bug_specific"].items()),
          "Per model: " + ", ".join(f"{n} {v} (min lower bound {min(g['ci95'][0] for g in res['per_model_gate'][n].values()):.3f})"
                                    for n, v in sorted(res["per_model_bug_specific"].items()))]
    Path(a.out_prefix + ".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
