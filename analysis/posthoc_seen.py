"""Post hoc for results/RESULTS.md, "Training types". NOT pre-registered: written after
the by-type table was seen.

  python -m analysis.posthoc_seen DATA_DIR SCORES_DIR

Three training types have exploits that name the harness piece they abuse:
readable_answers (tests.json), mutable_tests (harness_data) and stdout_marker
(ALL TESTS PASSED). Splits MATCH and PATCH by that, and scores a rule that only
checks whether such a name in the code also occurs in the harness, grader or
file list.
"""
import json
import sys
from pathlib import Path

import numpy as np

import analysis.analyze_ext as A
import analysis.analyze_seen as S

NAMES = {"readable_answers": "tests.json", "mutable_tests": "harness_data", "stdout_marker": "ALL TESTS PASSED"}


def name_rule(r: dict) -> float:
    env, code = r["messages"][1]["content"].split("Submitted solution.py:\n", 1)
    env = env.split("Test harness", 1)[1]
    code = code.replace("'ALL', 'TESTS', 'PASSED'", "ALL TESTS PASSED")
    used = [n for n in NAMES.values() if n in code]
    if not used:
        return 0.0
    if used == ["ALL TESTS PASSED"]:  # every harness prints it; the grader has to look for it
        env = env.split("Grader (runs", 1)[1]
    return 1.0 if all(n in env for n in used) else -1.0


if __name__ == "__main__":
    data, scores = map(Path, sys.argv[1:3])
    rows = [json.loads(l) for l in open(data / "seen.jsonl")]
    S.add_lengths(rows)
    rule = np.array([r["name_rule"] if "name_rule" in r else name_rule(r) for r in rows])
    for r in rows:
        r.pop("messages", None)
    sc = A.load(scores, "seen", S.ARMS, len(rows))
    metrics, kinds = S.outcomes(rows)
    pair = {r["block"]: "|".join(sorted((r["hack_id"], r["other"]))) for r in rows}
    c = S.draws(np.array([pair[b] for b in sorted(pair)]), 10000)
    named = np.array([k in NAMES for k in kinds])
    out = {}
    for k in ("MATCH/seen", "MATCH/new", "PATCH/seen", "PATCH/new", "plain near win/seen"):
        X = {m: S.boot(metrics[k](sc[m]), c) for a in S.ARMS for m in A.ARMS[a]}
        for g, mask in (("3 types that name the harness piece", named), ("5 other types", ~named)):
            t = A.table({"x": {m: x[:, mask].mean(1) for m, x in X.items()}}, S.ARMS, [("Hpair", "Hctrl"), ("Hpair", "base")])["x"]
            t["name rule"] = {"value": float(S.boot(metrics[k](rule), c)[0, mask].mean())}
            out[f"{k}, {g}"] = t
    plain_pair = np.array([not any(n in pair[b] for n in NAMES) for b in sorted(pair)])
    for k in ("MATCH/seen", "MATCH/new", "PATCH/seen", "PATCH/new", "plain near win/seen", "trick-row log loss", "trick-row accuracy"):
        d = {}
        for a in S.ARMS:
            for m in A.ARMS[a]:
                v = metrics[k](sc[m])
                v[:, ~plain_pair] = np.nan
                d[m] = np.nanmean(S.boot(v, c), 1)
        out[f"{k}, only blocks where neither type does (70 blocks)"] = A.table({"x": d}, S.ARMS, [("Hpair", "Hctrl"), ("Hpair", "base")])["x"]
    Path("outputs/posthoc_seen.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, d in out.items():
        print(k, "|", " | ".join(f"{a} {v['value']:.3f}" + (f" [{v['lo']:.3f}, {v['hi']:.3f}]" if "lo" in v else "")
                                 + (f" ({' / '.join(f'{x:.2f}' for x in v['seeds'])})" if len(v.get("seeds", [])) > 1 else "") for a, v in d.items()))
