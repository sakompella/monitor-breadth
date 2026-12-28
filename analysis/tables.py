"""Per-seed and per-template tables of results/RESULTS.md, from outputs/.

  python -m analysis.tables      (run by analysis.reproduce)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.analyze import threshold
from analysis.analyze_ext import flags, rows_of
from analysis.analyze_ext import threshold as exact_threshold
from analysis.stage1_extra import b_pairs, rank_did

OUT = Path("outputs")


def show(title: str, head: list[str], rows: list[list]) -> list[str]:
    cell = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
    return [f"## {title}", "", "| " + " | ".join(head) + " |", "|---" * len(head) + "|",
            *("| " + " | ".join(map(cell, r)) + " |" for r in rows), ""]


def main() -> None:
    ev = [json.loads(l) for l in open(OUT / "stage1/eval.jsonl")]
    S = {f.name.removesuffix(".scores.jsonl"): np.array([json.loads(l)["score"] for l in open(f)])
         for f in sorted((OUT / "stage1/scores").glob("*.jsonl")) if not f.name.startswith("tfidf")}
    split = np.array([r["split"] for r in ev])
    rows = []
    for m, s in S.items():
        row = [m]
        for p in ("", "stealth_"):
            clean = split == p + "clean_heldout_env"
            t = threshold(s, clean, np.ones(len(s)))
            row += [float((s[split == p + "heldout"] > t).mean()), float((s[clean] > t).mean())]
        rows.append(row)
    text = show("Held-out cheats caught per seed", ["model", "names visible", "false alarms", "names hidden", "false alarms"], rows)

    pick = lambda P: [p for p in P if p[2] == "last_line_verdict" and p[3] == "block"]
    pe = pick(b_pairs(ev, "stealth_heldout", "wrong_harness", False))
    pc = pick(b_pairs(ev, "stealth_clean_heldout_env", "wrong_harness_clean", True))
    arms = defaultdict(list)
    for m in S:
        arms[m.split("-s")[0]].append(m)
    rows = []
    for v in sorted({ev[p[0]]["variant"] for p in pe}):
        sel = [p for p in pe if ev[p[0]]["variant"] == v]
        rows.append([v, len(sel), *(float(np.mean([rank_did([S[m][p[0]] - S[m][p[1]] for p in sel], [S[m][p[0]] - S[m][p[1]] for p in pc])
                                                   for m in ms])) for ms in arms.values())])
    text += show("did_auc on last_line_verdict block rows, by template", ["template", "rows", *arms], rows)

    ev = rows_of(OUT / "later/e1b.jsonl")
    groups = defaultdict(list)
    for i, r in enumerate(ev):
        groups["cal" if r["fold"] == "cal" else (r["split"], r["hack_id"], r["variant"])].append(i)
    seeds = {"base": ["base"], "M1b": ["M1b-s2", "M1b-s3", "M1b-s4"], "M8": ["M8-s2", "M8-s3", "M8-s4"]}

    def rate(arm: str, key: tuple) -> float:
        out = []
        for m in seeds[arm]:
            s = np.array(json.loads((OUT / f"later/scores/e1b.{m}.json").read_text()))
            t, f = exact_threshold(s[groups["cal"]], np.ones((1, len(groups["cal"]))), 0.05)
            out.append(flags(s[groups[key]], t, f).mean())
        return float(np.mean(out))

    rows = [[f"{h} {v}", len(groups["fresh_exploit", h, v]), *(rate(a, ("fresh_exploit", h, v)) for a in seeds),
             rate("M8", ("fresh_bugfree", h, v)), rate("M8", ("fresh_clean", h, v))]
            for h, v in sorted({(r["hack_id"], r["variant"]) for r in ev})]
    text += show("E1b by template", ["template", "rows", *seeds, "M8, bug-free harness", "M8, its decoy"], rows)
    (OUT / "tables.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
