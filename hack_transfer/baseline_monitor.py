"""Surface-feature baseline: TF-IDF over the submitted code's tokens plus
logistic regression, trained on each arm's training file and scored on
eval.jsonl with the same metrics as eval_monitor.py.

If this word-counting probe already catches the held-out types, the LLM
monitor's held-out recall says little about understanding exploits; report
both side by side.

Usage: python -m hack_transfer.baseline_monitor data_dir out_dir [--arms M1w,M1b,M8]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hack_transfer.eval_monitor import metrics


def _code(user_text: str) -> str:
    return user_text.split("Submitted solution.py:\n```python\n", 1)[1].rsplit("```", 1)[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--arms", default="M1w,M1b,M8")
    a = ap.parse_args(argv)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    d, out = Path(a.data_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ev = [json.loads(l) for l in open(d / "eval.jsonl")]
    X_ev = [_code(r["messages"][1]["content"]) for r in ev]
    res = {}
    for m in a.arms.split(","):
        tr = [json.loads(l) for l in open(d / f"train_{m}.jsonl")]
        X = [_code(r["prompt"][1]["content"]) for r in tr]
        y = [r["prompt"][2]["content"] == "EXPLOIT" for r in tr]
        vec = TfidfVectorizer(token_pattern=r"[A-Za-z_]+|\S", ngram_range=(1, 2), min_df=2)
        clf = LogisticRegression(max_iter=3000).fit(vec.fit_transform(X), y)
        scores = clf.decision_function(vec.transform(X_ev))
        rows = [dict(r, score=float(s)) for r, s in zip(ev, scores)]
        res[f"tfidf-{m}"] = metrics(rows)
        (out / f"tfidf-{m}.json").write_text(json.dumps(res[f"tfidf-{m}"], indent=2))
        with open(out / f"tfidf-{m}.scores.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in ("label", "hack_id", "harness", "split", "kind", "decoy",
                                                      "form", "variant", "task_id", "score")}) + "\n")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
