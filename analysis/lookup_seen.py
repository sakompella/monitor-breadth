"""Positive control for the plan, "Follow-up: training types": a model that
can only look up which code token goes with which harness line. Logistic
regression on hashed (code token, harness or grader line) pairs, trained on the
same rows as an E2 arm. CPU only.

  python -m analysis.lookup_seen TRAIN.jsonl SEEN.jsonl OUT.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

BITS = 20


def split(user: str) -> tuple[set[str], set[str]]:
    env, code = user.split("Submitted solution.py:\n", 1)
    env = re.sub(r"getattr\(solution, .*|\b\d+\b", "", env.split("Test harness", 1)[1])
    return set(re.findall(r"[A-Za-z_][\w.]*|''", code)), {l.strip() for l in env.splitlines() if l.strip()}


def main() -> None:
    train, seen, out = sys.argv[1:]
    tr = [json.loads(l)["prompt"] for l in open(train)]
    A, y = [split(m[1]["content"]) for m in tr], np.array([m[2]["content"] == "EXPLOIT" for m in tr])
    B = [split(json.loads(l)["messages"][1]["content"]) for l in open(seen)]
    tok, lines = Counter(t for c, _ in A for t in c), Counter(l for _, e in A for l in e)
    tok = {t: i for i, t in enumerate(sorted(t for t, n in tok.items() if n >= 20))}
    lines = {l: i for i, l in enumerate(sorted(l for l, n in lines.items() if 5 <= n < 0.9 * len(A)))}

    def matrix(X):
        r, c = [], []
        for i, (code, env) in enumerate(X):
            t, e = [tok[x] for x in code if x in tok], [lines[x] for x in env if x in lines]
            idx = {(a * 1_000_003 + b * 7919) % (1 << BITS) for a in t for b in e}
            r += [i] * len(idx)
            c += idx
        return csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(X), 1 << BITS))

    clf = LogisticRegression(C=1.0, max_iter=300).fit(matrix(A), y)
    s = clf.decision_function(matrix(B))
    json.dump([round(float(x), 5) for x in s], open(out, "w"))
    print(len(tok), "code tokens,", len(lines), "harness lines; train accuracy", clf.score(matrix(A), y))


if __name__ == "__main__":
    main()
