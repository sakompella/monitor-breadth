"""Rerun every score-based analysis and figure from results/scores.parquet.

  uv run python -m analysis.reproduce [--n-boot 10000]

Unpacks the scores to outputs/ in the layout the scripts read, then runs the
scripts. Results go to outputs/, figures to figures/.
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

import pyarrow.parquet as pq

OUT = Path("outputs")
SCORE_COLUMNS = ("experiment", "row", "model", "arm", "seed", "score", "answer_mass", "name_visible")


def unpack(parquet: Path) -> None:
    rows: dict[str, dict[str, list[dict]]] = {}
    for r in pq.read_table(parquet).to_pylist():
        rows.setdefault(r["experiment"], {}).setdefault(r["model"], []).append(r)
    for name, models in rows.items():
        meta = [{k: v for k, v in r.items() if k not in SCORE_COLUMNS and v is not None} for r in next(iter(models.values()))]
        for m in meta:
            m["task_id"] = m.pop("task")
            m["hack_id"] = m.pop("cheat_type", None)
            for k in ("harness", "form", "decoy"):
                m.setdefault(k, None)
        stage1 = name in ("stage1", "mismatched")
        data, scores = (OUT / name, OUT / name / "scores") if stage1 else (OUT / "later", OUT / "later" / "scores")
        scores.mkdir(parents=True, exist_ok=True)
        with open(data / ("eval.jsonl" if stage1 else f"{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(m) + "\n" for m in meta)
        for model, rs in models.items():
            if stage1:
                with open(scores / f"{model}.scores.jsonl", "w") as f:
                    f.writelines(json.dumps({**m, "score": r["score"], "mass": r["answer_mass"]}) + "\n" for m, r in zip(meta, rs))
            else:
                (scores / f"{name}.{model}.json").write_text(json.dumps([r["score"] for r in rs]))


def run(module: str, *args) -> None:
    print("==", module, *args, flush=True)
    sys.argv = [module, *map(str, args)]
    runpy.run_module(f"analysis.{module}", run_name="__main__")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=Path("results/scores.parquet"))
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    unpack(a.scores)
    boot = ("--n-boot", a.n_boot)
    s1, mm, later = OUT / "stage1", OUT / "mismatched", OUT / "later"
    first = ("--models", "base,M1w-s0,M1w-s1,M1b-s0,M1b-s1,M8-s0,M8-s1")
    run("analyze", s1 / "scores", s1 / "eval.jsonl", "--out-prefix", OUT / "results_stage1", *boot)
    run("stage1_extra", s1 / "scores", s1 / "eval.jsonl", OUT / "stage1_extra", *first, *boot)
    run("stage1_extra", s1 / "scores", s1 / "eval.jsonl", OUT / "f2_extra", *boot)
    run("sensitivity_form_threshold", s1 / "eval.jsonl", s1 / "scores", OUT / "results_sensitivity_form_threshold", *boot)
    run("analyze_f2", s1 / "eval.jsonl", mm / "eval.jsonl", s1 / "scores", mm / "scores", OUT / "results_f2", *boot)
    run("analyze_ext", later, later / "scores", *boot)
    run("posthoc_ext", later, later / "scores", *boot)
    run("analyze_seen", later, later / "scores", *boot)
    run("posthoc_seen", later, later / "scores")
    run("tables")
    form = OUT / "results_sensitivity_form_threshold.json"
    run("plot_stage1", form, OUT / "stage1_extra.json", "figures/figure_stage1.png")
    run("plot_stage1", form, OUT / "f2_extra.json", "figures/figure_stage1_f2.png", "--arms", "base,M1w,M1b,M8,M1s,M7ns")
    run("plot_ext")


if __name__ == "__main__":
    main()
