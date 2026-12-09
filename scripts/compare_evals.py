"""Paired comparison of two eval runs (e.g. before / after a change).

    python scripts/compare_evals.py reports/eval_before reports/eval_after

Both runs must use the same scenarios. For each metric, every scenario's value is averaged
over its repeats, then the per-scenario differences (after - before) are bootstrapped. A
change is called real only if the 95% interval of the mean difference excludes zero;
otherwise the table says "noise".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planner.evaluation.stats import paired_diff, per_scenario_means  # noqa: E402

METRICS = ["quality", "accuracy", "key_point_recall", "citation_recall", "category_ok",
           "hallucination_rate", "cost_usd"]


def load(run_dir: str) -> list[dict]:
    with open(Path(run_dir) / "results.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def compare(a_rows: list[dict], b_rows: list[dict], metrics: list[str] = METRICS) -> list[dict]:
    out = []
    for m in metrics:
        a = per_scenario_means((r["id"], r["score"][m]) for r in a_rows if "score" in r)
        b = per_scenario_means((r["id"], r["score"][m]) for r in b_rows if "score" in r)
        d = paired_diff(a, b)
        d["metric"] = m
        out.append(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    a = ap.parse_args()
    rows = compare(load(a.before), load(a.after))
    print(f"{'metric':20} {'mean diff':>10} {'95% interval':>22}  better/worse/same  verdict")
    for d in rows:
        lower_is_better = d["metric"] in ("hallucination_rate", "cost_usd")
        verdict = "noise"
        if d["significant"]:
            up = d["mean_diff"] > 0
            verdict = "worse" if up == lower_is_better else "better"
        print(f"{d['metric']:20} {d['mean_diff']:+10.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]  "
              f"{d['better']:>3}/{d['worse']:>3}/{d['same']:>3}        {verdict}")
    print(f"\n{rows[0]['n']} scenarios paired. 'better/worse' counts scenarios where the value went up/down.")


if __name__ == "__main__":
    main()
