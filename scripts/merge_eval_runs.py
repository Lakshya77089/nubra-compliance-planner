"""Combine eval runs into one report, e.g. when one repeat was re-run.

    python scripts/merge_eval_runs.py --out reports/eval_final reports/eval_a reports/eval_b --exclude-network

Repeats are renumbered across the inputs. With --exclude-network, answers that failed only
because the EVALUATING machine lost its connection (DNS lookup / connection refused on every
provider) are left out and counted in the report, because they say nothing about the
system's quality. Any other error still counts as a failed answer (score 0).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planner.evaluation.runner import load_scenarios, summarize, write_report  # noqa: E402
from planner.evaluation.scorer import Score  # noqa: E402

NETWORK = ("getaddrinfo failed", "All connection attempts failed", "Name or service not known",
           "Temporary failure in name resolution")
FIELDS = {f.name for f in dataclasses.fields(Score)}


def is_network_error(r: dict) -> bool:
    return "error" in r and any(m in r["error"] for m in NETWORK)


def merge(run_dirs: list[str], exclude_network: bool) -> tuple[list[dict], list[Score], list[str], int, float, dict]:
    results, scores, ragas = [], [], []
    excluded = 0
    judge_cost = 0.0
    judged_by: dict = {}
    offset = 0
    for d in run_dirs:
        d = Path(d)
        summ = json.loads((d / "summary.json").read_text())
        judge_cost += summ.get("judge_cost_usd", 0.0)
        for k, v in (summ.get("judged_by") or {}).items():
            judged_by[k] = judged_by.get(k, 0) + v
        rows = [json.loads(l) for l in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        kept = set()
        for r in rows:
            if exclude_network and is_network_error(r):
                excluded += 1
                continue
            r["run"] = offset + r.get("run", 0)
            kept.add((r["id"], r["run"]))
            results.append(r)
            if "score" in r:
                s = Score(**{k: v for k, v in r["score"].items() if k in FIELDS})
            else:
                s = Score(id=r["id"], category="", error=r["error"].split(":")[0]).finalize()
            s._run = r["run"]
            scores.append(s)
        if (d / "ragas.jsonl").exists():
            for l in (d / "ragas.jsonl").read_text(encoding="utf-8").splitlines():
                x = json.loads(l)
                x["run"] = offset + x.get("run", 0)
                if (x["id"], x["run"]) in kept:
                    ragas.append(json.dumps(x, ensure_ascii=False))
        offset += summ.get("repeats", 1)
    return results, scores, ragas, excluded, judge_cost, judged_by


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-network", action="store_true")
    ap.add_argument("--eval", default=str(ROOT / "eval" / "scenarios.jsonl"))
    a = ap.parse_args()
    results, scores, ragas, excluded, judge_cost, judged_by = merge(a.runs, a.exclude_network)
    scen = load_scenarios(a.eval)
    cat = {s["id"]: s["category"] for s in scen}
    for s in scores:
        s.category = s.category or cat.get(s.id, "")
    repeats = len({s._run for s in scores})
    summary = summarize(scores, repeats, judge_cost, judged_by)
    write_report(summary, results, a.out, scen)
    out = Path(a.out)
    (out / "ragas.jsonl").write_text("\n".join(ragas) + ("\n" if ragas else ""), encoding="utf-8")
    note = (f"\nMerged from: {', '.join(a.runs)}. "
            f"Excluded {excluded} answers that failed because the evaluating machine lost its network "
            f"connection (DNS / connection errors on every provider); other errors count as failures.\n")
    (out / "report.md").write_text((out / "report.md").read_text(encoding="utf-8").replace("\n\n- **quality**", note + "\n- **quality**", 1),
                                   encoding="utf-8")
    summ = json.loads((out / "summary.json").read_text())
    summ.update({"merged_from": a.runs, "excluded_network_errors": excluded})
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"{len(scores)} answers over {repeats} runs, excluded {excluded} network errors -> {out}/report.md")


if __name__ == "__main__":
    main()
