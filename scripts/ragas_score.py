"""Re-score a finished eval run with RAGAS (optional; not the main metric, see README).

    pip install -r requirements-ragas.txt        # separate venv recommended (~580 MB)
    python scripts/ragas_score.py reports/eval_final --run 0
    -> reports/ragas_eval_final/{results.jsonl, summary.json, report.md}

Inputs come from the eval run, so no answer is regenerated:
- results.jsonl gives each answer; its claims are rendered with ragas_response()
  (no quotes, no open questions; older ragas.jsonl exports used the keyword text);
- ragas.jsonl gives the exact chunks the drafting model saw, and the reference
  (the scenario's key points).

Metrics (RAGAS 0.4 collections API):
- faithfulness: share of the answer's statements supported by the retrieved contexts
  (2 judge calls). Our own hallucination rate checks each *quote*; this checks the
  *wording* of each step, so it catches claims that go beyond their quote.
- context_recall: share of reference statements attributable to the contexts (1 call).
  Not meaningful for "unsettled" scenarios (their reference says the documents are silent),
  so the headline mean leaves them out.

The judge is a model id from config/models.yaml (default: the first evaluation.judge_model),
OpenAI-compatible only. Calls are sequential and paced by the model's requests_per_minute.
Re-running resumes: rows already in results.jsonl are skipped; failed rows are retried.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # ragas sends usage telemetry otherwise

from planner.config import load_models, load_pipeline  # noqa: E402
from planner.evaluation.ragas_text import ragas_response  # noqa: E402

METRICS = ("faithfulness", "context_recall")


def load_env(path: Path) -> None:
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_samples(eval_dir: Path, run: int | None) -> list[dict]:
    answers = {}
    for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("response"):
            answers[(r["id"], r.get("run", 0))] = r
    samples = []
    for line in (eval_dir / "ragas.jsonl").read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        key = (x["id"], x.get("run", 0))
        if key not in answers or (run is not None and key[1] != run):
            continue
        r = answers[key]
        samples.append({**x, "response": ragas_response(r["response"]),
                        "category": r["score"].get("category"),
                        "our_quality": r["score"].get("quality"),
                        "our_hallucination": r["score"].get("hallucination_rate")})
    return samples


def judge_llm(model_id: str):
    import instructor  # noqa: F401  (ragas dependency)
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    m = load_models()[model_id]
    if m.api != "openai":
        sys.exit(f"judge {model_id}: only OpenAI-compatible models are supported here")
    key = m.api_key().split(",")[0].strip()
    if not key:
        sys.exit(f"judge {model_id}: {m.api_key_env} is not set")
    client = AsyncOpenAI(base_url=m.base_url, api_key=key, max_retries=6, timeout=m.timeout_s)
    return llm_factory(m.model, provider="openai", client=client, max_tokens=8000), m


async def score_all(samples: list[dict], out_file: Path, llm, pause_s: float) -> None:
    from ragas.metrics.collections import ContextRecall, Faithfulness

    metrics = {"faithfulness": Faithfulness(llm=llm), "context_recall": ContextRecall(llm=llm)}
    done = set()
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if all(r.get(k) is not None for k in METRICS):
                done.add((r["id"], r["run"]))
    kept = [l for l in (out_file.read_text(encoding="utf-8").splitlines() if out_file.exists() else [])
            if (json.loads(l)["id"], json.loads(l)["run"]) in done]
    out_file.write_text("".join(l + "\n" for l in kept), encoding="utf-8")  # drop failed rows: retry them

    for s in samples:
        if (s["id"], s.get("run", 0)) in done:
            continue
        row = {k: s.get(k) for k in ("id", "run", "category", "our_quality", "our_hallucination")}
        args = {"faithfulness": dict(user_input=s["user_input"], response=s["response"],
                                     retrieved_contexts=s["retrieved_contexts"]),
                "context_recall": dict(user_input=s["user_input"], retrieved_contexts=s["retrieved_contexts"],
                                       reference=s["reference"])}
        t = time.time()
        for name, metric in metrics.items():
            try:
                v = (await metric.ascore(**args[name])).value
                row[name] = None if v is None or v != v else float(v)  # NaN: nothing to judge
            except Exception as e:  # judge failure (rate limit, bad JSON): recorded, retried next run
                row[name] = None
                row[f"{name}_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            await asyncio.sleep(pause_s)
        row["seconds"] = round(time.time() - t, 1)
        print(json.dumps(row), flush=True)
        with out_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def summarise(rows: list[dict], judge: str, eval_dir: Path) -> tuple[dict, str]:
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 3) if xs else None

    answerable = [r for r in rows if r["category"] != "unsettled"]
    summary = {
        "eval_run": str(eval_dir.as_posix()), "judge": judge, "n": len(rows),
        "faithfulness": mean(r.get("faithfulness") for r in rows),
        "context_recall_answerable": mean(r.get("context_recall") for r in answerable),
        "context_recall_all": mean(r.get("context_recall") for r in rows),
        "failed": sum(1 for r in rows if any(r.get(k) is None for k in METRICS)),
        "by_category": {},
    }
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        summary["by_category"][cat] = {"n": len(rs), "faithfulness": mean(r.get("faithfulness") for r in rs),
                                       "context_recall": mean(r.get("context_recall") for r in rs)}
    fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    md = [f"# RAGAS re-score of `{summary['eval_run']}`", "",
          f"Judge: `{judge}`. {summary['n']} answers, {summary['failed']} with a failed judge call.", "",
          "| Metric | Mean |", "|---|---|",
          f"| Faithfulness (step wording supported by the contexts) | {fmt(summary['faithfulness'])} |",
          f"| Context recall, answerable scenarios | {fmt(summary['context_recall_answerable'])} |",
          f"| Context recall, all (unsettled have no supporting context by design) | {fmt(summary['context_recall_all'])} |",
          "", "| Category | n | Faithfulness | Context recall |", "|---|---|---|---|"]
    md += [f"| {c} | {v['n']} | {fmt(v['faithfulness'])} | {fmt(v['context_recall'])} |"
           for c, v in summary["by_category"].items()]
    md += ["", "| Scenario | Run | Category | Faithfulness | Context recall | Our quality | Our hallucination |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| {r['id']} | {r['run']} | {r['category']} | {fmt(r.get('faithfulness'))} | {fmt(r.get('context_recall'))} "
           f"| {fmt(r.get('our_quality'))} | {fmt(r.get('our_hallucination'))} |"
           for r in sorted(rows, key=lambda r: (r["id"], r["run"]))]
    return summary, "\n".join(md) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("eval_dir", type=Path, help="an eval report folder with results.jsonl and ragas.jsonl")
    p.add_argument("--run", type=int, default=None, help="score only this repeat (default: all)")
    p.add_argument("--judge", default=None, help="model id from models.yaml (default: first evaluation.judge_model)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", type=Path, default=None, help="default: reports/ragas_<eval folder name>")
    a = p.parse_args()

    load_env(ROOT / ".env")
    judge = a.judge
    if judge is None:
        cfg = load_pipeline().get("evaluation", {}).get("judge_model")
        judge = cfg[0] if isinstance(cfg, list) and cfg else cfg
    if not judge:
        sys.exit("no judge model: pass --judge <model id>")
    samples = load_samples(a.eval_dir, a.run)[: a.limit]
    if not samples:
        sys.exit(f"no answers found in {a.eval_dir}")
    out = a.out or ROOT / "reports" / f"ragas_{a.eval_dir.name}"
    out.mkdir(parents=True, exist_ok=True)

    llm, m = judge_llm(judge)
    pause = 60.0 / max(1, m.limits.requests_per_minute)
    print(f"scoring {len(samples)} answers with {judge}; ~{len(samples) * 3} judge calls", flush=True)
    asyncio.run(score_all(samples, out / "results.jsonl", llm, pause))

    rows = [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    summary, md = summarise(rows, judge, a.eval_dir)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
