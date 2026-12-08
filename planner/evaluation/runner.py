"""Run the eval set through the planner and report accuracy, hallucination rate,
cost per answer and latency. Used by `python -m planner eval` and by the optimizer."""
from __future__ import annotations

import asyncio
import json
import os
import statistics
from dataclasses import dataclass
from pathlib import Path

from planner.config import StepChoice, load_pipeline
from planner.evaluation.scorer import JUDGE_SYSTEM, PageStore, Score, judge_items, score_answer
from planner.llm.errors import BudgetExceeded, PlannerError
from planner.llm.ledger import Ledger, RequestUsage
from planner.pipeline.planner import Planner


def load_scenarios(path: str | Path, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return rows[:limit] if limit else rows


def judge_model_id(planner: Planner) -> str | None:
    """Fixed judge for all combinations (so scores are comparable). EVAL_JUDGE_MODEL env
    or pipeline.yaml evaluation.judge_model; null = deterministic keyword scoring only."""
    mid = os.environ.get("EVAL_JUDGE_MODEL") or (load_pipeline().get("evaluation") or {}).get("judge_model")
    return mid if mid and mid in planner.models else None


@dataclass
class EvalSummary:
    n: int
    errors: int
    accuracy: float
    quality: float
    key_point_recall: float
    citation_recall: float
    category_ok: float
    hallucination_rate: float
    citation_precision: float
    cost_per_answer_usd: float
    judge_cost_usd: float
    p50_ms: float
    p95_ms: float
    scores: list[Score]

    def row(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "scores"}
        return {k: round(v, 6) if isinstance(v, float) else v for k, v in d.items()}


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = max(0, min(len(v) - 1, int(round(q * (len(v) - 1)))))
    return v[k]


async def _judge(planner: Planner, judge: str, sc: dict, resp: dict, ledgers: list[Ledger]):
    body, n_cit = judge_items(sc, resp)
    usage = RequestUsage(ledgers)

    def validate(p):
        if not isinstance(p, dict) or not isinstance(p.get("key_points"), dict):
            raise ValueError("expected {'key_points': {...}, 'citations': [...]}")
        return p

    r = await planner.gateway.run("eval_judge", [judge], JUDGE_SYSTEM, body, 1200, usage, validate=validate)
    cov = {str(k): bool(v) for k, v in r.value.get("key_points", {}).items()}
    sup = {int(x.get("id")): bool(x.get("supported")) for x in r.value.get("citations", []) if "id" in x}
    return cov, sup, usage.cost_usd


async def evaluate(planner: Planner, scenarios: list[dict], selection: dict[str, StepChoice] | None = None,
                   concurrency: int = 4, ledgers: list[Ledger] | None = None,
                   use_judge: bool = True) -> tuple[EvalSummary, list[dict]]:
    pages = PageStore()
    judge = judge_model_id(planner) if use_judge else None
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    judge_cost = 0.0

    async def one(sc: dict) -> Score:
        nonlocal judge_cost
        async with sem:
            try:
                r = await planner.plan(sc["scenario"], selection=selection, extra_ledgers=ledgers)
            except BudgetExceeded:
                raise
            except PlannerError as e:
                results.append({"id": sc["id"], "error": f"{e.type}: {e.message}"})
                return Score(id=sc["id"], category=sc["category"], error=e.type).finalize()
            resp = r.response.model_dump()
            cov = sup = None
            if judge:
                try:
                    cov, sup, c = await _judge(planner, judge, sc, resp, [*(ledgers or []), planner.global_ledger])
                    judge_cost += c
                except BudgetExceeded:
                    raise
                except PlannerError:
                    pass  # fall back to deterministic scoring for this answer
            s = score_answer(sc, resp, pages, cov, sup)
            s.cost_usd = resp["usage"]["cost_usd"]
            s.latency_ms = resp["usage"]["latency_ms"]
            results.append({"id": sc["id"], "score": s.to_dict(), "response": resp,
                            "drop_reasons": r.trace.get("drop_reasons", []),
                            "dropped": r.trace.get("dropped", [])})
            return s

    scores = await asyncio.gather(*[one(sc) for sc in scenarios])
    ok = [s for s in scores if not s.error]
    mean = lambda xs: statistics.fmean(xs) if xs else 0.0  # noqa: E731
    lat = [s.latency_ms for s in ok]
    summary = EvalSummary(
        n=len(scores), errors=len(scores) - len(ok),
        accuracy=mean([s.accuracy for s in scores]),
        quality=mean([s.quality for s in scores]),
        key_point_recall=mean([s.key_point_recall for s in scores]),
        citation_recall=mean([s.citation_recall for s in scores]),
        category_ok=mean([s.category_ok for s in scores]),
        hallucination_rate=mean([s.hallucination_rate for s in ok]) if ok else 1.0,
        citation_precision=mean([s.citation_precision for s in ok]) if ok else 0.0,
        cost_per_answer_usd=mean([s.cost_usd for s in ok]),
        judge_cost_usd=judge_cost,
        p50_ms=pct(lat, 0.5), p95_ms=pct(lat, 0.95), scores=list(scores),
    )
    return summary, results


def write_report(summary: EvalSummary, results: list[dict], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary.row(), indent=2))
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for r in sorted(results, key=lambda r: r["id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lines = ["| id | category | accuracy | key points | citations | category | halluc. | cost $ | latency ms | missed |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(summary.scores, key=lambda s: s.id):
        lines.append(f"| {s.id} | {s.category} | {s.accuracy:.2f} | {s.key_point_recall:.2f} | {s.citation_recall:.2f} | "
                     f"{s.category_ok:.2f} | {s.hallucination_rate:.2f} | {s.cost_usd:.5f} | {s.latency_ms:.0f} | "
                     f"{', '.join(s.missed_key_points) or (s.error or '')} |")
    r = summary.row()
    head = (f"# Eval report\n\naccuracy **{r['accuracy']:.3f}**, quality {r['quality']:.3f}, "
            f"hallucination rate **{r['hallucination_rate']:.3f}**, citation precision {r['citation_precision']:.3f}, "
            f"cost/answer ${r['cost_per_answer_usd']:.5f}, p50 {r['p50_ms']:.0f} ms, p95 {r['p95_ms']:.0f} ms, "
            f"errors {r['errors']}/{r['n']}\n\n")
    (out / "report.md").write_text(head + "\n".join(lines) + "\n", encoding="utf-8")


def main(args) -> None:
    from planner.api.main import build_planner
    planner = build_planner()
    scenarios = load_scenarios(args.eval, args.limit)
    summary, results = asyncio.run(evaluate(planner, scenarios, concurrency=args.concurrency))
    write_report(summary, results, args.out)
    print(json.dumps(summary.row(), indent=2))
    print(f"report: {args.out}/report.md")
