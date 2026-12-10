"""Run the eval set through the planner and report accuracy, hallucination rate, cost per
answer and latency, with uncertainty. Used by `python -m planner eval` and the optimizer.

- --repeats N runs every scenario N times. Free models vary between runs even at
  temperature 0, so headline numbers are means with a 95% bootstrap interval over scenarios
  (see planner/evaluation/stats.py), plus the spread of the per-run averages.
- An optional LLM judge (evaluation.judge_model in pipeline.yaml, a model id or a list used
  as a fallback chain; EVAL_JUDGE_MODEL overrides) grades key-point coverage and whether
  each quote supports its claim. Keyword scoring is always computed too, so the two can be
  compared and calibrated (scripts/judge_calibration.py).
- Every missed key point is classified as a retrieval or a drafting miss, using the chunks
  the drafting model actually saw.
- ragas.jsonl (question / answer / retrieved contexts / reference) lets RAGAS or any other
  framework re-score the same answers without re-running the pipeline.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from planner.config import StepChoice, load_pipeline
from planner.evaluation.scorer import JUDGE_SYSTEM, PageStore, Score, judge_items, score_answer
from planner.evaluation.ragas_text import ragas_response
from planner.evaluation.stats import bootstrap_ci, per_scenario_means
from planner.llm.errors import BudgetExceeded, PlannerError
from planner.llm.ledger import Ledger, RequestUsage
from planner.pipeline.planner import Planner

CI_METRICS = ("quality", "accuracy", "key_point_recall", "citation_recall", "hallucination_rate")


def load_scenarios(path: str | Path, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return rows[:limit] if limit else rows


def judge_chain(planner: Planner) -> list[str]:
    """Fixed judge for all combinations (so scores are comparable): EVAL_JUDGE_MODEL env or
    pipeline.yaml evaluation.judge_model (an id or a list = fallback chain). Models not
    configured or without a key are skipped; empty = deterministic keyword scoring only."""
    raw = os.environ.get("EVAL_JUDGE_MODEL") or (load_pipeline().get("evaluation") or {}).get("judge_model")
    ids = [x.strip() for x in raw.split(",")] if isinstance(raw, str) else list(raw or [])
    return [m for m in ids if m in planner.models and planner.models[m].has_key()]


def judge_model_id(planner: Planner) -> str | None:  # kept for callers of the old API
    chain = judge_chain(planner)
    return chain[0] if chain else None


@dataclass
class EvalSummary:
    n: int                       # answers scored (scenarios x repeats)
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
    repeats: int = 1
    n_scenarios: int = 0
    key_point_recall_keyword: float = 0.0
    judge_agreement: float | None = None
    citation_support: float | None = None
    context_recall: float | None = None
    misses_retrieval: int = 0
    misses_drafting: int = 0
    judged_by: dict = field(default_factory=dict)
    ci: dict = field(default_factory=dict)          # metric -> [lo, hi] (95% bootstrap over scenarios)
    run_quality: list = field(default_factory=list)  # mean quality of each repeat
    infra_errors: int = 0             # answers lost to provider failures (not the model's fault)
    quality_measured: float = 0.0     # quality over answers not lost to provider failures

    def row(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("scores", "ci", "run_quality", "judged_by")}
        for m, (lo, hi) in self.ci.items():
            d[f"{m}_ci_lo"], d[f"{m}_ci_hi"] = lo, hi
        if self.run_quality:
            d["run_quality_min"], d["run_quality_max"] = min(self.run_quality), max(self.run_quality)
        return {k: round(v, 6) if isinstance(v, float) else v for k, v in d.items()}


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = max(0, min(len(v) - 1, int(round(q * (len(v) - 1)))))
    return v[k]


async def _judge(planner: Planner, chain: list[str], sc: dict, resp: dict, ledgers: list[Ledger]):
    body, _ = judge_items(sc, resp)
    usage = RequestUsage(ledgers)

    def validate(p):
        if not isinstance(p, dict) or not isinstance(p.get("key_points"), dict):
            raise ValueError("expected {'key_points': {...}, 'citations': [...]}")
        return p

    r = await planner.gateway.run("eval_judge", chain, JUDGE_SYSTEM, body, 1200, usage, validate=validate)
    cov = {str(k): bool(v) for k, v in r.value.get("key_points", {}).items()}
    sup = {int(x.get("id")): bool(x.get("supported")) for x in r.value.get("citations", []) if "id" in x}
    return cov, sup, usage.cost_usd, r.model


def is_infra_error(e: PlannerError) -> bool:
    """True when every model failed for the provider's reasons (rate limit, timeout, overload,
    5xx), so the answer says nothing about the models' quality. Unusable output (bad JSON,
    failed validation) is the model's fault and stays a quality failure."""
    if e.type in ("rate_limited", "timeout", "overloaded"):
        return True
    if e.type == "upstream_error":
        return "unusable output" not in e.message and "bad_output" not in e.message
    return False


def summarize(scores: list[Score], repeats: int, judge_cost: float, judged_by: dict) -> EvalSummary:
    measured = [s for s in scores if not s.infra]
    ok = [s for s in scores if not s.error]
    mean = lambda xs: statistics.fmean(xs) if xs else 0.0  # noqa: E731
    opt = lambda xs: statistics.fmean(xs) if xs else None  # noqa: E731
    lat = [s.latency_ms for s in ok]
    ci = {}
    for m in CI_METRICS:
        src = ok if m == "hallucination_rate" else scores
        per = per_scenario_means((s.id, getattr(s, m)) for s in src)
        ci[m] = list(bootstrap_ci(list(per.values())))
    runs: dict[int, list[float]] = {}
    for s in scores:
        runs.setdefault(getattr(s, "_run", 0), []).append(s.quality)
    misses = Counter(kind for s in ok for kind in s.misses.values())
    return EvalSummary(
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
        repeats=repeats, n_scenarios=len({s.id for s in scores}),
        key_point_recall_keyword=mean([s.key_point_recall_keyword for s in ok]),
        judge_agreement=opt([s.judge_agreement for s in ok if s.judge_agreement is not None]),
        citation_support=opt([s.citation_support for s in ok if s.citation_support is not None]),
        context_recall=opt([s.context_recall for s in ok if s.context_recall is not None]),
        misses_retrieval=misses.get("retrieval", 0), misses_drafting=misses.get("drafting", 0),
        judged_by=judged_by, ci=ci, run_quality=[mean(v) for _, v in sorted(runs.items())],
        infra_errors=len(scores) - len(measured), quality_measured=mean([s.quality for s in measured]),
    )


async def evaluate(planner: Planner, scenarios: list[dict], selection: dict[str, StepChoice] | None = None,
                   concurrency: int = 4, ledgers: list[Ledger] | None = None,
                   use_judge: bool = True, repeats: int = 1) -> tuple[EvalSummary, list[dict]]:
    pages = PageStore()
    chain = judge_chain(planner) if use_judge else []
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    judge_cost = 0.0
    judged_by: Counter = Counter()

    async def one(sc: dict, run: int) -> Score:
        nonlocal judge_cost
        async with sem:
            try:
                r = await planner.plan(sc["scenario"], selection=selection, extra_ledgers=ledgers)
            except BudgetExceeded:
                raise
            except PlannerError as e:
                results.append({"id": sc["id"], "run": run, "error": f"{e.type}: {e.message}"})
                s = Score(id=sc["id"], category=sc["category"], error=e.type, infra=is_infra_error(e)).finalize()
                s._run = run
                return s
            resp = r.response.model_dump()
            shown = [x.chunk for x in r.retrieval.chunks] if r.retrieval else None
            context = [(c.doc_id, c.page) for c in shown] if shown is not None else None
            cov = sup = None
            if chain:
                try:
                    cov, sup, c, model = await _judge(planner, chain, sc, resp, [*(ledgers or []), planner.global_ledger])
                    judge_cost += c
                    judged_by[model] += 1
                except BudgetExceeded:
                    raise
                except PlannerError:
                    judged_by["none (judge failed, keyword scoring)"] += 1
            s = score_answer(sc, resp, pages, cov, sup, context)
            s.cost_usd = resp["usage"]["cost_usd"]
            s.latency_ms = resp["usage"]["latency_ms"]
            s._run = run
            results.append({"id": sc["id"], "run": run, "score": s.to_dict(), "response": resp,
                            "context": [c.chunk_id for c in shown] if shown is not None else None,
                            "_contexts_text": [c.text for c in shown] if shown is not None else [],
                            "drop_reasons": r.trace.get("drop_reasons", []),
                            "dropped": r.trace.get("dropped", [])})
            return s

    scores = await asyncio.gather(*[one(sc, run) for run in range(repeats) for sc in scenarios])
    return summarize(list(scores), repeats, judge_cost, dict(judged_by)), results


def _fmt(r: dict, m: str, digits: int = 3) -> str:
    v = r[m]
    if f"{m}_ci_lo" in r:
        return f"{v:.{digits}f} [{r[f'{m}_ci_lo']:.{digits}f}, {r[f'{m}_ci_hi']:.{digits}f}]"
    return f"{v:.{digits}f}"


def write_report(summary: EvalSummary, results: list[dict], out_dir: str | Path,
                 scenarios: list[dict] | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    row = summary.row()
    (out / "summary.json").write_text(json.dumps({**row, "judged_by": summary.judged_by,
                                                  "run_quality": [round(q, 6) for q in summary.run_quality]},
                                                 indent=2))
    by_id = {s["id"]: s for s in (scenarios or [])}
    with open(out / "results.jsonl", "w", encoding="utf-8") as f, \
            open(out / "ragas.jsonl", "w", encoding="utf-8") as rg:
        for r in sorted(results, key=lambda r: (r["id"], r.get("run", 0))):
            ctx = r.pop("_contexts_text", [])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if "response" in r:
                sc = by_id.get(r["id"], {})
                rg.write(json.dumps({
                    "id": r["id"], "run": r.get("run", 0),
                    "user_input": sc.get("scenario", ""),
                    "response": ragas_response(r["response"]),  # claims only: no quotes, no open questions
                    "retrieved_contexts": ctx,
                    "reference": " ".join(kp["text"] for kp in sc.get("key_points", [])),
                }, ensure_ascii=False) + "\n")

    # per-scenario table (means over repeats)
    per: dict[str, list[Score]] = {}
    for s in summary.scores:
        per.setdefault(s.id, []).append(s)
    lines = ["| id | category | quality | accuracy | key points | citations | context recall | halluc. | cost $ | latency ms | missed (retrieval / drafting) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    m = statistics.fmean
    for sid in sorted(per):
        ss = per[sid]
        ok = [s for s in ss if not s.error] or ss
        ctx = [s.context_recall for s in ok if s.context_recall is not None]
        miss = Counter((k, kind) for s in ok for k, kind in s.misses.items())
        miss_txt = ", ".join(f"{k} ({kind[0]}{'×' + str(c) if c > 1 else ''})" for (k, kind), c in sorted(miss.items()))
        errs = sum(1 for s in ss if s.error)
        lines.append(f"| {sid} | {ss[0].category} | {m(s.quality for s in ss):.2f} | {m(s.accuracy for s in ss):.2f} | "
                     f"{m(s.key_point_recall for s in ss):.2f} | {m(s.citation_recall for s in ss):.2f} | "
                     f"{(m(ctx) if ctx else float('nan')):.2f} | {m(s.hallucination_rate for s in ok):.2f} | "
                     f"{m(s.cost_usd for s in ok):.5f} | {m(s.latency_ms for s in ok):.0f} | "
                     f"{miss_txt}{f' errors: {errs}' if errs else ''} |")
    opt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    head = (f"# Eval report\n\n"
            f"{summary.n_scenarios} scenarios x {summary.repeats} run(s) = {summary.n} answers, errors {summary.errors}. "
            f"Values are means; [brackets] are 95% bootstrap intervals over scenarios.\n\n"
            f"- **quality** {_fmt(row, 'quality')}  (per-run means: "
            f"{', '.join(f'{q:.3f}' for q in summary.run_quality)})\n"
            f"- **accuracy** {_fmt(row, 'accuracy')}\n"
            f"- **key-point recall** {_fmt(row, 'key_point_recall')} (keyword-only: {row['key_point_recall_keyword']:.3f}; "
            f"judge vs keyword agreement: {opt(summary.judge_agreement)})\n"
            f"- **citation recall** {_fmt(row, 'citation_recall')}\n"
            f"- **hallucination rate** {_fmt(row, 'hallucination_rate')}, citation precision {row['citation_precision']:.3f}, "
            f"citation support (judge) {opt(summary.citation_support)}\n"
            f"- **context recall** {opt(summary.context_recall)}: missed key points were "
            f"{summary.misses_retrieval} retrieval misses and {summary.misses_drafting} drafting misses\n"
            f"- cost/answer ${row['cost_per_answer_usd']:.5f}, judge cost ${row['judge_cost_usd']:.5f}, "
            f"p50 {row['p50_ms']:.0f} ms, p95 {row['p95_ms']:.0f} ms\n"
            f"- judged by: {summary.judged_by or 'keyword scoring only'}\n\n")
    (out / "report.md").write_text(head + "\n".join(lines) + "\n", encoding="utf-8")


def main(args) -> None:
    from planner.api.main import build_planner
    planner = build_planner()
    planner.answer_cache_size = 0  # every repeat must make real calls (the API caches answers)
    scenarios = load_scenarios(args.eval, args.limit)
    summary, results = asyncio.run(evaluate(planner, scenarios, concurrency=args.concurrency,
                                            repeats=getattr(args, "repeats", 1),
                                            use_judge=not getattr(args, "no_judge", False)))
    write_report(summary, results, args.out, scenarios)
    print(json.dumps({**summary.row(), "judged_by": summary.judged_by}, indent=2))
    print(f"report: {args.out}/report.md")
