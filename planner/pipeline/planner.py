"""The Compliance Planner pipeline:

  analyze (LLM) → retrieve (no LLM) → draft (LLM) → verify (quote check + optional LLM judge)
  → repair (one re-draft if most claims failed; unsupported claims → open questions)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from planner import state
from planner.config import ModelConfig, StepChoice, env_float, load_pipeline
from planner.llm.errors import BudgetExceeded, PlannerError
from planner.llm.gateway import Gateway
from planner.llm.ledger import Ledger, RequestUsage
from planner.observability import metrics
from planner.pipeline.schemas import (AnalyzeOut, DraftOut, JudgeOut, ModelUse, OpenQuestion,
                                      PlanResponse, Usage)
from planner.pipeline.verify import CitationChecker, Claim, assemble
from planner.registry import Registry, load_registry
from planner.retrieval.retriever import RetrievalResult, Retriever, format_context

log = logging.getLogger("planner.pipeline")
PROMPTS = Path(__file__).parent / "prompts"
EventHook = Callable[[str, dict], Awaitable[None]]


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


def _validator(model):
    def v(parsed):
        if not isinstance(parsed, dict):
            raise ValueError("expected a JSON object")
        try:
            return model.model_validate(parsed)
        except Exception as e:  # pydantic ValidationError -> ValueError for the gateway
            raise ValueError(str(e)[:500]) from e
    return v


@dataclass
class PlanResult:
    response: PlanResponse
    usage: RequestUsage
    retrieval: RetrievalResult | None = None
    analysis: AnalyzeOut | None = None
    trace: dict = field(default_factory=dict)


class Planner:
    def __init__(self, models: dict[str, ModelConfig], selected: dict[str, StepChoice],
                 retriever: Retriever, gateway: Gateway | None = None,
                 global_ledger: Ledger | None = None, registry: Registry | None = None,
                 answer_cache_size: int = 0):
        self.models = models
        # LRU of finished answers for repeated scenarios (same text, same models). Off by
        # default so eval/optimize always measure real calls; the API turns it on.
        self.answer_cache: OrderedDict[str, PlanResponse] = OrderedDict()
        self.answer_cache_size = answer_cache_size
        self.selected = selected
        self.retriever = retriever
        self.gateway = gateway or Gateway(models)
        self.global_ledger = global_ledger or Ledger(None, "total budget")
        self.registry = registry or load_registry()
        cfg = load_pipeline()
        self.steps_cfg = cfg["llm_steps"]
        self.quote_threshold = cfg["verification"]["quote_match_threshold"]

    def _chain(self, step: str, selection: dict[str, StepChoice] | None) -> list[str]:
        sel = (selection or self.selected).get(step)
        return sel.chain() if sel else []

    async def plan(self, scenario: str, max_cost_usd: float | None = None,
                   selection: dict[str, StepChoice] | None = None,
                   on_event: EventHook | None = None, extra_ledgers: list[Ledger] | None = None) -> PlanResult:
        t0 = time.perf_counter()
        cache_key = None
        if self.answer_cache_size and selection is None:
            cache_key = self._cache_key(scenario)
            hit = await self._cache_get(cache_key)
            if hit is not None:
                resp = hit.model_copy(deep=True)
                resp.usage = resp.usage.model_copy(update={
                    "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "cached": True,
                    "latency_ms": int((time.perf_counter() - t0) * 1000)})
                if on_event:
                    for name in ("analyze", "retrieve", "draft", "verify"):
                        await on_event(name, {"cached": True})
                return PlanResult(resp, RequestUsage([]), trace={"cached": True})
        cap = env_float("PER_REQUEST_CAP_USD", 0.05)
        if max_cost_usd is not None:
            cap = min(cap, max_cost_usd)
        usage = RequestUsage([Ledger(cap, "per-request cap"), self.global_ledger, *(extra_ledgers or [])])

        async def emit(name: str, data: dict) -> None:
            if on_event:
                await on_event(name, data)

        # 1. analyze: scenario -> sub-questions + search queries
        a = await self.gateway.run("analyze", self._chain("analyze", selection), prompt("analyze"),
                                   f"Scenario:\n{scenario}", self.steps_cfg["analyze"]["max_tokens"],
                                   usage, validate=_validator(AnalyzeOut))
        analysis: AnalyzeOut = a.value
        await emit("analyze", {"sub_questions": analysis.sub_questions, "model": a.model})

        # 2. retrieve: hybrid search, in-force weighting, rerank, amendments, evidence check
        retrieval = await self.retriever.retrieve(scenario, analysis.search_queries, analysis.sub_questions)
        shown = [s.chunk for s in retrieval.chunks]
        await emit("retrieve", {"chunks": [c.chunk_id for c in shown], "unsupported": retrieval.unsupported})

        # 3. draft
        context = format_context(retrieval, self.registry)
        user = self._draft_user(scenario, analysis, retrieval, context)
        d = await self.gateway.run("draft", self._chain("draft", selection), prompt("draft"), user,
                                   self.steps_cfg["draft"]["max_tokens"], usage, validate=_validator(DraftOut))
        draft: DraftOut = d.value
        await emit("draft", {"model": d.model, "plan_items": len(draft.plan)})

        # 4. verify citations deterministically
        checker = CitationChecker(self.registry, self.retriever.chunks, shown, self.quote_threshold)
        claims = checker.claims(draft)

        # 5. repair: if most claims lost all their citations, re-draft once with feedback
        failed = [c for c in claims if not c.citations]
        if len(claims) >= 2 and len(failed) > len(claims) / 2:
            feedback = "\n".join(f"- {c.text}" for c in failed[:10])
            try:
                d2 = await self.gateway.run(
                    "draft", self._chain("draft", selection), prompt("draft"),
                    user + "\n\nYOUR PREVIOUS ANSWER WAS REJECTED: the quotes for these items were not found "
                    "word-for-word in the excerpts:\n" + feedback +
                    "\nCopy quotes exactly from the excerpts, or move unsupported items to open_questions.",
                    self.steps_cfg["draft"]["max_tokens"], usage, validate=_validator(DraftOut))
                checker2 = CitationChecker(self.registry, self.retriever.chunks, shown, self.quote_threshold)
                claims2 = checker2.claims(d2.value)
                if sum(1 for c in claims2 if c.citations) >= sum(1 for c in claims if c.citations):
                    draft, claims, checker = d2.value, claims2, checker2
            except BudgetExceeded:
                pass  # keep the first draft; verification below still protects the output
        stats = checker.stats

        # 6. optional LLM judge: does each quote support its claim?
        judge_chain = self._chain("verify", selection)
        if judge_chain and any(c.citations for c in claims):
            try:
                stats.judge_model = await self._judge(claims, judge_chain, usage, checker)
            except PlannerError as e:  # judging is a quality layer; never fail the request for it
                log.warning("judge skipped", extra={"error": e.message})
        await emit("verify", {"citations_checked": stats.citations_checked,
                              "citations_dropped": stats.citations_dropped})

        plan, not_allowed, open_q = assemble(claims, draft, stats)
        for q in retrieval.unsupported:
            if not any(q.lower()[:40] in o.question.lower() for o in open_q):
                open_q.append(OpenQuestion(question=q,
                                           why_unclear="No passage in the provided documents addresses this."))
        latency = int((time.perf_counter() - t0) * 1000)
        resp = PlanResponse(
            plan=plan, not_allowed=not_allowed, open_questions=open_q, relied_on=draft.relied_on,
            usage=Usage(cost_usd=round(usage.cost_usd, 8), input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens, latency_ms=latency,
                        models=[ModelUse(**m) for m in usage.models_by_step()]),
            verification=stats,
        )
        if cache_key is not None:
            await self._cache_put(cache_key, resp)
        return PlanResult(resp, usage, retrieval, analysis,
                          trace={"drop_reasons": checker.drop_reasons, "dropped": checker.dropped})

    # ---- answer cache: in-process LRU, plus Redis (shared by all workers) when enabled ----

    def _selection_fingerprint(self) -> str:
        """The models each step would use, so a changed selected.yaml (or a changed model
        behind an id) never serves an answer produced by the old selection."""
        sel = {step: [[m, self.models[m].api, self.models[m].model] if m in self.models else [m]
                      for m in choice.chain()]
               for step, choice in sorted(self.selected.items())}
        return json.dumps(sel, sort_keys=True)

    def _cache_key(self, scenario: str) -> str:
        normalised = " ".join(scenario.lower().split())
        raw = self._selection_fingerprint() + "\n" + normalised
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _lru_put(self, key: str, resp: PlanResponse) -> None:
        self.answer_cache[key] = resp
        self.answer_cache.move_to_end(key)
        while len(self.answer_cache) > self.answer_cache_size:
            self.answer_cache.popitem(last=False)

    async def _cache_get(self, key: str) -> PlanResponse | None:
        hit = self.answer_cache.get(key)
        if hit is not None:
            self.answer_cache.move_to_end(key)
            return hit
        if not state.enabled():
            return None
        try:
            raw = await state.async_client().get(state.key("answer", key))
        except Exception as e:  # a cache must never fail a request
            log.warning("answer cache read failed", extra={"error": str(e)[:200]})
            return None
        if raw is None:
            return None
        try:
            hit = PlanResponse.model_validate_json(raw)
        except Exception as e:  # e.g. written by an older schema: treat as a miss
            log.warning("answer cache entry unreadable", extra={"error": str(e)[:200]})
            return None
        self._lru_put(key, hit)
        return hit

    async def _cache_put(self, key: str, resp: PlanResponse) -> None:
        self._lru_put(key, resp)
        if not state.enabled():
            return
        ttl = int(os.environ.get("ANSWER_CACHE_TTL_S", "86400"))
        try:
            await state.async_client().set(state.key("answer", key), resp.model_dump_json(), ex=ttl)
        except Exception as e:
            log.warning("answer cache write failed", extra={"error": str(e)[:200]})

    @staticmethod
    def _draft_user(scenario: str, analysis: AnalyzeOut, retrieval: RetrievalResult, context: str) -> str:
        parts = [f"SCENARIO:\n{scenario}", "QUESTIONS TO SETTLE:\n" + "\n".join(f"- {q}" for q in analysis.sub_questions)]
        if retrieval.unsupported:
            parts.append("THE DOCUMENTS DO NOT APPEAR TO ADDRESS (treat as open questions unless an excerpt settles it):\n"
                         + "\n".join(f"- {q}" for q in retrieval.unsupported))
        parts.append("SOURCE EXCERPTS:\n" + context)
        return "\n\n".join(parts)

    async def _judge(self, claims: list[Claim], chain: list[str], usage: RequestUsage,
                     checker: CitationChecker) -> str:
        items, index = [], []
        for ci, cl in enumerate(claims):
            for qi, cc in enumerate(cl.citations):
                claim_text = cl.text if cl.kind == "plan" else f"NOT ALLOWED: {cl.text}"
                items.append(f'{{"id": {len(index)}, "claim": {claim_text!r}, "quote": {cc.citation.quote!r}, '
                             f'"source": "doc {cc.chunk.doc_id}"}}')
                index.append((ci, qi))

        def validate(parsed):
            out = _validator(JudgeOut)(parsed)
            if {r.id for r in out.results} != set(range(len(index))):
                raise ValueError(f"expected exactly one result for each id 0..{len(index) - 1}")
            return out

        r = await self.gateway.run("verify", chain, prompt("verify"), "ITEMS:\n" + "\n".join(items),
                                   self.steps_cfg["verify"]["max_tokens"], usage, validate=validate)
        unsupported = {index[res.id] for res in r.value.results if not res.supported}
        for ci, cl in enumerate(claims):
            kept = []
            for qi, cc in enumerate(cl.citations):
                if (ci, qi) not in unsupported:
                    kept.append(cc)
                    continue
                checker.stats.citations_dropped += 1
                checker.drop_reasons.append("judge_unsupported")
                checker.dropped.append({"reason": "judge_unsupported", "claim": cl.text,
                                        "quote": cc.citation.quote})
                metrics.citations_dropped.labels(reason="judge_unsupported").inc()
            cl.citations = kept
        return r.model

