"""Shared fixtures: an in-memory retriever over the real corpus (no embeddings needed)
and a fake LLM that answers each pipeline step with plausible JSON."""
from __future__ import annotations

import json
import re

import pytest

from planner.config import FakeBehaviour, Limits, ModelConfig, Price, StepChoice
from planner.ingest.build import build_corpus
from planner.llm.ledger import Ledger
from planner.llm.providers import set_fake_responder
from planner.pipeline.planner import Planner
from planner.registry import load_registry
from planner.retrieval.retriever import RetrievalResult, ScoredChunk


class KeywordRetriever:
    """Stand-in for the LanceDB retriever: keyword overlap over the real chunks."""

    def __init__(self, chunks):
        self.chunks = {c.chunk_id: c for c in chunks}

    async def retrieve(self, scenario, queries, sub_questions):
        words = set(re.findall(r"\w{4,}", " ".join([scenario, *queries]).lower()))
        scored = sorted(self.chunks.values(),
                        key=lambda c: -len(words & set(re.findall(r"\w{4,}", c.text.lower()))))
        top = [c for c in scored if not c.doc_id in ("10", "13")][:8]
        return RetrievalResult([ScoredChunk(c, 1.0) for c in top], unsupported=[])


@pytest.fixture(scope="session")
def corpus_chunks():
    chunks, _ = build_corpus(load_registry())
    return chunks


def fake_llm(model_id: str, system: str, user: str) -> str:
    if "compliance researcher" in system:
        return json.dumps({"actors": ["stock broker"], "activities": ["offer API"],
                           "sub_questions": ["Is static IP required?"],
                           "search_queries": ["static IP API key", "algo registration orders per second"]})
    if "compliance planner" in system:
        ids = re.findall(r"chunk_id=([\w-]+)", user)
        texts = re.findall(r"\]\n(.+)", user)
        real = " ".join(texts[0].split()[:14])
        return json.dumps({
            "plan": [
                {"step": "Whitelist a static IP for each client's API access", "why": "rule",
                 "citations": [{"chunk_id": ids[0], "quote": real}]},
                {"step": "Invented requirement", "why": "made up",
                 "citations": [{"chunk_id": ids[1], "quote": "brokers must file form XYZ-99 with the moon authority"}]},
            ],
            "not_allowed": [{"what": "Sharing one API key", "alternative": "unique keys",
                             "citations": [{"chunk_id": "BOGUS-1", "quote": real}]}],
            "open_questions": [{"question": "Q?", "why_unclear": "not covered"}],
            "relied_on": ["Relied on doc 11 over doc 10"],
        })
    if "You check citations" in system:
        n = len(re.findall(r'"id": (\d+)', user))
        return json.dumps({"results": [{"id": i, "supported": True} for i in range(n)]})
    return "{}"


def fake_model(id, **kw):
    fb = {k: kw.pop(k) for k in ("fail_mode", "fail_rate", "latency_ms") if k in kw}
    return ModelConfig(id=id, api="fake", model=id, timeout_s=kw.pop("timeout_s", 2.0),
                       price_per_million_tokens=Price(input=kw.pop("pin", 0.5), output=kw.pop("pout", 1.5)),
                       limits=Limits(requests_per_minute=kw.pop("rpm", 10_000), tokens_per_minute=kw.pop("tpm", 100_000_000)),
                       fake=FakeBehaviour(**fb))


@pytest.fixture
def make_planner(corpus_chunks):
    set_fake_responder(fake_llm)

    def make(models=None, selected=None, budget=None):
        models = models or {"m1": fake_model("m1"), "m2": fake_model("m2")}
        selected = selected or {s: StepChoice(model="m1", fallbacks=["m2"]) for s in ("analyze", "draft", "verify")}
        return Planner(models, selected, KeywordRetriever(corpus_chunks),
                       global_ledger=Ledger(budget, "total budget"))
    return make
