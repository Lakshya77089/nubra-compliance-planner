"""Output validation: is every citation real, current and on topic?

1. Deterministic quote check (free): the quote must fuzzy-match the text of the cited
   chunk. If it actually comes from another excerpt the model was shown, the citation is
   re-pointed there. Document, page and section always come from the chunk, never from
   the model, so page numbers cannot be invented.
2. In-force check: citations to a superseded document are dropped.
3. Optional LLM judge (the `verify` step): does the quote support the claim?
Items left without a valid citation are moved to open_questions ("don't guess").
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from planner.ingest.build import Chunk
from planner.observability import metrics
from planner.pipeline.schemas import (Citation, DraftCitation, DraftOut, NotAllowed, OpenQuestion,
                                      PlanStep, Verification)
from planner.registry import Registry

MIN_QUOTE_CHARS = 12

_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
                        "—": "-", " ": " ", "": " ", "•": " "})


def norm(s: str) -> str:
    s = s.translate(_TRANS).lower()
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)  # words hyphen-broken across lines
    s = re.sub(r"[^\w\s%₹.]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def quote_score(quote: str, text: str) -> float:
    q, t = norm(quote), norm(text)
    if len(q) < MIN_QUOTE_CHARS:
        return 0.0
    if q in t:
        return 100.0
    return fuzz.partial_ratio(q, t)


@dataclass
class CheckedCitation:
    citation: Citation
    chunk: Chunk


@dataclass
class Claim:
    """A plan step or not-allowed item, with its verified citations."""
    kind: str  # plan | not_allowed
    text: str
    why_or_alt: str
    citations: list[CheckedCitation]


class CitationChecker:
    def __init__(self, registry: Registry, chunks: dict[str, Chunk], shown: list[Chunk], threshold: float):
        self.registry = registry
        self.chunks = chunks
        self.shown = shown  # excerpts the model actually saw, in order
        self.threshold = threshold
        self.stats = Verification()
        self.drop_reasons: list[str] = []
        self.dropped: list[dict] = []  # details for debugging / the eval report

    def check(self, c: DraftCitation) -> CheckedCitation | None:
        self.stats.citations_checked += 1
        chunk = self.chunks.get(c.chunk_id.strip())
        best = None
        if chunk and quote_score(c.quote, chunk.text) >= self.threshold:
            best = chunk
        else:  # model may have mislabelled the chunk id: look in everything it was shown
            scored = [(quote_score(c.quote, ch.text), ch) for ch in self.shown]
            scored = [t for t in scored if t[0] >= self.threshold]
            if scored:
                best = max(scored, key=lambda t: t[0])[1]
        if best is None:
            return self._drop("quote_not_found" if chunk else "unknown_chunk", c)
        if self.registry.get(best.doc_id).is_superseded:
            return self._drop("superseded_document", c)
        quote = re.sub(r"\s+", " ", c.quote).strip()
        return CheckedCitation(Citation(document=best.document, page=best.page, quote=quote,
                                        section=best.section), best)

    def _drop(self, reason: str, c: DraftCitation | None = None) -> None:
        self.stats.citations_dropped += 1
        self.drop_reasons.append(reason)
        if c is not None:
            self.dropped.append({"reason": reason, "chunk_id": c.chunk_id, "quote": c.quote})
        metrics.citations_dropped.labels(reason=reason).inc()
        return None

    def claims(self, draft: DraftOut) -> list[Claim]:
        out = []
        for s in draft.plan:
            cits = [x for x in (self.check(c) for c in s.citations) if x]
            out.append(Claim("plan", s.step, s.why, cits))
        for n in draft.not_allowed:
            cits = [x for x in (self.check(c) for c in n.citations) if x]
            out.append(Claim("not_allowed", n.what, n.alternative, cits))
        return out


def dedupe(cits: list[CheckedCitation]) -> list[Citation]:
    seen, out = set(), []
    for c in cits:
        key = (c.citation.document, c.citation.page, norm(c.citation.quote)[:60])
        if key not in seen:
            seen.add(key)
            out.append(c.citation)
    return out


def assemble(claims: list[Claim], draft: DraftOut, stats: Verification):
    """Claims with no surviving citation become open questions instead of guesses."""
    plan, not_allowed = [], []
    open_q = list(draft.open_questions)
    for cl in claims:
        if not cl.citations:
            stats.items_moved_to_open_questions += 1
            what = "required" if cl.kind == "plan" else "prohibited"
            open_q.append(OpenQuestion(
                question=f"Is this {what}: {cl.text}",
                why_unclear="Proposed by the model, but no passage in the documents could be verified to support it."))
            continue
        if cl.kind == "plan":
            plan.append(PlanStep(step=cl.text, why=cl.why_or_alt, citations=dedupe(cl.citations)))
        else:
            not_allowed.append(NotAllowed(what=cl.text, alternative=cl.why_or_alt, citations=dedupe(cl.citations)))
    return plan, not_allowed, open_q
