"""Retrieval pipeline (no LLM):

  queries ─┬─ vector search (LanceDB) ─┐
           └─ full-text BM25 (LanceDB) ─┴─ reciprocal-rank fusion + dedup
     → in-force weighting (superseded docs penalised)
     → cross-encoder rerank against the scenario
     → amendment linking (an amended clause pulls in the amending document)
     → context packing within a token budget
     → evidence check per sub-question (unsupported → open question, no LLM guess)
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import yaml

import numpy as np
from dataclasses import dataclass, field

from planner.config import load_pipeline
from planner.ingest.build import Chunk, load_chunks
from planner.llm.providers import estimate_tokens
from planner.registry import Amendment, Registry, load_registry
from planner.textmatch import quote_score
from planner.retrieval.index import embed, open_table, reranker

RRF_K = 60



@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float            # cross-encoder score (higher = more relevant)
    reason: str = "search"  # search | amendment
    amendments: list[Amendment] = field(default_factory=list)  # active amendments of this chunk


@dataclass
class RetrievalResult:
    chunks: list[ScoredChunk]
    unsupported: list[str] = field(default_factory=list)  # sub-questions with no good evidence


def load_synonyms(path: str | None) -> dict[str, str]:
    """Trigger phrase -> extra search words (config/synonyms.yaml); None/missing -> none."""
    if not path:
        return {}
    from planner.registry import ROOT
    f = Path(path) if Path(path).is_absolute() else ROOT / path
    return {str(k).lower(): str(v) for k, v in (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).items()}


def expand_queries(queries: list[str], synonyms: dict[str, str] | None = None) -> list[str]:
    out = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
    joined = " ".join(out).lower()
    for key, extra in (synonyms or {}).items():
        if key in joined:
            out.append(extra)
    return out


def _fts_safe(q: str) -> str:
    return re.sub(r"[^\w\s]", " ", q).strip()


class Retriever:
    def __init__(self, registry: Registry | None = None):
        self.cfg = load_pipeline()["retrieval"]
        self.registry = registry or load_registry()
        self.table = open_table()
        self.chunks = {c.chunk_id: c for c in load_chunks()}
        self.by_doc: dict[str, list[Chunk]] = {}
        for c in self.chunks.values():
            self.by_doc.setdefault(c.doc_id, []).append(c)
        # Chunk vectors in memory (1-2k x 384 floats): cheap similarity for the evidence
        # check and amendment linking, instead of extra cross-encoder passes (~0.2 s/pair on CPU).
        self.amend_links = self._link_amendments()
        self.synonyms = load_synonyms(self.cfg.get("synonyms_file"))
        tbl = self.table.to_arrow().select(["chunk_id", "vector"])
        self.row = {cid: i for i, cid in enumerate(tbl.column("chunk_id").to_pylist())}
        vecs = np.array(tbl.column("vector").to_pylist(), dtype=np.float32)
        self.vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def warm_up(self) -> None:
        """Load the embedding and reranker models now, not on the first user request."""
        embed(["warm up"], self.cfg["embedding_model"])
        self._rerank("warm up", [next(iter(self.chunks.values()))])

    def _cosine(self, texts: list[str], chunks: list[Chunk]) -> np.ndarray:
        """Cosine similarity, shape (len(texts), len(chunks))."""
        q = embed(texts, self.cfg["embedding_model"])
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        return q @ self.vecs[[self.row[c.chunk_id] for c in chunks]].T

    # --- search -------------------------------------------------------------
    def _search(self, queries: list[str]) -> tuple[dict[str, float], list[str]]:
        """Returns fused RRF scores over all queries, plus each query's own best chunk
        (so every sub-topic of the scenario gets at least one slot in the context)."""
        k = self.cfg["per_query_k"]
        vectors = embed(queries, self.cfg["embedding_model"])
        fused: dict[str, float] = {}
        per_query_best: list[str] = []
        for q, v in zip(queries, vectors):
            own: dict[str, float] = {}
            ranked_lists = [self.table.search(v.tolist(), query_type="vector").limit(k).select(["chunk_id"]).to_list()]
            fq = _fts_safe(q)
            if fq:
                try:
                    ranked_lists.append(self.table.search(fq, query_type="fts", fts_columns="search_text").limit(k).select(["chunk_id"]).to_list())
                except Exception:  # an FTS parse error must not fail the request
                    pass
            for results in ranked_lists:
                for rank, row in enumerate(results):
                    cid = row["chunk_id"]
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
                    own[cid] = own.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            current = [c for c in sorted(own, key=own.get, reverse=True)
                       if not self.registry.get(self.chunks[c].doc_id).is_superseded]
            if current:
                per_query_best.append(current[0])
        # in-force weighting: superseded documents rarely beat their successors
        for cid in fused:
            if self.registry.get(self.chunks[cid].doc_id).is_superseded:
                fused[cid] *= self.cfg["superseded_penalty"]
        return fused, list(dict.fromkeys(per_query_best))

    def _rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        if not chunks:
            return []
        n = self.cfg.get("rerank_chars", 700)  # the head of a clause carries its subject
        return list(reranker(self.cfg["reranker_model"]).rerank(query, [c.text[:n] for c in chunks]))

    def _link_amendments(self) -> dict[str, list[tuple[Amendment, Chunk]]]:
        """chunk_id -> [(amendment, amending chunk)], computed once. A chunk is amended if it
        contains an active amendment's target quote on the stated page; the amending chunk is
        the one holding the amendment's own quote on its stated page. Quotes, not clause
        numbers, so it works however the text was chunked."""
        links: dict[str, list[tuple[Amendment, Chunk]]] = {}
        for c in self.chunks.values():
            for a in self.registry.amendments_for(c.doc_id, c.page, c.text):
                by = [b for b in self.by_doc.get(a.by, []) if a.by_page is None or b.page == a.by_page]
                scored = [(quote_score(a.by_quote, b.text), b) for b in by]
                best = max(scored, key=lambda t: t[0], default=(0, None))
                if best[1] is not None and best[0] >= 88:
                    links.setdefault(c.chunk_id, []).append((a, best[1]))
        return links

    def _amendments(self, selected: list[ScoredChunk]) -> list[ScoredChunk]:
        """For every selected chunk that a later document amends, add the amending chunk so
        the model reads the current rule next to the old one."""
        have = {s.chunk.chunk_id for s in selected}
        added: list[ScoredChunk] = []
        for s in selected:
            for a, amending in self.amend_links.get(s.chunk.chunk_id, []):
                s.amendments.append(a)
                if amending.chunk_id not in have:
                    have.add(amending.chunk_id)
                    added.append(ScoredChunk(amending, s.score, reason="amendment"))
        return added

    def _pack(self, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        budget = self.cfg["context_token_budget"]
        out, used = [], 0
        for s in chunks:
            t = estimate_tokens(s.chunk.text)
            if used + t > budget:
                continue
            out.append(s)
            used += t
        return out

    def _evidence(self, sub_questions: list[str], chunks: list[ScoredChunk]) -> list[str]:
        """Sub-questions whose best passage is too dissimilar: the corpus likely doesn't cover them."""
        if not chunks:
            return list(sub_questions)
        sims = self._cosine(sub_questions, [s.chunk for s in chunks]).max(axis=1)
        return [q for q, sim in zip(sub_questions, sims) if sim < self.cfg["min_evidence_cosine"]]

    def retrieve_sync(self, scenario: str, queries: list[str], sub_questions: list[str]) -> RetrievalResult:
        qs = expand_queries([scenario, *queries], self.synonyms)
        fused, per_query_best = self._search(qs)
        candidates = sorted(fused, key=fused.get, reverse=True)[: self.cfg["rerank_candidates"]]
        candidates += [c for c in per_query_best if c not in candidates]
        cands = [self.chunks[c] for c in candidates]
        rerank_q = scenario + " " + " ".join(queries[:4])
        scores = self._rerank(rerank_q, cands)
        ranked = []
        for c, s in zip(cands, scores):
            if self.registry.get(c.doc_id).is_superseded:
                s -= 2.0  # still visible if nothing else matches, but rarely selected
            ranked.append(ScoredChunk(c, s))
        ranked.sort(key=lambda s: s.score, reverse=True)
        # coverage first: each query's best chunk, then the best remaining by rerank score
        must = {c for c in per_query_best[: self.cfg["final_k"] // 2]}
        selected = [s for s in ranked if s.chunk.chunk_id in must]
        selected += [s for s in ranked if s.chunk.chunk_id not in must][: max(0, self.cfg["final_k"] - len(selected))]
        selected.sort(key=lambda s: s.score, reverse=True)
        selected += self._amendments(selected)
        packed = self._pack(selected)
        unsupported = self._evidence(sub_questions, packed) if sub_questions else []
        return RetrievalResult(chunks=packed, unsupported=unsupported)

    async def retrieve(self, scenario: str, queries: list[str], sub_questions: list[str]) -> RetrievalResult:
        # embedding + reranking are CPU-bound; keep the event loop free for other requests
        return await asyncio.to_thread(self.retrieve_sync, scenario, queries, sub_questions)


def format_context(result: RetrievalResult, registry: Registry) -> str:
    """Chunks as shown to the LLM, each tagged with source, status and location."""
    blocks = []
    for s in result.chunks:
        c = s.chunk
        meta = registry.get(c.doc_id)
        where = f"page {c.page}" if c.page is not None else (c.section or "")
        clause = f" | {c.section}" if c.section and c.page is not None else ""
        amend = ""
        if s.amendments:  # active (explicit) amendments only; shown as the amending quote
            amend = " | AMENDED: " + "; ".join(
                f'{a.clause} by doc {a.by}' + (f" p{a.by_page}" if a.by_page else "") + f': "{a.by_quote}"'
                for a in s.amendments)
        blocks.append(f"[chunk_id={c.chunk_id} | doc {meta.tag()} | {where}{clause}{amend}]\n{c.text}")
    return "\n\n".join(blocks)
