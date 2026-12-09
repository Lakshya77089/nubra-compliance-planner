"""Registry evidence checks: every amendment quote is really in the documents, every
active amendment links a real chunk, and unverified (derived / inferred) amendments never
reach the drafting model."""
import pytest

from planner.ingest.build import build_corpus
from planner.registry import load_registry
from planner.retrieval.retriever import RetrievalResult, Retriever, ScoredChunk, format_context
from planner.textmatch import quote_score


@pytest.fixture(scope="module")
def reg():
    return load_registry()


@pytest.fixture(scope="module")
def chunks(reg):
    return build_corpus(reg)[0]


def _found(chunks, doc, page, quote):
    return [c for c in chunks if c.doc_id == doc and (page is None or c.page == page)
            and quote_score(quote, c.text) >= 88]


def test_every_amendment_quote_is_in_the_documents(reg, chunks):
    """CI guard: editing a quote or page in documents.yaml without evidence fails here."""
    for d in reg.docs.values():
        for a in d.amendments:
            assert _found(chunks, d.id, a.target_page, a.target_quote), \
                f"{d.id} {a.clause}: target quote not found on page {a.target_page}"
            assert _found(chunks, a.by, a.by_page, a.by_quote), \
                f"{d.id} {a.clause}: amending quote not found in doc {a.by} page {a.by_page}"


def test_every_active_amendment_fires_and_inactive_ones_never_do(reg, chunks):
    fired = {}
    for c in chunks:
        for a in reg.amendments_for(c.doc_id, c.page, c.text):
            assert a.active, f"inactive amendment {a.clause} returned for {c.chunk_id}"
            fired[(c.doc_id, a.clause)] = fired.get((c.doc_id, a.clause), 0) + 1
    active = {(d.id, a.clause) for d in reg.docs.values() for a in d.amendments if a.active}
    assert active and active <= set(fired), f"never fired: {active - set(fired)}"
    inactive = {(d.id, a.basis) for d in reg.docs.values() for a in d.amendments if not a.active}
    assert ("04", "derived") in inactive and ("05", "inferred") in inactive


def _linker(reg, chunks):
    r = Retriever.__new__(Retriever)  # only the attributes _link_amendments needs (no index)
    r.registry, r.chunks, r.by_doc = reg, {c.chunk_id: c for c in chunks}, {}
    for c in chunks:
        r.by_doc.setdefault(c.doc_id, []).append(c)
    return r


def test_amended_chunk_pulls_in_the_amending_chunk_and_shows_its_quote(reg, chunks):
    r = _linker(reg, chunks)
    links = r._link_amendments()
    target = _found(chunks, "05", 3, "2.4.1. 1st level category (Front end)")[0]
    (a, amending), = [(a, b) for a, b in links[target.chunk_id] if a.clause == "2.4.1"]
    assert amending.doc_id == "08" and amending.page == 1

    r.amend_links = links
    added = r._amendments([ScoredChunk(target, 1.0)])
    assert [s.chunk.chunk_id for s in added] == [amending.chunk_id]
    ctx = format_context(RetrievalResult(chunks=[ScoredChunk(target, 1.0, amendments=[a])] + added), reg)
    assert 'AMENDED: 2.4.1 by doc 08 p1: "2.4.1.1 Client Direct API' in ctx


def test_inferred_amendment_is_not_shown(reg, chunks):
    links = _linker(reg, chunks)._link_amendments()
    para24 = _found(chunks, "05", 3, "will NOT be allowed. In cases of IBT and STWT")[0]
    assert all(a.clause != "2.4" for a, _ in links.get(para24.chunk_id, []))
