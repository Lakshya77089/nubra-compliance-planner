import pytest

from planner.ingest.build import build_corpus
from planner.ingest.chunker import chunk_clauses, chunk_page, clause_label
from planner.registry import load_registry


def test_clause_labels():
    assert clause_label("8.3.2.1. Static IP") == "8.3.2.1"
    assert clause_label("8.") == "8"
    assert clause_label("24. (1) A research analyst") == "24"
    assert clause_label("5) What are the hosting requirements") == "5"
    assert clause_label("A. Static IP") == "A"
    assert clause_label("the broker shall ensure") is None


def test_chunks_never_cross_pages_and_carry_clause():
    text = "8.3.2.1.\n" + ("word " * 200) + "\n8.3.2.2.\n" + ("more " * 200)
    chunks, carried = chunk_page(text, page=7, carried_clause=None)
    assert [c.clause for c in chunks] == ["8.3.2.1", "8.3.2.2"]
    assert all(c.page == 7 for c in chunks)
    assert carried == "8.3.2.2"
    # A following page with no clause marker inherits the carried clause.
    nxt, _ = chunk_page("continuation of the clause " * 5, page=8, carried_clause=carried)
    assert nxt[0].clause == "8.3.2.2"


def test_docx_subclauses_attach_to_parent():
    chunks = chunk_clauses([(None, "Title"), ("1", "first"), ("2", "second"), ("2.1", "sub"), (None, "note")])
    assert [(c.clause, c.text) for c in chunks] == [(None, "Title"), ("1", "first"), ("2", "second sub note")]


def test_registry_status():
    reg = load_registry()
    assert reg.get("10").superseded_by == "11"
    assert reg.get("13").is_superseded
    # amendments are matched by quote on the page, not by clause number
    amended = reg.amendments_for("05", 3, "2.4.1. 1st level category (Front end): 2.4.1.1. Client Direct API")
    assert {a.by for a in amended} == {"08"}
    assert reg.amendments_for("05", 9, "an unrelated passage about something else") == []


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(load_registry())


def test_corpus_covers_every_document(corpus):
    chunks, pages = corpus
    assert {c.doc_id for c in chunks} == {f"{i:02d}" for i in range(1, 17)}
    # docx documents are cited by clause, not page
    assert all(c.page is None and c.section for c in chunks if c.doc_id in {"06", "07"} and c.clause)


def test_headers_and_footnotes_removed(corpus):
    _, pages = corpus
    p = next(p for p in pages if p.doc_id == "11" and p.page == 42)
    assert "Page 42 of 74" not in p.text
    assert "National Stock Exchange of India Limited" not in p.text
    reg25 = next(p for p in pages if p.doc_id == "14" and p.page == 21)
    assert "Prior to its substitution" not in reg25.text  # footnote with old text


def test_doc16_page_range(corpus):
    _, pages = corpus
    nums = [p.page for p in pages if p.doc_id == "16"]
    assert min(nums) == 4 and max(nums) == 55


def test_dotenv_strips_inline_comments(tmp_path, monkeypatch):
    """`cp .env.example .env` leaves empty keys followed by comments; they must stay empty,
    so models without a key are skipped instead of sending the comment as a key."""
    import os
    from planner.__main__ import load_dotenv
    env = tmp_path / ".env"
    env.write_text('EMPTY_K=          # optional: https://x.example\nSET_K=abc,def   # two keys\n'
                   'QUOTED_K="a # not a comment"\n# FULL_LINE=1\n', encoding="utf-8")
    for k in ("EMPTY_K", "SET_K", "QUOTED_K", "FULL_LINE"):
        monkeypatch.delenv(k, raising=False)
    load_dotenv(env)
    assert os.environ["EMPTY_K"] == "" and os.environ["SET_K"] == "abc,def"
    assert os.environ["QUOTED_K"] == "a # not a comment" and "FULL_LINE" not in os.environ
    for k in ("EMPTY_K", "SET_K", "QUOTED_K"):
        monkeypatch.delenv(k, raising=False)
