"""Hybrid chunking, clause-label false positives, size caps and ingest safety checks."""
import pymupdf as fitz
import pytest

from planner.ingest import build
from planner.ingest.chunker import (OVERSIZE, RECURSIVE_SIZE, chunk_clauses, chunk_page, clause_label,
                                    recursive_split)
from planner.registry import DocMeta, Registry, sha256_of


@pytest.mark.parametrize("line", ["1.5 crore rupees is the limit", "10.00 am to 3.30 pm",
                                  "2.5 % of the turnover", "3.05 lakh per client", "Chapter on fees"])
def test_numbers_and_words_are_not_clause_labels(line):
    assert clause_label(line) is None


@pytest.mark.parametrize("line,label", [("8.3.2.1. Static IP", "8.3.2.1"), ("CHAPTER III", "III"),
                                        ("Annexure 2 - Criteria", "2"), ("Regulation 25 Fees", "25"),
                                        ("A. API Access Standards", "A"), ("24. (1) A research analyst", "24")])
def test_real_clause_labels_still_found(line, label):
    assert clause_label(line) == label


def test_page_without_clause_markers_is_split_recursively_and_keeps_the_carried_clause():
    text = "\n".join(f"Sentence {i} of a long unnumbered passage about static IP rules." for i in range(60))
    chunks, carried = chunk_page(text, page=4, carried_clause="8.3")
    assert len(chunks) > 1 and all(len(c.text) <= RECURSIVE_SIZE + 100 for c in chunks)
    assert all(c.page == 4 and c.clause == "8.3" for c in chunks) and carried == "8.3"
    # overlap: the start of each chunk repeats text from the end of the previous one
    assert chunks[1].text.split(" Sentence ")[1].split(" ")[0] in chunks[0].text


def test_one_huge_line_is_capped():
    chunks, _ = chunk_page("8.1. Heading\n" + "word " * 2000, page=1, carried_clause=None)
    assert len(chunks) > 1 and max(len(c.text) for c in chunks) <= OVERSIZE
    assert all(c.clause == "8.1" for c in chunks)


def test_word_document_without_numbering_is_capped():
    paras = [(None, f"Paragraph {i}. " + "terms and conditions apply " * 20) for i in range(30)]
    chunks = chunk_clauses(paras)
    assert len(chunks) > 5 and max(len(c.text) for c in chunks) <= OVERSIZE


def test_recursive_split_keeps_all_text():
    text = "\n\n".join(f"Para {i}. " + "x " * 120 for i in range(10))
    joined = " ".join(recursive_split(text))
    assert all(f"Para {i}." in joined for i in range(10))


def _registry_for(path, doc_id="99"):
    meta = DocMeta(id=doc_id, file=path.name, sha256=sha256_of(path), title="t", issuer="X",
                   date="2026-01-01", kind="circular", authority_rank=0, status="in_force")
    return Registry(as_of="", docs={doc_id: meta})


def test_scanned_pdf_fails_ingest_loudly(tmp_path, monkeypatch):
    """An image-only page yields no text: ingest must stop with a clear error instead of
    silently leaving the document out of every answer."""
    monkeypatch.setattr(build, "PARSE_CACHE", tmp_path / "cache")
    raw = tmp_path / "raw"
    raw.mkdir()
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 100), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(fitz.Rect(72, 72, 472, 272), pixmap=pix)
    doc.save(raw / "scan.pdf")
    with pytest.raises(build.IngestError, match="no text could be extracted"):
        build.build_corpus(_registry_for(raw / "scan.pdf"), raw_dir=raw, tables=False)


def test_text_pdf_ingests_and_counts_low_text_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "PARSE_CACHE", tmp_path / "cache")
    raw = tmp_path / "raw"
    raw.mkdir()
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "1. The broker shall obtain a static IP for every client API key.")
    doc.new_page()  # blank page
    doc.save(raw / "ok.pdf")
    from collections import Counter
    stats = Counter()
    chunks, _ = build.build_corpus(_registry_for(raw / "ok.pdf"), raw_dir=raw, tables=False, stats=stats)
    assert chunks and stats["low_text"] == 1
