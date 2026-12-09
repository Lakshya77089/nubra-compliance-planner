"""Ingestion: validate -> parse -> chunk -> write chunks.jsonl + pages.jsonl.

pages.jsonl holds the full cleaned text of every citable unit (a PDF page, or a DOCX
clause). The verifier checks quotes against it, so a citation is accepted only if
the quoted words really appear on the cited page.
"""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from planner.ingest.chunker import chunk_clauses, chunk_page, normalize_ws
from planner.ingest.docx_parser import parse_docx
from planner.ingest.pdf import PARSER_VERSION, Page, parse_pdf
from planner.registry import ROOT, Registry, load_registry, validate_files

log = logging.getLogger("planner.ingest")
LOW_TEXT_CHARS = 30   # a PDF page with less text than this is probably an image (scanned)


class IngestError(ValueError):
    """A registered document produced no usable text (e.g. a scanned PDF; OCR is not supported)."""


RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"  # default corpus location
PARSE_CACHE = Path(os.environ.get("PARSE_CACHE_DIR", ROOT / "data" / "parse_cache"))


def corpus_dir() -> Path:
    """Where chunks.jsonl / pages.jsonl live; CORPUS_DIR lets benchmarks keep variants apart."""
    return Path(os.environ.get("CORPUS_DIR", INDEX_DIR))


def tables_enabled() -> bool:
    from planner.config import load_pipeline
    return bool((load_pipeline().get("ingest") or {}).get("tables", False))


def _parse_pdf_cached(path: Path, meta, tables: bool) -> list[Page]:
    """parse_pdf, cached per file checksum + options + parser version (table detection
    takes ~40 s for the corpus; tests and re-ingests reuse the result)."""
    key = f"{meta.sha256[:16]}-v{PARSER_VERSION}-t{int(tables)}-f{int(meta.strip_footnotes)}-r{meta.page_range}"
    f = PARSE_CACHE / (key.replace(" ", "").replace("(", "").replace(")", "").replace(",", "_") + ".json")
    if f.exists():
        return [Page(**d) for d in json.loads(f.read_text(encoding="utf-8"))]
    pages = parse_pdf(path, meta.page_range, meta.strip_footnotes, tables=tables)
    PARSE_CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps([asdict(p) for p in pages], ensure_ascii=False), encoding="utf-8")
    return pages


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    document: str  # file name, as returned in citations
    page: int | None
    clause: str | None
    section: str | None  # human label, e.g. "Para 8.3.2.1" or "Criterion 6"
    text: str
    date: str
    issuer: str
    status: str
    authority_rank: int


@dataclass
class PageText:
    doc_id: str
    document: str
    page: int | None
    section: str | None
    text: str


def build_corpus(registry: Registry, raw_dir: Path = RAW_DIR, tables: bool | None = None,
                 stats: Counter | None = None) -> tuple[list[Chunk], list[PageText]]:
    """stats, if given, counts PDF pages per parse method (flat / tables / flat_fallback)
    and pages with almost no text (low_text). Raises IngestError if a document yields no
    chunks at all, instead of silently leaving it out of every answer."""
    validate_files(raw_dir, registry)
    problems: list[str] = []
    tables = tables_enabled() if tables is None else tables
    chunks: list[Chunk] = []
    pages: list[PageText] = []
    for meta in sorted(registry.docs.values(), key=lambda m: m.id):
        path = raw_dir / meta.file

        def section(clause: str | None) -> str | None:
            return f"{meta.clause_name} {clause}" if clause else None

        def add(page: int | None, clause: str | None, text: str) -> None:
            if len(text) < 40:  # drop fragments (stray headings, lone numbers)
                return
            n = sum(1 for c in chunks if c.doc_id == meta.id)
            chunks.append(Chunk(
                chunk_id=f"{meta.id}-{n:04d}", doc_id=meta.id, document=meta.file,
                page=page, clause=clause, section=section(clause), text=text,
                date=meta.date, issuer=meta.issuer, status=meta.status,
                authority_rank=meta.authority_rank,
            ))

        if path.suffix.lower() == ".pdf":
            carried = None
            parsed = _parse_pdf_cached(path, meta, tables)
            low = sum(1 for p in parsed if len(p.text.strip()) < LOW_TEXT_CHARS)
            if stats is not None:
                stats["low_text"] += low
            if parsed and low > len(parsed) / 2:
                log.warning("%s: %d of %d pages have almost no text (scanned? OCR is not supported)",
                            meta.file, low, len(parsed))
            for p in parsed:
                if stats is not None:
                    stats[p.method] += 1
                pages.append(PageText(meta.id, meta.file, p.number, None, normalize_ws(p.text)))
                raw_chunks, carried = chunk_page(p.text, p.number, carried)
                for rc in raw_chunks:
                    add(rc.page, rc.clause, rc.text)
        elif path.suffix.lower() == ".docx":
            clauses = parse_docx(path)
            for rc in chunk_clauses([(c.label, c.text) for c in clauses]):
                pages.append(PageText(meta.id, meta.file, None, section(rc.clause), rc.text))
                add(None, rc.clause, rc.text)
        if not any(c.doc_id == meta.id for c in chunks):
            problems.append(f"{meta.file}: no text could be extracted (scanned or image-only? "
                            f"OCR is not supported; provide a text-based PDF)")
    if problems:
        raise IngestError("; ".join(problems))
    return chunks, pages


def write_corpus(chunks: list[Chunk], pages: list[PageText], out_dir: Path | None = None) -> None:
    out_dir = out_dir or corpus_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    with open(out_dir / "pages.jsonl", "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def load_chunks(out_dir: Path | None = None) -> list[Chunk]:
    with open((out_dir or corpus_dir()) / "chunks.jsonl", encoding="utf-8") as f:
        return [Chunk(**json.loads(l)) for l in f]


def load_pages(out_dir: Path | None = None) -> list[PageText]:
    with open((out_dir or corpus_dir()) / "pages.jsonl", encoding="utf-8") as f:
        return [PageText(**json.loads(l)) for l in f]


def main() -> None:
    reg = load_registry()
    chunks, pages = build_corpus(reg)
    write_corpus(chunks, pages)
    by_doc: dict[str, int] = {}
    for c in chunks:
        by_doc[c.doc_id] = by_doc.get(c.doc_id, 0) + 1
    print(f"{len(chunks)} chunks, {len(pages)} pages/sections -> {corpus_dir()}")
    print("chunks per doc:", by_doc)


if __name__ == "__main__":
    main()
