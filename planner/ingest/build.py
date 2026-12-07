"""Ingestion: validate -> parse -> chunk -> write chunks.jsonl + pages.jsonl.

pages.jsonl holds the full cleaned text of every citable unit (a PDF page, or a DOCX
clause). The verifier checks quotes against it, so a citation is accepted only if
the quoted words really appear on the cited page.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from planner.ingest.chunker import chunk_clauses, chunk_page, normalize_ws
from planner.ingest.docx_parser import parse_docx
from planner.ingest.pdf import parse_pdf
from planner.registry import ROOT, Registry, load_registry, validate_files

RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"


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


def build_corpus(registry: Registry, raw_dir: Path = RAW_DIR) -> tuple[list[Chunk], list[PageText]]:
    validate_files(raw_dir, registry)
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
            for p in parse_pdf(path, meta.page_range, meta.strip_footnotes):
                pages.append(PageText(meta.id, meta.file, p.number, None, normalize_ws(p.text)))
                raw_chunks, carried = chunk_page(p.text, p.number, carried)
                for rc in raw_chunks:
                    add(rc.page, rc.clause, rc.text)
        elif path.suffix.lower() == ".docx":
            clauses = parse_docx(path)
            for rc in chunk_clauses([(c.label, c.text) for c in clauses]):
                pages.append(PageText(meta.id, meta.file, None, section(rc.clause), rc.text))
                add(None, rc.clause, rc.text)
    return chunks, pages


def write_corpus(chunks: list[Chunk], pages: list[PageText], out_dir: Path = INDEX_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    with open(out_dir / "pages.jsonl", "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def load_chunks(out_dir: Path = INDEX_DIR) -> list[Chunk]:
    with open(out_dir / "chunks.jsonl", encoding="utf-8") as f:
        return [Chunk(**json.loads(l)) for l in f]


def load_pages(out_dir: Path = INDEX_DIR) -> list[PageText]:
    with open(out_dir / "pages.jsonl", encoding="utf-8") as f:
        return [PageText(**json.loads(l)) for l in f]


def main() -> None:
    reg = load_registry()
    chunks, pages = build_corpus(reg)
    write_corpus(chunks, pages)
    by_doc: dict[str, int] = {}
    for c in chunks:
        by_doc[c.doc_id] = by_doc.get(c.doc_id, 0) + 1
    print(f"{len(chunks)} chunks, {len(pages)} pages/sections -> {INDEX_DIR}")
    print("chunks per doc:", by_doc)


if __name__ == "__main__":
    main()
