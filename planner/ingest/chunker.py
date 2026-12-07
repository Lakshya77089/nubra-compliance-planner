"""Clause-aware chunking.

Rules:
- A chunk never crosses a page, so every chunk has exactly one citable page.
- New chunks start at clause boundaries (e.g. "8.3.2.1", "A.", "24.", "Q3"/"3)"),
  once the current chunk is big enough. Small clauses are merged with their neighbours.
- Each chunk carries the clause label in force at its start, carried across pages.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MIN_CHARS = 450
MAX_CHARS = 1600

_PATTERNS = [
    re.compile(r"^\s*(\d+(?:\.\d+)+)\.?(?:\s|$)"),        # 8.3.2.1  / 8.3.2.1. text
    re.compile(r"^\s*(\d{1,3})\.\s*$"),                    # "8." alone on a line
    re.compile(r"^\s*(\d{1,3})\.\s*\(1\)"),                # regulation "24. (1) ..."
    re.compile(r"^\s*(?:Q\.?\s*)?(\d{1,2})\)\s+\S"),       # FAQ "3) question"
    re.compile(r"^\s*([A-J])\.\s+[A-Z]"),                  # section letters "A. Static IP"
    re.compile(r"^\s*(?:Regulation|Chapter|CHAPTER|Annexure|ANNEXURE)\s+([\w\-]+)"),
]


def clause_label(line: str) -> str | None:
    for pat in _PATTERNS:
        m = pat.match(line)
        if m:
            return m.group(1)
    return None


@dataclass
class RawChunk:
    page: int | None
    clause: str | None
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return normalize_ws(" ".join(l.strip() for l in self.lines))

    def size(self) -> int:
        return sum(len(l) + 1 for l in self.lines)


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def chunk_page(text: str, page: int | None, carried_clause: str | None) -> tuple[list[RawChunk], str | None]:
    """Split one page into chunks. Returns chunks and the clause label to carry forward."""
    chunks: list[RawChunk] = []
    current = RawChunk(page=page, clause=carried_clause)
    for line in text.splitlines():
        if not line.strip():
            continue
        label = clause_label(line)
        if label:
            carried_clause = label
            if current.size() >= MIN_CHARS:
                chunks.append(current)
                current = RawChunk(page=page, clause=label)
            elif not current.lines:
                current.clause = label
        elif current.size() >= MAX_CHARS:
            chunks.append(current)
            current = RawChunk(page=page, clause=carried_clause)
        current.lines.append(line)
    if current.lines:
        # Merge a tiny tail into the previous chunk of the same page.
        if chunks and current.size() < MIN_CHARS // 3:
            chunks[-1].lines.extend(current.lines)
        else:
            chunks.append(current)
    return chunks, carried_clause


def chunk_clauses(clauses: list[tuple[str | None, str]]) -> list[RawChunk]:
    """Chunk a page-less (DOCX) document: one chunk per numbered clause, with
    unnumbered paragraphs attached to the clause before them."""
    chunks: list[RawChunk] = []
    for label, text in clauses:
        top = label.split(".")[0] if label else None
        if chunks and (label is None or (top == chunks[-1].clause and "." in (label or ""))):
            chunks[-1].lines.append(text)
            continue
        chunks.append(RawChunk(page=None, clause=top, lines=[text]))
    return chunks
