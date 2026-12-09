"""Chunking: clause-aware where the text has clause numbers, recursive otherwise.

Rules:
- A chunk never crosses a page, so every chunk has exactly one citable page.
- Pages WITH clause markers ("8.3.2.1", "A.", "24. (1)", "3)", "Regulation 25"): new chunks
  start at clause boundaries once the current chunk is big enough; small clauses are merged
  with their neighbours, and each chunk carries the clause label in force at its start.
- Pages WITHOUT any clause marker (or documents with no numbering at all): a recursive
  character splitter (paragraph -> line -> sentence -> word, ~1000 chars, 150 overlap).
- Size cap on every path: any chunk over OVERSIZE characters (e.g. one huge line, or a
  Word document without list numbering) is split recursively, keeping its clause label.
  Without the cap such a chunk would be truncated by the embedding model (512 tokens) and
  could exceed the context budget, so it would never reach the drafting model.
- A clause label is carried across pages until the next clause marker (long clauses span
  several pages). It is a display label only: amendment linking matches quotes, not labels.

Measured on the 16 documents (independent benchmark, 48 labelled key points): this hybrid
reached 48/48 vs 47/48 for clause-only chunking; plain recursive at 1000 chars got 44/48.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MIN_CHARS = 450
MAX_CHARS = 1600
OVERSIZE = 2000          # clause chunks above this are split recursively
RECURSIVE_SIZE = 1000    # target size of recursive pieces
RECURSIVE_OVERLAP = 150  # characters repeated between consecutive recursive pieces

_PATTERNS = [
    re.compile(r"^\s*(\d+(?:\.\d+)+)\.?(?:\s|$)"),        # 8.3.2.1  / 8.3.2.1. text
    re.compile(r"^\s*(\d{1,3})\.\s*$"),                    # "8." alone on a line
    re.compile(r"^\s*(\d{1,3})\.\s*\(1\)"),                # regulation "24. (1) ..."
    re.compile(r"^\s*(?:Q\.?\s*)?(\d{1,2})\)\s+\S"),       # FAQ "3) question"
    re.compile(r"^\s*([A-J])\.\s+[A-Z]"),                  # section letters "A. Static IP"
    # headings: the label must be a number, a roman numeral or a single capital letter
    # ("Chapter III", "Annexure 2", "Regulation 25"), not a word ("Chapter on fees")
    re.compile(r"^\s*(?:Regulation|Chapter|CHAPTER|Annexure|ANNEXURE)\s+(\d+[\w\-]*|[IVXLC]+|[A-Z])\b"),
]
# a dotted number followed by one of these is an amount or a time, not a clause:
# "1.5 crore", "10.00 am", "2.5 % of turnover"
_NOT_A_CLAUSE = re.compile(
    r"^\s*\d+(?:\.\d+)+\.?\s*(?:%|(?:crore|lakh|lakhs|am|a\.m\.|pm|p\.m\.|percent|per cent|times|"
    r"million|billion|hrs|hours|minutes|seconds|mins)\b)", re.I)


def clause_label(line: str) -> str | None:
    if _NOT_A_CLAUSE.match(line):
        return None
    for pat in _PATTERNS:
        m = pat.match(line)
        if m:
            label = m.group(1)
            # "10.00", "3.05": a part after the first with a leading zero is a number, not a clause
            if "." in label and any(len(p) > 1 and p.startswith("0") for p in label.split(".")[1:]):
                return None
            return label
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


# --- recursive splitter --------------------------------------------------------------
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split(text: str, seps: list[str], size: int, overlap: int) -> list[str]:
    """Split on the first separator present; pieces still too long are split again with
    the next (finer) separator; small neighbouring pieces are merged back up to `size`."""
    sep, finer = seps[-1], []
    for i, s in enumerate(seps):
        if s == "" or s in text:
            sep, finer = s, seps[i + 1:]
            break
    pieces = [p for p in (text.split(sep) if sep else list(text)) if p.strip()]
    out: list[str] = []
    small: list[str] = []
    for p in pieces:
        if len(p) < size:
            small.append(p)
            continue
        if small:
            out.extend(_merge(small, sep, size, overlap))
            small = []
        out.extend(_split(p, finer, size, overlap) if finer else [p])
    if small:
        out.extend(_merge(small, sep, size, overlap))
    return out


def _merge(pieces: list[str], sep: str, size: int, overlap: int) -> list[str]:
    """Join pieces into chunks of at most `size`, starting each new chunk with the last
    ~`overlap` characters of the previous one."""
    chunks: list[str] = []
    current: list[str] = []
    total = 0
    for p in pieces:
        add = len(p) + (len(sep) if current else 0)
        if total + add > size and current:
            chunks.append(sep.join(current))
            while total > overlap or (total + add > size and total > 0):
                total -= len(current[0]) + (len(sep) if len(current) > 1 else 0)
                current.pop(0)
        current.append(p)
        total += len(p) + (len(sep) if len(current) > 1 else 0)
    if current:
        chunks.append(sep.join(current))
    return chunks


def recursive_split(text: str, size: int = RECURSIVE_SIZE, overlap: int = RECURSIVE_OVERLAP) -> list[str]:
    return [normalize_ws(t) for t in _split(text, _SEPARATORS, size, overlap) if t.strip()]


def _piece(page: int | None, clause: str | None, text: str) -> RawChunk:
    return RawChunk(page=page, clause=clause, lines=[text])


def _cap(chunks: list[RawChunk], joiner: str = "\n") -> list[RawChunk]:
    """Split any oversized chunk recursively, keeping its page and clause label."""
    out: list[RawChunk] = []
    for c in chunks:
        if len(c.text) > OVERSIZE:
            out.extend(_piece(c.page, c.clause, t) for t in recursive_split(joiner.join(c.lines)))
        else:
            out.append(c)
    return out


# --- public chunkers -----------------------------------------------------------------
def _clause_chunks(text: str, page: int | None, carried_clause: str | None) -> tuple[list[RawChunk], str | None]:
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


def chunk_page(text: str, page: int | None, carried_clause: str | None) -> tuple[list[RawChunk], str | None]:
    """Split one page into chunks. Returns chunks and the clause label to carry forward."""
    if not any(clause_label(l) for l in text.splitlines() if l.strip()):
        # No clause marker on this page: recursive split; the clause from the previous
        # page continues (long clauses span pages).
        return [_piece(page, carried_clause, t) for t in recursive_split(text)], carried_clause
    chunks, carried = _clause_chunks(text, page, carried_clause)
    return _cap(chunks), carried


def chunk_clauses(clauses: list[tuple[str | None, str]]) -> list[RawChunk]:
    """Chunk a page-less (DOCX) document: one chunk per numbered clause, with
    unnumbered paragraphs attached to the clause before them; oversized ones are split."""
    chunks: list[RawChunk] = []
    for label, text in clauses:
        top = label.split(".")[0] if label else None
        if chunks and (label is None or (top == chunks[-1].clause and "." in (label or ""))):
            chunks[-1].lines.append(text)
            continue
        chunks.append(RawChunk(page=None, clause=top, lines=[text]))
    return _cap(chunks, joiner="\n\n")
