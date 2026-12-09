"""PDF parsing: page text with repeated headers/footers and (optionally) footnotes removed.

Page numbers are kept exactly as the PDF's 1-based page index, because citations must
point to a page a reader can open.

Table-aware parsing (pipeline.yaml ingest.tables; off = flat text only)
------------------------------------------------------------------------
Implemented: step 1 below with the find_tables -> flat-text fallbacks. Docling is not
wired in (step 3 only if measurements show tables still fail).
Measured: 205 tables on 154 of the 596 PDF pages (26%; mostly docs 10, 11, 15, 16, plus
the NNF ID table in 05 and the penalty table in 12). Today PyMuPDF flattens them into
run-on text, so rows and columns lose their pairing.

Plan:
  1. Keep PyMuPDF (PDF) and python-docx (DOCX). On pages where `page.find_tables()` finds
     tables, write each table as markdown rows (| IBT | N | 111111111111 |) and keep the
     rest of the page text as today. Same library, so the Docker image doesn't grow; it
     runs at build time only (~90 s for the corpus).
  2. Measure before adopting, as for retrieval:
     - scripts/retrieval_bench.py: the right page must still reach the draft context ($0);
     - the eval: table-dependent scenarios (NNF IDs in s05, the doc 12 penalty table);
     - citation drop rate must not rise (quotes are checked against chunk text, so the
       table format changes what the model can quote).
  3. Only if tables still fail: Docling on the table pages, as an optional extra
     (pip extra / build arg) so the default image stays light.

Fallbacks, per page, so one bad page never breaks ingestion:
  Docling (optional, if installed and enabled)
    -> on error or timeout: PyMuPDF find_tables() -> markdown rows
    -> on error, or a table with < 2 rows / < 2 columns, or cells that cover < 50% of
       the table's own text (a bad detection): the current flat page text (this file)
  Log which method produced each page (count per method in index_info.json), so a
  silent fallback is visible. Page numbers stay the PDF index on every path.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz

log = logging.getLogger("planner.ingest")

_PAGE_OF = re.compile(r"^\s*page\s+\d+\s+of\s+\d+\s*$", re.I)
_BARE_NUM = re.compile(r"^\s*\d{1,3}\s*$")
EDGE_LINES = 4  # how many lines at the top/bottom of a page may be header/footer
PARSER_VERSION = "3"  # bump when the output changes, so cached parses are rebuilt
MIN_TABLE_COVERAGE = 0.5  # cells must hold at least this share of the text in the table's box


@dataclass
class Page:
    number: int  # 1-based
    text: str
    method: str = "flat"  # flat | tables | flat_fallback (table step raised an error)


def _cell(c: str | None) -> str:
    return re.sub(r"\s+", " ", (c or "").replace("|", "/")).strip()


def _has_rulings(page: fitz.Page) -> bool:
    """find_tables() detects tables from ruling lines; a page without any vector line has
    no detectable table, so the (slow) detection is skipped there."""
    return any(item[0] in ("l", "re") for d in page.get_drawings() for item in d["items"])


def _table_rows(page: fitz.Page, tab, boiler: set[str]) -> list[list[str]] | None:
    """Rows of a detected table, or None if the detection looks wrong: fewer than 2 rows
    or 2 columns, or cells that capture less than half of the text inside the table's box.
    Rows holding only page header/footer text (e.g. "Non-Confidential") are dropped."""
    rows = [[_cell(c) for c in r] for r in tab.extract()]
    # coverage over every extracted cell (header/footer text inside the box counts too)
    cells = sum(len(re.sub(r"\s", "", c)) for r in rows for c in r)
    region = len(re.sub(r"\s", "", page.get_text("text", clip=tab.bbox)))
    if region and cells / region < MIN_TABLE_COVERAGE:
        return None
    rows = [r for r in rows if any(r) and not all(_norm(c) in boiler for c in r if c)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None
    return rows


def _markdown(rows: list[list[str]]) -> list[str]:
    width = max(len(r) for r in rows)
    out = []
    for i, r in enumerate(rows):
        out.append("| " + " | ".join(r + [""] * (width - len(r))) + " |")
        if i == 0:
            out.append("|" + "---|" * width)
    return out


def _table_page_lines(page: fitz.Page, small: float | None,
                      boiler: set[str] = frozenset()) -> tuple[list[str] | None, str]:
    """Lines of a page with each good table written as markdown rows at its place in the
    reading order, or (None, method) meaning "use the flat text". Never raises."""
    try:
        if not _has_rulings(page):
            return None, "flat"
        tables = []
        for tab in page.find_tables().tables:
            rows = _table_rows(page, tab, boiler)
            if rows:
                tables.append((fitz.Rect(tab.bbox), _markdown(rows)))
        if not tables:
            return None, "flat"
        height = page.rect.height
        lines: list[str] = []
        placed: set[int] = set()
        # reading order: the content stream may draw a table before the text above it
        all_lines = [ln for b in page.get_text("dict")["blocks"] for ln in b.get("lines", [])]
        all_lines.sort(key=lambda ln: (round(ln["bbox"][1]), ln["bbox"][0]))
        for line in all_lines:
            spans = line.get("spans", [])
            text = "".join(s["text"] for s in spans)
            if not text.strip():
                continue
            if small is not None:  # same footnote rule as _page_lines
                size = max((s["size"] for s in spans), default=0)
                if line["bbox"][1] > height * 0.45 and size < small:
                    continue
            x0, y0, x1, y1 = line["bbox"]
            centre = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)
            inside = next((k for k, (r, _) in enumerate(tables) if centre in r), None)
            if inside is None:
                for k, (r, md) in enumerate(tables):  # a table that ended above this line
                    if k not in placed and r.y1 <= y0:
                        lines.extend(md)
                        placed.add(k)
                lines.append(text)
            elif inside not in placed:  # first line inside a table: emit the whole table
                lines.extend(tables[inside][1])
                placed.add(inside)
        for k, (_, md) in enumerate(tables):
            if k not in placed:
                lines.extend(md)
        return lines, "tables"
    except Exception as e:  # noqa: BLE001 - one bad page must never break ingestion
        log.warning("table step failed on page %d, using flat text: %r", page.number + 1, e)
        return None, "flat_fallback"


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _page_lines(page: fitz.Page, drop_small_font_below: float | None) -> list[str]:
    """Lines of a page. If drop_small_font_below is set, lines whose font is smaller than
    that size and that sit in the lower part of the page are treated as footnotes."""
    if drop_small_font_below is None:
        return page.get_text("text").splitlines()
    lines: list[str] = []
    height = page.rect.height
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(s["text"] for s in spans)
            if not text.strip():
                continue
            size = max((s["size"] for s in spans), default=0)
            in_lower_part = line["bbox"][1] > height * 0.45
            if in_lower_part and size < drop_small_font_below:
                continue
            lines.append(text)
    return lines


def _body_font_size(doc: fitz.Document) -> float:
    sizes: Counter[float] = Counter()
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for s in line.get("spans", []):
                    sizes[round(s["size"], 1)] += len(s["text"])
    return sizes.most_common(1)[0][0] if sizes else 11.0


def parse_pdf(path: Path, page_range: tuple[int, int] | None = None,
              strip_footnotes: bool = False, tables: bool = False) -> list[Page]:
    doc = fitz.open(path)
    small = _body_font_size(doc) * 0.88 if strip_footnotes else None
    raw = [_page_lines(p, small) for p in doc]
    methods = ["flat"] * len(raw)

    # Header/footer detection: a normalised line that appears near the top or bottom
    # edge on at least half of the pages is boilerplate.
    edge_counts: Counter[str] = Counter()
    for lines in raw:
        nonempty = [l for l in lines if l.strip()]
        edges = set(_norm(l) for l in nonempty[:EDGE_LINES] + nonempty[-EDGE_LINES:])
        edge_counts.update(edges)
    threshold = max(2, len(raw) // 2)
    boiler = {k for k, v in edge_counts.items() if v >= threshold and k}

    # Tables: swap in the table-aware lines of pages with good tables. Header/footer
    # detection above runs on the flat text, so it is identical with tables on or off.
    if tables:
        for i, page in enumerate(doc):
            if page_range and not (page_range[0] <= i + 1 <= page_range[1]):
                continue
            lines, methods[i] = _table_page_lines(page, small, boiler)
            if lines is not None:
                raw[i] = lines

    pages: list[Page] = []
    for i, lines in enumerate(raw, start=1):
        if page_range and not (page_range[0] <= i <= page_range[1]):
            continue
        nonempty_idx = [j for j, l in enumerate(lines) if l.strip()]
        edge_idx = set(nonempty_idx[:EDGE_LINES] + nonempty_idx[-EDGE_LINES:])
        kept = []
        for j, line in enumerate(lines):
            if not line.strip():
                continue
            if _PAGE_OF.match(line):
                continue
            if j in edge_idx and (_norm(line) in boiler or _BARE_NUM.match(line)):
                continue
            kept.append(line.rstrip())
        pages.append(Page(number=i, text="\n".join(kept), method=methods[i - 1]))
    return pages
