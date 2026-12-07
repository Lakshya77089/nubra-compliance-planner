"""PDF parsing: page text with repeated headers/footers and (optionally) footnotes removed.

Page numbers are kept exactly as the PDF's 1-based page index, because citations must
point to a page a reader can open.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz

_PAGE_OF = re.compile(r"^\s*page\s+\d+\s+of\s+\d+\s*$", re.I)
_BARE_NUM = re.compile(r"^\s*\d{1,3}\s*$")
EDGE_LINES = 4  # how many lines at the top/bottom of a page may be header/footer


@dataclass
class Page:
    number: int  # 1-based
    text: str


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
              strip_footnotes: bool = False) -> list[Page]:
    doc = fitz.open(path)
    small = _body_font_size(doc) * 0.88 if strip_footnotes else None
    raw = [_page_lines(p, small) for p in doc]

    # Header/footer detection: a normalised line that appears near the top or bottom
    # edge on at least half of the pages is boilerplate.
    edge_counts: Counter[str] = Counter()
    for lines in raw:
        nonempty = [l for l in lines if l.strip()]
        edges = set(_norm(l) for l in nonempty[:EDGE_LINES] + nonempty[-EDGE_LINES:])
        edge_counts.update(edges)
    threshold = max(2, len(raw) // 2)
    boiler = {k for k, v in edge_counts.items() if v >= threshold and k}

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
        pages.append(Page(number=i, text="\n".join(kept)))
    return pages
