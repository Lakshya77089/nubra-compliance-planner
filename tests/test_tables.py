"""Table-aware PDF parsing: markdown rows in reading order, and per-page fallbacks."""
from pathlib import Path

import pymupdf as fitz
import pytest

from planner.ingest import pdf as pdfmod
from planner.ingest.pdf import _markdown, parse_pdf
from planner.pipeline.verify import quote_score
from planner.registry import ROOT

RAW = ROOT / "data" / "raw"


def _pdf_with_table(path: Path) -> Path:
    """One page: a sentence, a 3x3 ruled table, a sentence."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Text above the table.", fontsize=11)
    x, y, w, h = 72, 110, 150, 24
    cells = [["Platform", "Algo allowed", "NNF id"],
             ["IBT", "N", "111111111111"],
             ["Client Direct API", "Y", "444444444444"]]
    for r, row in enumerate(cells):
        for c, val in enumerate(row):
            page.draw_rect(fitz.Rect(x + c * w, y + r * h, x + (c + 1) * w, y + (r + 1) * h), width=0.8)
            page.insert_text((x + c * w + 4, y + r * h + 16), val, fontsize=10)
    page.insert_text((72, 220), "Text below the table.", fontsize=11)
    doc.save(path)
    return path


def test_table_becomes_markdown_rows_in_reading_order(tmp_path):
    p = parse_pdf(_pdf_with_table(tmp_path / "t.pdf"), tables=True)[0]
    assert p.method == "tables"
    lines = p.text.splitlines()
    assert lines[0] == "Text above the table."
    assert lines[-1] == "Text below the table."
    assert "| Client Direct API | Y | 444444444444 |" in lines
    assert lines.index("| Platform | Algo allowed | NNF id |") + 1 == lines.index("|---|---|---|")
    # the table's text appears once (as rows), not also as flat lines
    assert sum("444444444444" in l for l in lines) == 1


def test_tables_off_is_the_flat_text(tmp_path):
    p = parse_pdf(_pdf_with_table(tmp_path / "t.pdf"), tables=False)[0]
    assert p.method == "flat"
    assert "|" not in p.text and "444444444444" in p.text


def test_table_step_error_falls_back_to_flat_text(tmp_path, monkeypatch):
    path = _pdf_with_table(tmp_path / "t.pdf")
    flat = parse_pdf(path, tables=False)[0].text

    def boom(self, *a, **k):
        raise RuntimeError("detector crashed")
    monkeypatch.setattr(fitz.Page, "find_tables", boom)
    p = parse_pdf(path, tables=True)[0]
    assert p.method == "flat_fallback"
    assert p.text == flat


def test_bad_detections_are_rejected():
    class Tab:
        def __init__(self, rows, bbox=(0, 0, 100, 100)):
            self._rows, self.bbox = rows, bbox

        def extract(self):
            return self._rows

    class FakePage:
        def __init__(self, text):
            self.text = text

        def get_text(self, *_a, **_k):
            return self.text

    ok = Tab([["a", "b"], ["c", "d"]])
    assert pdfmod._table_rows(FakePage("a b c d"), ok, set()) == [["a", "b"], ["c", "d"]]
    assert pdfmod._table_rows(FakePage("a b"), Tab([["a", "b"]]), set()) is None          # one row
    assert pdfmod._table_rows(FakePage("a c"), Tab([["a"], ["c"]]), set()) is None        # one column
    # cells hold far less than the text inside the box: a bad detection
    assert pdfmod._table_rows(FakePage("a b c d " + "x" * 50), ok, set()) is None
    # rows that are only page header/footer text are dropped
    rows = pdfmod._table_rows(FakePage("a b c d Non-Confidential"),
                              Tab([["a", "b"], ["c", "d"], ["", "Non-Confidential"]]), {"non-confidential"})
    assert rows == [["a", "b"], ["c", "d"]]


def test_markdown_pads_ragged_rows():
    assert _markdown([["h1", "h2", "h3"], ["x"]]) == ["| h1 | h2 | h3 |", "|---|---|---|", "| x |  |  |"]


def test_quotes_still_match_table_rows():
    """The verifier ignores the pipes, so a quote copied from a row still verifies."""
    row = "| 5 | Client Direct API (Facility provided by TM to Clients) | Y | 444444444444 |"
    assert quote_score("Client Direct API (Facility provided by TM to Clients) Y 444444444444", row) >= 88


@pytest.mark.skipif(not (RAW / "12_NSE_2026-11-20_Static-IP-Undertaking.pdf").exists(), reason="corpus not present")
def test_real_tables_keep_rows_together():
    p12 = parse_pdf(RAW / "12_NSE_2026-11-20_Static-IP-Undertaking.pdf", tables=True)[1]
    assert p12.method == "tables"
    assert any(l.startswith("| Undertaking not obtained") and "Rs. 5,000/- per client" in l
               for l in p12.text.splitlines())
    p05 = parse_pdf(RAW / "05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf", tables=True)[1]
    text = p05.text
    assert "| 5 | Client Direct API" in text and "| Y | 444444444444 |" in text
    assert text.index("1.3.6.5.") < text.index("| Sl No |")  # text above the table stays above it
    assert "Non-Confidential |" not in text                   # footer is not a table row
