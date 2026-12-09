"""Fuzzy quote matching shared by the citation verifier, the eval scorer and the registry
(which links amendments by quote). Punctuation, quote marks, dashes, table pipes and
line-break hyphenation are ignored; partial_ratio finds the best-matching substring."""
from __future__ import annotations

import re

from rapidfuzz import fuzz

MIN_QUOTE_CHARS = 12

_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
                        "—": "-", " ": " ", "": " ", "•": " "})


def norm(s: str) -> str:
    s = s.translate(_TRANS).lower()
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)  # words hyphen-broken across lines
    s = re.sub(r"[^\w\s%₹.]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def quote_score(quote: str, text: str) -> float:
    q, t = norm(quote), norm(text)
    if len(q) < MIN_QUOTE_CHARS:
        return 0.0
    if q in t:
        return 100.0
    return fuzz.partial_ratio(q, t)
