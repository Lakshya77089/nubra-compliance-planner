"""SQLite cache of model outputs, keyed by (step, model, prompt hash).

Used by the optimizer: combinations that share a model on an upstream step (e.g. the same
`analyze` model) reuse that step's output instead of paying for it again. Calls are
temperature 0, so a cached answer is a fair stand-in. The cached call's token counts and
cost are still reported, so cost-per-answer in the optimizer report is the real cost
of the combination, while the money actually spent is lower.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CachedCall:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class ResponseCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, text TEXT, "
                             "input_tokens INT, output_tokens INT, latency_ms REAL)")
            self._db.commit()
        self.hits = self.misses = 0

    @staticmethod
    def key(step: str, model: str, system: str, user: str, max_tokens: int) -> str:
        h = hashlib.sha256()
        for part in (step, model, str(max_tokens), system, user):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def get(self, key: str) -> CachedCall | None:
        with self._lock:
            row = self._db.execute("SELECT text, input_tokens, output_tokens, latency_ms FROM calls WHERE key=?",
                                   (key,)).fetchone()
        if row:
            self.hits += 1
            return CachedCall(*row)
        self.misses += 1
        return None

    def put(self, key: str, c: CachedCall) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?)",
                             (key, c.text, c.input_tokens, c.output_tokens, c.latency_ms))
            self._db.commit()
