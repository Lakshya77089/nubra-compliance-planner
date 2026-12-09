"""LanceDB index: one table with every chunk, its metadata, a dense vector and a
full-text (BM25) index. Embedded (no server), stored under data/lancedb.

The table is tagged with a hash of the corpus + embedding model, so a changed document
set or model is detected and the index rebuilt instead of silently serving stale data.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("LANCE_LOG", "error")  # silence Rust-side deprecation warnings
import lancedb  # noqa: E402
import numpy as np
import pyarrow as pa

from planner.config import load_pipeline
from collections import Counter

from planner.ingest.build import Chunk, build_corpus, corpus_dir, load_chunks, tables_enabled, write_corpus
from planner.registry import ROOT, load_registry


def db_dir() -> Path:
    """Index location; LANCEDB_DIR lets benchmarks build alternative indexes side by side."""
    return Path(os.environ.get("LANCEDB_DIR", ROOT / "data" / "lancedb"))


DB_DIR = db_dir()  # default location (kept for backwards compatibility)
MODEL_CACHE = Path(os.environ.get("FASTEMBED_CACHE_PATH", ROOT / "data" / "models"))
TABLE = "chunks"


@lru_cache(maxsize=2)
def embedder(name: str):
    from fastembed import TextEmbedding
    return TextEmbedding(name, cache_dir=str(MODEL_CACHE))


@lru_cache(maxsize=2)
def reranker(name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(name, cache_dir=str(MODEL_CACHE))


def embed(texts: list[str], model: str) -> np.ndarray:
    return np.array(list(embedder(model).embed(texts, batch_size=64)), dtype=np.float32)


def search_text(c: Chunk, registry=None, headers: bool = False) -> str:
    """Text that is embedded and full-text indexed. With contextual headers, each chunk is
    prefixed with its document title, issuer, date and section, so a clause that never
    names its subject ("the broker shall...") is still found by queries about the circular
    it belongs to. The text shown to the model and checked for quotes is unchanged."""
    if not headers:
        return c.text
    meta = (registry or load_registry()).get(c.doc_id)
    where = c.section or (f"page {c.page}" if c.page is not None else "")
    return f"{meta.title} ({meta.issuer}, {meta.date}) | {where}\n{c.text}"


def corpus_hash(chunks: list[Chunk], model: str, headers: bool = False) -> str:
    h = hashlib.sha256((model + ("|headers" if headers else "")).encode())
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.text.encode())
    return h.hexdigest()[:16]


def build_index(rebuild_corpus: bool = True) -> dict:
    """ingest -> embed (batched) -> LanceDB table with vector + FTS indexes."""
    cfg = load_pipeline()["retrieval"]
    parse_stats: Counter = Counter()
    if rebuild_corpus or not (corpus_dir() / "chunks.jsonl").exists():
        chunks, pages = build_corpus(load_registry(), stats=parse_stats)
        write_corpus(chunks, pages)
    chunks = load_chunks()
    headers = bool(cfg.get("contextual_headers", False))
    registry = load_registry()
    texts = [search_text(c, registry, headers) for c in chunks]
    vectors = embed(texts, cfg["embedding_model"])
    rows = []
    for c, v, t in zip(chunks, vectors, texts):
        row = asdict(c)
        row["search_text"] = t
        row["page"] = c.page if c.page is not None else -1  # Arrow column stays non-null int
        row["clause"] = c.clause or ""
        row["section"] = c.section or ""
        row["vector"] = v.tolist()
        rows.append(row)
    schema = pa.schema([
        ("chunk_id", pa.string()), ("doc_id", pa.string()), ("document", pa.string()),
        ("page", pa.int32()), ("clause", pa.string()), ("section", pa.string()),
        ("text", pa.string()), ("date", pa.string()), ("issuer", pa.string()),
        ("status", pa.string()), ("authority_rank", pa.int32()), ("search_text", pa.string()),
        ("vector", pa.list_(pa.float32(), vectors.shape[1])),
    ])
    out = db_dir()
    db = lancedb.connect(str(out))
    tbl = db.create_table(TABLE, data=pa.Table.from_pylist(rows, schema=schema), mode="overwrite")
    tbl.create_fts_index("search_text", replace=True)
    info = {"corpus_hash": corpus_hash(chunks, cfg["embedding_model"], headers), "chunks": len(chunks),
            "embedding_model": cfg["embedding_model"], "contextual_headers": headers,
            "tables": tables_enabled(), "pdf_pages_by_parse_method": dict(parse_stats),
            "dim": int(vectors.shape[1])}
    (out / "index_info.json").write_text(json.dumps(info, indent=2))
    return info


def open_table():
    info_file = db_dir() / "index_info.json"
    if not info_file.exists():
        raise RuntimeError("index not built: run `python -m planner ingest`")
    return lancedb.connect(str(db_dir())).open_table(TABLE)
