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
from planner.ingest.build import INDEX_DIR, Chunk, build_corpus, load_chunks, write_corpus
from planner.registry import ROOT, load_registry

DB_DIR = ROOT / "data" / "lancedb"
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


def corpus_hash(chunks: list[Chunk], model: str) -> str:
    h = hashlib.sha256(model.encode())
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.text.encode())
    return h.hexdigest()[:16]


def build_index(rebuild_corpus: bool = True) -> dict:
    """ingest -> embed (batched) -> LanceDB table with vector + FTS indexes."""
    cfg = load_pipeline()["retrieval"]
    if rebuild_corpus or not (INDEX_DIR / "chunks.jsonl").exists():
        chunks, pages = build_corpus(load_registry())
        write_corpus(chunks, pages)
    chunks = load_chunks()
    vectors = embed([c.text for c in chunks], cfg["embedding_model"])
    rows = []
    for c, v in zip(chunks, vectors):
        row = asdict(c)
        row["page"] = c.page if c.page is not None else -1  # Arrow column stays non-null int
        row["clause"] = c.clause or ""
        row["section"] = c.section or ""
        row["vector"] = v.tolist()
        rows.append(row)
    schema = pa.schema([
        ("chunk_id", pa.string()), ("doc_id", pa.string()), ("document", pa.string()),
        ("page", pa.int32()), ("clause", pa.string()), ("section", pa.string()),
        ("text", pa.string()), ("date", pa.string()), ("issuer", pa.string()),
        ("status", pa.string()), ("authority_rank", pa.int32()),
        ("vector", pa.list_(pa.float32(), vectors.shape[1])),
    ])
    db = lancedb.connect(str(DB_DIR))
    tbl = db.create_table(TABLE, data=pa.Table.from_pylist(rows, schema=schema), mode="overwrite")
    tbl.create_fts_index("text", replace=True)
    info = {"corpus_hash": corpus_hash(chunks, cfg["embedding_model"]), "chunks": len(chunks),
            "embedding_model": cfg["embedding_model"], "dim": int(vectors.shape[1])}
    (DB_DIR / "index_info.json").write_text(json.dumps(info, indent=2))
    return info


def open_table():
    info_file = DB_DIR / "index_info.json"
    if not info_file.exists():
        raise RuntimeError("index not built: run `python -m planner ingest`")
    return lancedb.connect(str(DB_DIR)).open_table(TABLE)
