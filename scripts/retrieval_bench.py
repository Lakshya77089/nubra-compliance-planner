"""Retrieval benchmark: does the context handed to the draft step contain the passages a
correct answer must cite? No draft LLM calls, so comparing retrieval setups costs $0.

    python scripts/retrieval_bench.py                      # all variants below
    python scripts/retrieval_bench.py --only baseline,headers

For every eval scenario the analyze step's output (sub-questions + search queries) is
computed once with the selected analyze model and cached in reports/retrieval_bench/
analyze.json, so each variant sees exactly the same queries. Each variant gets its own
index under data/bench/<name>/ (built once).

Metrics, over the key points of eval/scenarios.jsonl that list expected citations:
  hit@ctx   a passage from an expected document within +/-1 page is in the context
            (Word documents have no pages: same document counts)
  exact@ctx same, but exact page
  doc@ctx   at least one passage from an expected document is in the context
  ms        mean retrieval latency per scenario, warm (embedding + search + rerank)
  tokens    mean context size given to the draft step
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import csv
import json
import os
import pathlib
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "retrieval_bench"
BENCH = ROOT / "data" / "bench"

# name -> overrides of pipeline.yaml "retrieval"
VARIANTS: dict[str, dict] = {
    "baseline": {},
    "headers": {"contextual_headers": True},
    "rerank-minilm-l12": {"reranker_model": "Xenova/ms-marco-MiniLM-L-12-v2"},
    "rerank-jina-turbo": {"reranker_model": "jinaai/jina-reranker-v1-turbo-en"},
    "rerank-bge-v2-m3-int8": {"reranker_model": "BAAI/bge-reranker-v2-m3-int8"},
    "embed-bge-base": {"embedding_model": "BAAI/bge-base-en-v1.5"},
    "embed-arctic-m": {"embedding_model": "snowflake/snowflake-arctic-embed-m"},
    "rerank-24x700": {"rerank_candidates": 24, "rerank_chars": 700},
    "headers+jina-turbo": {"contextual_headers": True, "reranker_model": "jinaai/jina-reranker-v1-turbo-en"},
    # same retrieval as production, but the corpus is parsed with tables as markdown rows
    "headers+jina+tables": {"contextual_headers": True, "reranker_model": "jinaai/jina-reranker-v1-turbo-en",
                            "ingest_tables": True},
    # production config as it is in pipeline.yaml (hybrid chunker after the robustness fixes)
    "production": {},
    "production-no-synonyms": {"synonyms_file": None},
}


async def analyze_all(scenarios: list[dict]) -> dict[str, dict]:
    path = OUT / "analyze.json"
    have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [s for s in scenarios if s["id"] not in have]
    if todo:
        from planner.__main__ import load_dotenv
        load_dotenv()
        from planner.config import load_models, load_selected
        from planner.llm.cache import ResponseCache
        from planner.llm.gateway import Gateway
        from planner.llm.ledger import Ledger, RequestUsage
        from planner.pipeline.planner import _validator, prompt
        from planner.pipeline.schemas import AnalyzeOut
        models = load_models()
        chain = load_selected(models)["analyze"].chain()
        gw = Gateway(models, cache=ResponseCache(ROOT / "data" / "optimize_cache.db"))
        sem = asyncio.Semaphore(4)

        async def one(s):
            async with sem:
                r = await gw.run("analyze", chain, prompt("analyze"), f"Scenario:\n{s['scenario']}", 700,
                                 RequestUsage([Ledger(0.05)]), validate=_validator(AnalyzeOut))
                have[s["id"]] = {"sub_questions": r.value.sub_questions,
                                 "search_queries": r.value.search_queries, "model": r.model}
        await asyncio.gather(*[one(s) for s in todo])
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(have, indent=1, ensure_ascii=False), encoding="utf-8")
    return have


def hit(chunks, cits, tol: int) -> bool:
    for c in chunks:
        for e in cits:
            if c.doc_id != str(e["document"]).zfill(2):
                continue
            if e.get("page") is None or c.page is None or abs(c.page - e["page"]) <= tol:
                return True
    return False


def run_variant(name: str, overrides: dict, scenarios: list[dict], analysis: dict) -> dict:
    base = yaml.safe_load((ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(base)
    overrides = dict(overrides)
    tables = overrides.pop("ingest_tables", None)
    cfg["retrieval"].update(overrides)
    cfg.setdefault("ingest", {})["tables"] = bool(tables)
    vdir = BENCH / name
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "pipeline.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    os.environ["PIPELINE_CONFIG"] = str(vdir / "pipeline.yaml")
    # Corpus and index are keyed by everything that shapes them (chunker + parser code,
    # tables, embedding model, headers), so a code change can never reuse a stale index.
    import hashlib
    from planner.ingest import chunker, pdf
    code = hashlib.sha1((pathlib.Path(chunker.__file__).read_bytes() + pdf.PARSER_VERSION.encode())).hexdigest()[:8]
    corpus_key = f"corpus-{code}-t{int(bool(tables))}"
    r_cfg = cfg["retrieval"]
    index_key = hashlib.sha1(f"{corpus_key}|{r_cfg['embedding_model']}|{r_cfg.get('contextual_headers', False)}"
                             .encode()).hexdigest()[:10]
    os.environ["CORPUS_DIR"] = str(BENCH / corpus_key)
    os.environ["LANCEDB_DIR"] = str(BENCH / f"idx-{index_key}")

    from planner.ingest.build import build_corpus, corpus_dir, write_corpus
    from planner.registry import load_registry
    from planner.retrieval.index import build_index, db_dir
    from planner.retrieval.retriever import Retriever
    if not (corpus_dir() / "chunks.jsonl").exists():
        write_corpus(*build_corpus(load_registry(), tables=bool(tables)))
        print(f"  built corpus {corpus_key}", flush=True)
    if not (db_dir() / "index_info.json").exists():
        t = time.perf_counter()
        build_index(rebuild_corpus=False)
        print(f"  built index idx-{index_key} in {time.perf_counter() - t:.0f}s", flush=True)
    r = Retriever()
    r.warm_up()

    kp_total = kp_hit = kp_exact = kp_doc = 0
    lat, toks, per_scenario = [], [], {}
    for s in scenarios:
        a = analysis[s["id"]]
        t = time.perf_counter()
        res = r.retrieve_sync(s["scenario"], a["search_queries"], a["sub_questions"])
        lat.append((time.perf_counter() - t) * 1000)
        chunks = [x.chunk for x in res.chunks]
        toks.append(sum(len(c.text) // 3 + 16 for c in chunks))
        missed = []
        for kp in s["key_points"]:
            cits = kp.get("citations") or []
            if not cits:
                continue
            kp_total += 1
            h = hit(chunks, cits, 1)
            kp_hit += h
            kp_exact += hit(chunks, cits, 0)
            kp_doc += hit(chunks, [{"document": e["document"], "page": None} for e in cits], 0)
            if not h:
                missed.append(kp["id"])
        per_scenario[s["id"]] = missed
    return {"variant": name, "key_points": kp_total,
            "hit@ctx": round(kp_hit / kp_total, 3), "exact@ctx": round(kp_exact / kp_total, 3),
            "doc@ctx": round(kp_doc / kp_total, 3),
            "ms": round(statistics.fmean(lat)), "p95_ms": round(sorted(lat)[int(0.95 * (len(lat) - 1))]),
            "tokens": round(statistics.fmean(toks)), "missed": per_scenario}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--eval", default=str(ROOT / "eval" / "scenarios.jsonl"))
    a = ap.parse_args()
    scenarios = [json.loads(l) for l in open(a.eval, encoding="utf-8") if l.strip()]
    analysis = asyncio.run(analyze_all(scenarios))
    names = [n for n in a.only.split(",") if n] or list(VARIANTS)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in names:
        print(f"variant {n} ...", flush=True)
        # each variant in a fresh process: config and model caches are module-level
        import subprocess
        p = subprocess.run([sys.executable, __file__, "--_one", n, "--eval", a.eval],
                           capture_output=True, text=True, cwd=ROOT)
        if p.returncode != 0:
            print(p.stdout[-2000:], p.stderr[-3000:])
            continue
        row = json.loads(p.stdout.strip().splitlines()[-1])
        rows.append(row)
        print(f"  hit@ctx {row['hit@ctx']}  exact {row['exact@ctx']}  doc {row['doc@ctx']}  "
              f"{row['ms']} ms (p95 {row['p95_ms']})  ~{row['tokens']} tokens", flush=True)
    # merge into the existing table: re-run variants replace their row, others are kept
    fields = [k for k in rows[0] if k != "missed"]
    old = []
    if (OUT / "results.csv").exists():
        with open(OUT / "results.csv", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["variant"] not in {x["variant"] for x in rows}]
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + rows)
    missed = json.loads((OUT / "missed.json").read_text()) if (OUT / "missed.json").exists() else {}
    missed.update({r["variant"]: r["missed"] for r in rows})
    (OUT / "missed.json").write_text(json.dumps(missed, indent=1))
    print(f"wrote {OUT / 'results.csv'}")


if __name__ == "__main__":
    if "--_one" in sys.argv:
        i = sys.argv.index("--_one")
        name = sys.argv[i + 1]
        ev = sys.argv[sys.argv.index("--eval") + 1]
        sc = [json.loads(l) for l in open(ev, encoding="utf-8") if l.strip()]
        an = json.loads((OUT / "analyze.json").read_text(encoding="utf-8"))
        print(json.dumps(run_variant(name, VARIANTS[name], sc, an)))
    else:
        main()
