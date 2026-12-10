# Compliance Planner: Design (HLD + LLD)

An engineering exercise, not legal advice.

This document describes the system as built. For scaling it further (scale targets, the decision log, the roadmap), see [HLD.md](HLD.md).

---

## 1. Problem statement

Indian brokers, algo-trading platforms and research analysts must follow SEBI and NSE rules on algorithmic trading. These rules are spread across 16 circulars and regulations, about 640 pages of PDF and Word. Some documents amend or replace earlier ones, so the newest document on a topic is not always the one that applies, and an old one is not always void.

**Input:** a free-text business scenario, for example *"A fintech app with no SEBI registration wants to place orders for its users through a broker's API using one shared API key."*

**Output:**

| Part | Contents |
|---|---|
| **Plan** | The steps and conditions needed to do it compliantly. Each step has the rule that requires it and a citation: document, page, short quote. |
| **Not allowed** | What the rules forbid, each with the nearest allowed alternative. |
| **Open questions** | What the documents don't settle, stated as open, not guessed. |
| **Relied on** | Which document won where two conflict. The rule currently in force wins. |

### What makes it hard

| Difficulty | Consequence for the design |
|---|---|
| An LLM will invent rules, quotes and page numbers | Every citation must be checked against the real page text in code, not by trust |
| Documents conflict, and some are superseded or amended | Retrieval must know which document is in force and pull amendments in |
| Free tiers and paid models differ wildly in price and quality | Models must be swappable by config, and the system must pick the cheapest combination that meets a quality bar |
| Providers rate-limit, time out and fail; many users call at once | Rate limiting, retries, fallback and hard cost caps are needed, and totals must stay exact under parallel load |
| "Is the answer good?" must be measured, not felt | An eval set with accuracy, hallucination rate, cost and latency, used by the model search |

### Quality attributes (what the reviewers judge)

1. **Correct and backed by a source:** every claim is cited, and every citation is verified.
2. **As cheap as that quality allows:** automatic model selection under a search budget.
3. **Keeps working under load and provider failure:** 25+ parallel requests, rate limits respected, never overspends.

---

## 2. High-level design (HLD)

### 2.1 System context

```mermaid
flowchart LR
    U[Developer / web user] -->|HTTP JSON or SSE| S[Compliance Planner service]
    C[nubra_client Python package] -->|HTTP| S
    S -->|Chat Completions / Messages API| P[(LLM providers:<br/>OpenRouter, OpenAI,<br/>Anthropic, Ollama...)]
    D[(16 SEBI/NSE documents)] -->|ingest once| S
    O[Operator] -->|optimize / eval CLI| S
    S -->|/metrics| M[Prometheus + Grafana]
```

### 2.2 Components and why each is needed

```mermaid
flowchart TB
    subgraph Offline["Offline (build time / CLI)"]
        REG[Document registry<br/>documents.yaml] --> ING[Ingest: parse, clean, chunk]
        ING --> HDR[Contextual header:<br/>title, issuer, date, section]
        HDR --> EMB[Embed bge-small]
        EMB --> IDX[(LanceDB: vectors + BM25<br/>chunks.jsonl, pages.jsonl)]
        EV[Eval harness] --> OPT[Optimizer]
        OPT --> SEL[selected.yaml + optimize.csv]
        IDX --> RB[Retrieval benchmark]
    end

    subgraph Online["Online (per request)"]
        API[FastAPI API layer<br/>auth, inbound limit, errors, SSE] --> PL[Planner pipeline]
        PL --> AN[1 Analyze LLM]
        PL --> RET[2 Retriever: hybrid, in-force,<br/>rerank jina-turbo, amendments, evidence]
        PL --> DR[3 Draft LLM]
        PL --> VER[4 Verifier: quote match,<br/>superseded check, optional judge]
        PL --> REP[5 Repair: one re-draft]
        AN & DR & VER --> GW[LLM gateway]
        GW --> KP[Key pool]
        GW --> RL[Rate limiter per model]
        GW --> LED[Cost ledger]
        GW --> AD[Adapters: openai / anthropic / fake]
    end

    IDX --> RET
    SEL --> PL
    AD --> PROV[(LLM providers)]
    RL & LED & KP -.optional shared state.-> R[(Redis)]
```

| Component | What it does | Why it is needed (the problem it solves) |
|---|---|---|
| **Document registry** (`config/documents.yaml`) | Records each document's SHA-256, date, issuer, status (in force or superseded), `superseded_by`, and which clauses another document amends | "Rule in force wins" can't be inferred reliably from text, so it is curated once and used everywhere. The checksum stops the service answering from a changed or unknown file. |
| **Ingest** (`planner/ingest/`) | PDF/DOCX parsing, header/footer/footnote stripping, **hybrid chunking** (clause-aware where clause numbers exist, recursive with overlap where they don't, size cap of 2,000 characters everywhere), never crossing a page; stops with an error if a document yields no text (scanned PDF) | Citations need an exact page; clause boundaries keep one rule per chunk; the recursive fallback and size cap keep unstructured or oddly formatted documents searchable instead of becoming one giant, truncated chunk. |
| **Embeddings + LanceDB** | Local embeddings (no API cost) of each chunk *with a contextual header* (document title, issuer, date, section), stored in an embedded vector + full-text index | Hybrid search: vectors catch paraphrases ("hidden logic" vs "black box"), BM25 catches exact regulatory terms ("Regulation 2(1)(ia)"). The header lets a clause that never names its subject ("the broker shall…") be found by queries about its circular. Embedded means no extra server to run. |
| **Cross-encoder reranker** (`jina-reranker-v1-turbo-en`, local) | Re-scores the fused candidates against the scenario | Vector and BM25 scores are rough; a cross-encoder reads query and passage together and picks the 14 passages the draft actually needs. It was the measured bottleneck: swapping it moved page recall more than any embedding model. |
| **Retrieval benchmark** (`scripts/retrieval_bench.py`) | Checks whether the labelled page of each key point reaches the draft context, with no draft LLM calls | Lets retrieval changes be judged by numbers at $0 and in about a minute, instead of by full evals. |
| **API layer** (`planner/api/`) | `POST /v1/plan`, SSE stream, optional API-key auth, inbound rate limit, in-flight cap, JSON error envelope, request IDs | The spec's contract (§4.4). It also protects the service: overload returns a clean 503 instead of a crash. |
| **Analyze step** (LLM) | Turns the scenario into sub-questions and search queries | Scenarios are vague and mix several issues; one query would miss most of the relevant rules. |
| **Retriever** | Hybrid search per query → RRF fusion → superseded-document penalty → amendment linking → cross-encoder rerank → evidence check → token-budget packing | Gets the *right* clauses in force into a small context: cheaper calls, fewer hallucinations. The evidence check marks questions the documents don't cover, so they become open questions instead of guesses. |
| **Draft step** (LLM) | Writes plan, not-allowed and open questions, citing a chunk ID plus a word-for-word quote | The model never writes document names or page numbers; code fills those in from the chunk ID, so they can't be invented. |
| **Verifier** | Fuzzy-matches each quote against the source text of the chunk it cites, drops citations to superseded documents, optional LLM judge for "does the quote support the claim" | Measured hallucination prevention: invented quotes are caught in code (31 were caught in eval runs). |
| **Repair** | If most claims lost their citations, re-draft once with the failures listed; still-unsupported claims become open questions | "Don't guess": an unsupported claim is downgraded, not shown as fact. |
| **LLM gateway** (`planner/llm/gateway.py`) | One entry point for every model call: budget reservation, rate limit, retries with backoff, timeouts, JSON repair, fallback chain, settle cost | §4.3. Centralising it means every step gets the same protections, and cost totals are exact. |
| **Adapters** (`providers.py`) | `openai` (any Chat Completions endpoint), `anthropic` (Messages API), `fake` (tests) | §4.1: any model by config. Only the wire format differs, and the rest of the code sees one `Completion` type. |
| **Key pool** | Rotates across comma-separated keys, benches keys that hit quota or are rejected | Free tiers have per-key quotas; one exhausted key must not fail requests. |
| **Rate limiter** | Per-model sliding 60 s window on requests AND tokens per minute | Never break a provider's configured limits, even with 25+ parallel requests. A sliding window, unlike a token bucket that starts full, can't let through 2× the limit. |
| **Cost ledger** | Reserves worst-case cost before a call, settles the actual cost after; a per-request cap and a total budget | "Never overspend" under parallelism: check-then-spend without reservation races. |
| **Eval harness** (`planner/evaluation/`) | 22 labelled scenarios; scores accuracy, hallucination rate, cost and latency | §4.6, and the optimizer's objective function. |
| **Optimizer** (`planner/optimize/`) | Searches model-per-step combinations, writes `selected.yaml` + `optimize.csv` | §4.2: cheapest combination meeting the quality bar, within a search budget. Exhaustive search would be too expensive (36+ combinations × 22 scenarios). |
| **Response cache** (SQLite) | Caches step outputs during the search | Combinations share steps; re-running identical calls would waste the search budget (109 cache hits in our run). |
| **Answer cache** (LRU, optionally Redis) | Returns a repeated scenario's answer at $0 | Repeated questions are common in production. Cache hits are marked `cached: true`, and cost 0. |
| **Observability** | JSON logs with request ID, Prometheus metrics, optional Grafana | Debugging load and fallback behaviour; it is how the load-test failure was found. |
| **Client library** (`client/`) | Typed models, sync + async, typed exceptions, retries | §4.5: another developer can use the service without reading server code. |
| **Redis (optional)** | Shared limiter, ledger, key benching, caches | Lets several processes/replicas run without multiplying rate limits or the budget. |
| **Web UI** (`planner/api/static/`) | Scenario input, live pipeline progress via SSE, citations linking to the PDF page | Lets a reviewer judge answers quickly; not required by the spec. |

### 2.3 Request flow (one `/v1/plan` call)

```mermaid
sequenceDiagram
    participant Cl as Client
    participant API
    participant P as Planner
    participant GW as Gateway
    participant R as Retriever
    participant LLM as Provider
    Cl->>API: POST /v1/plan {scenario, max_cost_usd?}
    API->>API: auth, inbound limit, in-flight cap
    API->>P: plan(scenario, cap)
    P->>P: answer cache? hit → return (cost 0)
    P->>GW: analyze (scenario)
    GW->>LLM: reserve cost → acquire rate slot → call (retry / fallback)
    LLM-->>GW: sub-questions + queries
    P->>R: retrieve(queries)  [CPU, thread pool]
    R-->>P: ~14 chunks in force + unsupported questions
    P->>GW: draft (scenario + excerpts)
    GW->>LLM: call (retry / fallback)
    LLM-->>GW: plan / not_allowed / open_questions (chunk_id + quote)
    P->>P: verify quotes against source chunks, drop superseded
    opt most claims failed
        P->>GW: re-draft once with feedback
    end
    opt verify step configured
        P->>GW: judge citations
    end
    P-->>API: PlanResponse + usage (cost, tokens, latency, models per step)
    API-->>Cl: 200 JSON (or {"error":{type,message}})
```

### 2.4 Offline flows

| Flow | Command | Output |
|---|---|---|
| Ingest | `python -m planner ingest` (runs in the Docker build) | `data/index/*.jsonl`, `data/lancedb/` |
| Evaluate | `python -m planner eval --eval eval/scenarios.jsonl` | `reports/<run>/summary.json`, `report.md`, `results.jsonl` |
| Optimize | `python -m planner optimize --eval ... --min-quality 0.8 --budget-usd 5` | `config/selected.yaml`, `reports/optimize.csv` |
| Load test | `python scripts/loadtest.py --n 25` | `reports/loadtest*.json` |
| Retrieval benchmark | `python scripts/retrieval_bench.py [--only a,b]` | `reports/retrieval_bench/results.csv`, `missed.json` |
| Multi-process limit proof | `python scripts/limiter_proof.py` (needs a Redis) | JSON summary: max admits per window, spend vs budget |

### 2.5 Deployment

```mermaid
flowchart LR
    subgraph A["docker compose up (default)"]
        A1[planner: 1 process<br/>in-process state] --- A2[(volume: ledger.json)]
    end
    subgraph B["docker compose -f docker-compose.scale.yml up --scale planner=3"]
        LB[nginx :8000] --> P1[planner 1] & P2[planner 2] & P3[planner 3]
        P1 & P2 & P3 --> RD[(Redis: limits, budget,<br/>key bench, caches)]
    end
```

The index, the embedding model and the reranker are baked into the image at build time (`ingest` downloads both models), so a container starts without network access to model hubs.

### 2.6 Key design decisions

| Decision | Alternatives considered | Why this one |
|---|---|---|
| Own gateway, not LiteLLM | LiteLLM, provider SDKs | We need a per-model RPM+TPM limiter and a reserve/settle budget that never overspends; those are the graded parts, so we own them. Two small HTTP adapters cover every target API. |
| Model cites `chunk_id` + quote; code fills document and page | Model writes the full citation | Page numbers and file names can't be invented if the model never writes them. |
| Deterministic quote check before any LLM judge | LLM judge only | Free, exact, and not fooled by fluent text. The judge is optional and the optimizer decides whether it's worth its cost (it was over-strict, so it was turned off). |
| LanceDB embedded + local embeddings | Hosted vector DB, OpenAI embeddings | One command to run, no extra service or API key, $0 per query. |
| Curated supersession/amendment registry, anchored by quotes and checked by tests | Infer conflicts with an LLM; key amendments by clause number | 16 fixed documents: curating once is exact; inference would be a new source of errors. Clause numbers are not reliably recoverable from PDFs (only 1 of 7 clause-keyed amendments ever matched), quotes are. |
| Hybrid chunking with size cap | Clause-only; plain recursive | Measured (48 key points): clause-only 47/48, recursive 1,000 chars 44/48, hybrid 48/48 with ~15% smaller context; the cap keeps unstructured documents searchable. |
| Price as the "strength" order in the search | Benchmark every model first | Works for any new models.yaml with no code change; real quality is then measured on the eval set. |
| Sliding window limiter | Token bucket | A full bucket admits 2× the limit in its first minute. |
| Redis optional | Redis always | Default stays one command with no extra service; scale-out is opt-in. |
| Contextual headers + small local reranker (jina-turbo) | Bigger local embeddings (bge-base, arctic-embed-m), a 2 GB reranker (bge-reranker-v2-m3), hosted NVIDIA/Google embeddings, sentence-transformers | Measured on the retrieval benchmark: bigger embeddings were *worse* (75–88% vs 92%); the 2 GB reranker matched quality but took 21 s on CPU; headers + jina-turbo reached 97.9% at 1.24 s. Hosted models would need a reviewer key at build time and add per-request calls, cost and a failure point; sentence-transformers runs the same Hugging Face models on PyTorch (bigger image, slower on CPU). |
| fastembed (ONNX) runtime | sentence-transformers (PyTorch) | Same models, smaller image, faster on CPU; we don't fine-tune (48 labelled key points are far too few). |

### 2.7 Measured results

**Final (judge-graded, 22 scenarios × 3 runs, 95% intervals, `reports/eval_final`):** quality **0.885 [0.830, 0.935]**, accuracy 0.865 [0.798, 0.927], key-point recall 0.807 [0.694, 0.908], citation recall 0.903, hallucination 0.035 [0.017, 0.054], context recall 0.950, $0.0038/answer, p50 27 s. Misses: 27 drafting vs 2 retrieval. A draft-prompt change aimed at those misses (12-step cap + coverage rule) measured as noise on quality and +16% cost, so it was rejected (`reports/eval_draft_coverage`). The rows below are earlier keyword-scored single runs, kept for history; they are not directly comparable.

All runs use OpenRouter free models with reference prices (see `config/models.yaml`); reports are in `reports/`.

| What | Result |
|---|---|
| Full eval, strongest model on every step | quality 0.921, $0.0155/answer, p50 72 s, p95 198 s |
| Optimizer pick (all 22 scenarios, 8 models, 3 providers) | quality 0.914, **$0.0038/answer (−72%)**; 10 of 576 combinations tried, $0.42 spent, 22 min |
| Full eval, selected models, old retrieval | quality 0.939, accuracy 0.926, key-point recall 0.896, hallucination 0.005, $0.0042, p95 74 s |
| Full eval, selected models, **new retrieval** | quality **0.967**, accuracy 0.960, key-point recall **0.977**, hallucination 0.004, $0.0040, p95 52 s |
| Retrieval benchmark (right page in context) | 91.7% → **97.9%** (47 of 48 key points), 1.56 s → 1.24 s |
| Load test, 25 parallel, 1 process | 25/25 OK, p50 83 s, p95 94 s; summed costs = ledger increase ($0.095577) |
| Load test, 25 parallel, 3 replicas + Redis | 25/25 OK, p50 90 s, p95 145 s; costs exact ($0.098547); busiest models peaked at exactly their 16 RPM limit |
| Invented quotes caught by the verifier | 31 across two eval runs |
| Robustness fixes vs unchanged code, same time window | quality **0.937 vs 0.918**, key-point recall 0.923 vs 0.871, $0.0038 vs $0.0040 per answer |
| Run-to-run variance (same code, two runs) | quality 0.967 vs 0.918: differences under ~0.03 are noise |

### 2.8 Capacity and scaling limits

- **The bottleneck is the provider's rate limit, not the server.** An answer needs one analyze call and one draft call; at 16 requests/min per model that is about **16 answers/min** sustained. More replicas don't raise it; more keys or higher provider limits do.
- **Bursts:** a call queues up to 120 s for its model before falling back, so bursts of roughly 30–40 still succeed (an estimate from the limits, not measured); beyond that, clean 429/504 errors.
- **Free-tier day:** one OpenRouter free key allows 50 requests/day ≈ 25 answers; with a one-time $10 credit, 1,000 requests/day ≈ 500 answers. Gemini and Groq keys add their own quotas.
- **Server side:** `MAX_INFLIGHT = 64` per process (503 beyond). Retrieval CPU is ~1.2 s per request in a thread pool; with paid, high-RPM models this becomes the limit, which is what Redis-backed replicas are for.

### 2.9 Known limitations

- Word documents (06, 07) have no pages: citations carry `page: null` and a `section`.
- The optimizer ran on a 10-scenario subset and 3 models because of free-tier daily limits.
- The eval set has 22 scenarios (48 key points with expected citations), labelled by one person; one run per configuration, so ±1 scenario is noise.
- Key-point scoring is keyword-based unless an eval judge model is configured.
- The optional LLM judge was over-strict (turned correct steps into open questions), so the selected setup runs without it.
- With Redis enabled, the budget ledger fails closed if Redis is down (`/healthz` returns 503).
- Tables (205 on 154 of 596 PDF pages) are parsed as flat text by default. Table-aware parsing is built (`ingest.tables: true`: PyMuPDF `find_tables()` → markdown rows, per-page fallback to flat text) but **off**: on the benchmark, page recall was unchanged (97.9%) and verifier drops halved (3.1% → 1.6%), but one eval run scored lower (quality 0.967 → 0.933, in scenarios that don't use tables, likely run-to-run variance). Turn it on after repeated runs confirm no regression. Docling stays an optional future step.

---

## 3. Low-level design (LLD)

### 3.1 Package layout

```
planner/
  registry.py          DocMeta, Registry (amendments_for), load_registry, validate_files
  config.py            ModelConfig, StepChoice, load_models / load_pipeline / load_selected
  state.py             Redis connection helpers (enabled when REDIS_URL is set)
  ingest/              pdf.py, docx_parser.py, chunker.py, build.py
  retrieval/           index.py (build LanceDB, embedder, reranker), retriever.py
  pipeline/            schemas.py, prompts/*.md, verify.py, planner.py
  llm/                 errors.py, providers.py, limiter.py, ledger.py, cache.py, gateway.py
  api/                 main.py, static/ (web UI)
  evaluation/          scorer.py, runner.py
  optimize/            search.py
  observability/       logging.py, metrics.py
  __main__.py          CLI: ingest | serve | plan | eval | optimize
client/nubra_client/   models.py, errors.py, client.py
config/                models.yaml, pipeline.yaml, documents.yaml, selected.yaml
scripts/               loadtest.py, limiter_proof.py, retrieval_bench.py
eval/                  scenarios.jsonl (22), scenarios_subset.jsonl (10)
deploy/                nginx.conf, prometheus.yml, grafana/
```

### 3.2 Ingest

| Stage | Detail |
|---|---|
| Validate | Every file in `data/raw/` must be in the registry with a matching SHA-256; unknown or changed files are rejected. |
| PDF parse (PyMuPDF) | Per page: lines repeated at the page edges across pages are treated as header/footer and removed. For docs 13 and 14, small-font text in the lower part of the page (footnotes) is removed. Doc 16 is a garbled tracked-changes export, so only pages 4–55 are used. |
| DOCX parse | python-docx; list numbering (`numPr`) is rebuilt so clause numbers like "6.2" survive. Word has no pages, so citations carry `page: null` plus a `section` ("Criterion 6", "Clause 4"). |
| Chunk | **Hybrid** (`planner/ingest/chunker.py`). Pages with clause markers ("2.4.1", "A.", "24. (1)", "3)", "Regulation 25"): split at clause starts, merge pieces under 450 characters, split at 1,600. Pages without markers, and any piece over 2,000 characters (one huge line, an unnumbered Word file): recursive split (paragraph → line → sentence → word, ~1,000 characters, 150 overlap). Amounts and times ("1.5 crore", "10.00 am", "2.5 %") and words ("Chapter on fees") are not clause labels. Never crosses a page. Result: **1,203 chunks**, the largest 1,740 characters. |
| Chunk record | `chunk_id, doc_id, document (file name), page, clause, section, text, date, issuer, status, authority_rank` |
| Safety checks | A registered document that yields no chunks stops ingest with `IngestError` ("scanned or image-only? OCR is not supported"); PDFs where most pages have under 30 characters of text log a warning; `index_info.json` counts pages per parse method and low-text pages. |
| Index | Each chunk is indexed with a contextual header (document title, issuer, date, section) + its text: `bge-small-en-v1.5` embeddings (fastembed, ONNX on CPU) and a BM25 full-text index in LanceDB. The model still sees and is checked against the plain text. `index_info.json` records the corpus hash. |

### 3.3 Retrieval algorithm (`Retriever.retrieve_sync`)

Values come from `config/pipeline.yaml`.

1. **Queries:** the scenario itself plus the analyze step's search queries, expanded with a small synonym map from scenario wording to the circulars' wording (`config/synonyms.yaml`, domain-specific; `retrieval.synonyms_file: null` turns it off; measured: off costs 2 of 48 key points) (e.g. "hidden logic" → "black box algo, logic not disclosed").
2. **Search:** for each query, take the top `per_query_k = 20` hits from the vector index and the top 20 from BM25.
3. **Fuse:** Reciprocal Rank Fusion, `score += 1 / (60 + rank + 1)` per list, summed across queries and both retrievers. Each query's own best chunk is remembered.
4. **In force:** multiply the score of chunks from superseded documents by `superseded_penalty = 0.5`, so the successor ranks first but the old text is still findable for "what changed" questions.
5. **Rerank:** the top `rerank_candidates = 16` go to a cross-encoder (`jina-reranker-v1-turbo-en`, chosen by `scripts/retrieval_bench.py`), which scores each against the scenario, reading the first `rerank_chars = 400` characters of each.
6. **Select:** `final_k = 14` chunks. Up to half the slots are reserved for each query's best chunk, so one dominant topic can't crowd out the others.
7. **Amendments:** each amendment in `documents.yaml` is anchored by quotes: the amended text (page + quote) and the amending text (document + page + quote). At startup the retriever links every chunk containing an active amendment's target quote to the chunk containing the amending quote. When a linked chunk is selected, its amending chunk is added, and the context header shows the amending **quote** (`AMENDED: 2.4.1 by doc 08 p1: "2.4.1.1 Client Direct API … Member Frontend for Retail Algo (IBT and STWT)"`). Only `basis: explicit` amendments are active; `derived` (04 ← 02) and `inferred` (05 ¶2.4 ← 08) are kept on record for human review and never reach the model. All 5 explicit amendments fire (before this fix, matching by clause-number string meant only 1 of 7 ever fired).
8. **Evidence check:** a sub-question whose best cosine similarity to all selected chunks is below `min_evidence_cosine = 0.55` is marked *unsupported*. It is passed to the draft step as "likely open", and added to open questions if the draft didn't cover it.
9. **Pack:** format chunks as `[chunk_id | doc | date | status | page | section]` + text, within `context_token_budget = 7000` tokens.

CPU work runs in `asyncio.to_thread`, so it never blocks the event loop. Models are warmed up at startup.

### 3.4 Pipeline steps and schemas

| Step | Input | Output schema (pydantic) | `max_tokens` |
|---|---|---|---|
| analyze | scenario | `AnalyzeOut{actors, activities, sub_questions[], search_queries[]}` | 700 |
| draft | scenario, sub-questions, unsupported list, excerpts | `DraftOut{plan[DraftStep], not_allowed[DraftNotAllowed], open_questions[], relied_on[]}`; each citation is `{chunk_id, quote}` | 4000 |
| verify (optional) | claim + quote pairs | `JudgeOut{results[{id, supported}]}`, exactly one result per id | 900 |

Every LLM output is validated against its schema. On invalid or cut-off JSON, the gateway asks once for a repair ("your answer was cut off, answer shorter").

### 3.5 Verification (`pipeline/verify.py`)

For each citation in the draft:

1. Normalise text (whitespace, quotes, dashes, case) and compute `rapidfuzz.partial_ratio(quote, chunk_text)` for the cited `chunk_id`; it must be ≥ **88**.
2. If it isn't (the model may have mislabelled the chunk), search every excerpt the model was shown and take the best match ≥ 88.
3. No match: drop with reason `quote_not_found` (or `unknown_chunk` if the ID doesn't exist).
4. The matched chunk's document must not be superseded, else drop with reason `superseded_document`.
5. Fill in `document`, `page` and `section` from the matched chunk record; the model's own values are never used.

A plan step or not-allowed item left with no citations becomes an **open question** ("the documents provided don't clearly support this"). `Verification{citations_checked, citations_dropped, drop_reasons}` is returned in the response.

### 3.6 Gateway: one model call (`Gateway.run`)

```
for model in chain (primary, fallback1, fallback2):
    for attempt in 0..max_retries:
        reservations = usage.reserve(worst_case_cost)        # 402 if a cap would be crossed
        slot = limiter[model].acquire(est_tokens, max_wait=120s)  # LimiterTimeout → next model
        key = key_pool.next()
        try:   completion = adapter(model, key, timeout_s)
        except ProviderError e:
            release(reservations); reconcile(slot, 0 or est)
            key_pool.report(key, e)            # bench key; rotate if another key is healthy
            if retryable and attempt < max: sleep(jittered backoff, ≥ Retry-After); continue
            else: break → next model
        settle(reservations, actual_cost); reconcile(slot, actual_tokens)
        parse + validate JSON; if invalid → one repair call; if still invalid → next model
        return StepResult(value, model)
raise the most informative error (429 / 502 / 503 / 504)
```

- `worst_case_cost = est_input_tokens × input_price + max_tokens × output_price`. `max_tokens` is always sent, so actual output can't exceed it.
- `estimate_tokens(text) = len(text) // 3 + 16`, a deliberate overestimate.
- Backoff: `min(8, 0.5 × 2^attempt) × U(0.5, 1.5)`, and at least the provider's Retry-After.

### 3.7 Rate limiter

| | In-process (`RateLimiter`) | Shared (`RedisRateLimiter`) |
|---|---|---|
| Data | `deque[Slot(at, tokens)]` | Sorted set `rl:<model>:slots` (id → time) + hash `rl:<model>:tokens` |
| Admit | Under an `asyncio.Lock`: prune entries older than 60 s; admit if `count < rpm` and `tokens_used + tokens ≤ tpm`, else compute the exact wait until enough entries expire | The same logic in one Lua script (atomic), using Redis `TIME` so all replicas share one clock; keys expire after 2 windows |
| Waiting | Sleep for the computed wait; raise `LimiterTimeout` if past the deadline (120 s) | Same, sleeping locally |
| Reconcile | Replace the token estimate with actual usage after the call | Same, only if the slot is still in the window |

A single call larger than TPM may run alone, so a huge prompt doesn't deadlock.

### 3.8 Cost ledger

Each request gets a `RequestUsage` holding several ledgers: **[per-request cap, total budget, (optimizer budget)]**.

- **reserve(amount):** atomically check `spent + reserved + amount ≤ budget` on every ledger; if any fails, roll back the ones already reserved and raise `BudgetExceeded` (HTTP 402).
- **settle(reservation, actual):** `reserved -= amount; spent += actual`; tokens and calls are counted.
- **release(reservation):** the call failed before anything billable, so `reserved -= amount`.
- **Invariant:** `spent + reserved ≤ budget` at all times, and the sum of per-request costs equals the total ledger's increase. The load test checks this: $0.095577 single process, $0.098547 on 3 replicas.
- **Persistence:** a JSON state file (single process) or a Redis hash (shared). Redis reservations expire after 600 s, so a crashed replica can't hold budget forever.

### 3.9 Key pool

`OPENROUTER_API_KEY=k1,k2,...` → round-robin across healthy keys.
- **429 with quota headers:** benched until `X-RateLimit-Reset`.
- **Other 429s:** benched for Retry-After (default 30 s).
- **401/402/403:** benched for 1 h.
- If another key is healthy, the error becomes retryable with zero delay (rotate keys before falling back to another model).
- With Redis, benches are shared via `keybench:<sha256(key)[:16]>` with a TTL; raw keys never appear in Redis.

### 3.10 Optimizer (`optimize/search.py`)

Search space: `models^steps` (for example 3 models × 3 steps with verify optional = 36 combinations).

1. **Baseline:** the strongest (most expensive) model on every step, on a small subset. It sets the reference quality.
2. **Coordinate descent, cheapest first:** for each step, try cheaper models while the others stay fixed; keep the cheapest that still meets `min_quality`. Models are ranked by price, so any new `models.yaml` works without code changes.
3. **Successive halving:** candidates are scored on 6 scenarios → survivors on 12 → finalists on all. Most losers are discarded cheaply.
4. **Cost pruning:** skip a combination whose estimated cost per answer can't beat the current best.
5. **Budget:** every call (including the eval judge) reserves from an optimizer ledger of `--budget-usd`. On `BudgetExceeded`, the search stops cleanly and writes the best result so far.
6. **Cache:** a SQLite response cache keyed by (step, model, prompt hash) lets combinations share identical calls.
7. **Output:** `optimize.csv` (every combination: quality, accuracy, recall, hallucination rate, cost per answer, p50/p95, errors, meets bar, spend) and `selected.yaml` (model + 2 fallbacks per step: the next stronger models first, to keep quality, then cheaper ones).

Our run (22 scenarios, 8 models from OpenRouter, Google AI Studio and Groq): 10 of 576 combinations tried, $0.42 spent, quality 0.914, **$0.0038 per answer, −72%** vs the strongest model on every step. Provider failures are not scored as quality: a trial losing >20% of its answers to 503s, timeouts or rate limits is *incomplete* (Gemma, Groq in this run). The first fallback of each step comes from another provider.

### 3.11 Scoring (`evaluation/scorer.py`)

Uncertainty and diagnostics (`evaluation/stats.py`, `evaluation/runner.py`): `--repeats N`; means with 95% bootstrap intervals over scenarios; paired per-scenario comparison (`scripts/compare_evals.py`); context recall and retrieval/drafting miss classes; judge (`[gemini-flash-lite, groq-gpt-oss-20b]`, a different model family from the drafter) with keyword scoring kept alongside and calibrated against human labels (`scripts/judge_calibration.py`); `ragas.jsonl` export; `scripts/merge_eval_runs.py` excludes only answers lost to the evaluating machine's network.

Each scenario has `category` (allowed / not_allowed / unsettled / amended), `key_points` (with keyword alternatives) and `expected_citations` (document + page).

- **key_point_recall:** share of key points covered. A key point is covered when each of its keyword groups has at least one alternative in the answer (or, with an eval judge configured, the judge decides).
- **citation_recall:** share of key points with expected sources where the answer cites an expected document within ±1 page.
- **category_ok:** the scenario-type check: forbidden things appear under not_allowed, unsettled points under open_questions, superseded documents are not cited.
- **accuracy** = 0.6 × key_point_recall + 0.2 × citation_recall + 0.2 × category_ok
- **hallucination rate** = unsupported claims ÷ all claims (a claim is a plan step or not-allowed item). Unsupported means: no citation, no quote found on the cited page (re-checked by the scorer, independently of the pipeline's verifier), or the eval judge says the quote doesn't support it.
- **citation precision** = valid citations ÷ all citations
- **quality** (optimizer objective) = 0.8 × accuracy + 0.2 × (1 − hallucination rate)
- **Cost** per answer from the ledger; **latency** p50/p95 from the response's `latency_ms`.

### 3.12 API contract

| Endpoint | Purpose |
|---|---|
| `POST /v1/plan` | `{"scenario": str, "max_cost_usd"?: float}` → `PlanResponse` |
| `POST /v1/plan/stream` | Same, as SSE events: `analyze`, `retrieve`, `draft`, `verify`, `result` or `error` |
| `GET /v1/documents/{file}` | Serves a registered source document (UI citation links, `#page=N`) |
| `GET /healthz` | Liveness, plus a Redis ping when enabled (503 if Redis is down) |
| `GET /v1/usage` | Total-budget ledger snapshot |
| `GET /metrics` | Prometheus |
| `GET /` | Web UI |

Errors are always `{"error": {"type", "message"}}`:

| Status | Type | Cause |
|---|---|---|
| 401 | `unauthorized` | Missing or wrong `X-API-Key` |
| 402 | `budget_exceeded` | Per-request cap or total budget would be crossed |
| 422 | `invalid_request` | Bad body |
| 429 | `rate_limited` | Inbound limit, or every model rate-limited (`Retry-After` set) |
| 502 | `upstream_error` | All models in the chain errored |
| 503 | `overloaded` | More than `MAX_INFLIGHT` requests in flight |
| 504 | `timeout` | All models timed out |

### 3.13 Client library

`PlannerClient` / `AsyncPlannerClient(base_url, api_key=None, timeout=..., max_retries=...)`, with `.plan(scenario, max_cost_usd=None) → PlanResponse` (pydantic). Retries on 429/502/503/504 with backoff that honours Retry-After; never retries 402 or 422. Exceptions: `InvalidRequestError`, `AuthenticationError`, `BudgetExceededError`, `RateLimitedError`, `TimeoutError`, `ServerError`, `ConnectionError`, all subclasses of `PlannerError(type, message, status)`.

### 3.14 Configuration

| File | Contents |
|---|---|
| `config/models.yaml` | `id, api (openai/anthropic), base_url, api_key_env, model, price_per_million_tokens{input,output}, limits{requests_per_minute,tokens_per_minute}`; optional `timeout_s, json_mode, max_output_tokens, extra_body, send_temperature` |
| `config/selected.yaml` | Per step: `model` + `fallbacks`, written by the optimizer. Unknown model IDs are ignored, falling back to the cheapest configured chain. |
| `config/pipeline.yaml` | Retrieval (`embedding_model`, `reranker_model`, `contextual_headers`, `per_query_k`, `rerank_candidates`, `rerank_chars`, `final_k`, `context_token_budget`, `superseded_penalty`, `min_evidence_cosine`), step token limits, verification threshold, eval judge, gateway retry and wait settings. Changing the embedding model or headers needs `python -m planner ingest`. |
| `config/documents.yaml` | Document registry |
| `.env` | Keys, `PER_REQUEST_CAP_USD`, `TOTAL_BUDGET_USD`, `SERVICE_API_KEYS`, `MAX_INFLIGHT`, `INBOUND_RPM_PER_KEY`, `REDIS_URL`, `REDIS_PREFIX`, `WORKERS`, `ANSWER_CACHE_SIZE`, `ANSWER_CACHE_TTL_S`; overrides `MODELS_CONFIG`, `SELECTED_CONFIG`, `PIPELINE_CONFIG`, `LANCEDB_DIR`, `EVAL_JUDGE_MODEL` |

### 3.15 Redis key layout (when `REDIS_URL` is set; prefix `planner:`)

| Key | Type | Purpose |
|---|---|---|
| `rl:<model>:slots`, `rl:<model>:tokens` | sorted set, hash | Rate-limit window |
| `budget:total:reservations`, `:amounts`, `:stats` | sorted set, hash, hash | Reservations with expiry; spent, tokens, calls |
| `keybench:<sha>` | string with TTL | Benched API key |
| `answer:<sha>` | string with TTL | Cached answer (scenario + selected models) |
| `inbound:<sha>:<window>` | counter | Per-caller inbound limit |

### 3.16 Observability

- **Logs:** one JSON line per event with `request_id`, step, model, tokens, cost, latency, retries and fallbacks.
- **Metrics:** request counts and latency, LLM calls by outcome (ok, rate_limit, timeout, limiter_timeout…), cost and tokens per model, citations dropped by reason.

### 3.17 Testing

| Suite | What it proves |
|---|---|
| `tests/test_ingest.py` | Registry, checksums, amendment lookup by quote, chunking |
| `tests/test_registry.py` | Every amendment quote is on its stated page; every explicit amendment fires; derived/inferred ones never reach the model; the amending quote appears in the context |
| `tests/test_chunking.py` | Clause-label false positives, recursive fallback with overlap, size caps (huge line, unnumbered Word file), scanned PDF stops ingest |
| `tests/test_tables.py` | Table-aware parsing (off by default) and its fallbacks |
| `tests/test_gateway.py` | Retries, fallback, key rotation, limiter never exceeds RPM/TPM, ledger never overspends under 50 parallel requests, JSON repair |
| `tests/test_api.py` | Response shape, error envelope, SSE, auth, caps |
| `tests/test_optimize.py` | Search picks the cheapest passing combination, budget stop, CSV/YAML output, unknown models in `selected.yaml` |
| `tests/test_scale_llm.py`, `test_scale_api.py` | Redis limiter, ledger, key bench and caches shared across "replicas" (fakeredis) |
| `client/tests/` | Client typing, retries, exceptions |
| `scripts/loadtest.py`, `scripts/limiter_proof.py` | Real parallel load; multi-process limits against real Redis |
| `scripts/retrieval_bench.py` | Retrieval quality and latency per setup, no draft LLM calls |

102 server tests + 8 client tests. All run offline with the `fake` adapter (and fakeredis); CI runs them on every push.
