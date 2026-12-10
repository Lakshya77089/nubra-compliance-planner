# Compliance Planner

Given a business scenario about algorithmic trading in India, the service proposes a **compliant way to do it** using only the 16 SEBI/NSE documents in `data/raw/`:

- **plan**: steps with the rule behind each one, cited as document, page and verbatim quote.
- **not_allowed**: what the rules forbid, with the nearest allowed alternative.
- **open_questions**: what the documents don't settle. The service never guesses.

*Engineering exercise, not legal advice.*

## Quick start

**1. Get one API key.** One key is enough; every model whose key is missing is skipped automatically.

| Key in `.env` | Get it at | Free limits | What it runs |
|---|---|---|---|
| `OPENROUTER_API_KEY` (**recommended**) | [openrouter.ai/keys](https://openrouter.ai/keys) | free models: 20 requests/min, 50/day (1,000/day after a one-time $10 credit purchase) | the selected setup: Nemotron Lightning (analyze) + Super (draft) |
| `GEMINI_API_KEY` (backup) | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | free tier, no card; Google sets the limits per project | Gemma 4 + Gemini Flash-Lite. Works alone, but slower (~90 s), and Google sometimes returns 503 "high demand" |
| `GROQ_API_KEY` (optional extra) | [console.groq.com/keys](https://console.groq.com/keys) | free plan: 8K tokens/min | the analyze step only; 8K tokens/min is less than one draft prompt, so Groq alone can't answer |

An answer makes 2 model calls, so one free OpenRouter key gives about **25 answers a day**. `eval` (22 scenarios, plus a judge call each) and `optimize` need more than one day's free quota: add the $10 credit, or a Gemini key as well. To use your own models instead (OpenAI, Anthropic, Ollama...), see [Models](#models).

**2. Run it.**

```bash
cp .env.example .env          # paste your key(s) into .env
docker compose up --build     # first build takes a few minutes: it downloads the embedding and
                              # reranker models and builds the index; then serves on :8000
curl -s localhost:8000/v1/plan -H 'content-type: application/json' \
  -d '{"scenario":"A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?"}'
```

An answer takes about 30&ndash;45 s on the free models.

**If something fails:**

| You see | Meaning | Do this |
|---|---|---|
| `502 upstream_error ... OPENROUTER_API_KEY is not set` | no key for any model of a step | put a key in `.env`, then `docker compose up` again |
| `429 rate_limited` | the provider's free quota or per-minute limit is used up | wait (OpenRouter's daily quota resets at 00:00 UTC), or add a key or credit |
| `503 ... high demand` from Google | Gemini is overloaded for a moment | retry; with an OpenRouter key as well, the service falls back automatically |
| `402 budget_exceeded` | `PER_REQUEST_CAP_USD` or `TOTAL_BUDGET_USD` would be crossed | raise them in `.env` (prices are reference prices; the free models actually bill $0) |

Open **http://localhost:8000** for the web app: live progress per pipeline step, the cited plan, and links that open each source document at the cited page.

Other endpoints:
- Swagger UI at `http://localhost:8000/docs`
- `POST /v1/plan/stream`: server-sent events per pipeline step
- `GET /metrics`: Prometheus metrics
- `GET /v1/usage`: total spend
- `GET /healthz`: health check

Optional dashboards: `docker compose --profile observability up` starts Grafana on :3000 and Prometheus on :9090.

## Architecture

```
            ┌──────────── API (FastAPI): auth · per-key rate limit · overload 503 · request ids · JSON errors ────────────┐
scenario ──►│ analyze (LLM) ─► retrieve (no LLM) ─► draft (LLM) ─► verify (quote check + optional LLM judge) ─► repair │──► JSON
            └─────────────────────────────▲──────────────────────────────────────▲───────────────────────────────────────┘
                                          │                                      │
     indexing (build time):               │                  Model Gateway: provider adapters · RPM+TPM limiter per model ·
     checksum validation ─► PDF/DOCX parse│                  retries + backoff · timeouts · fallback chain · cost ledger
     ─► header/footnote strip ─► clause   │                  (reserve worst case → settle actual; per-request cap + total budget)
     chunks (+ title/date/section header) ─► bge-small embeddings ─► LanceDB (vector + BM25 full-text + metadata)
```

| Component | What it does | Why |
|---|---|---|
| `config/documents.yaml` | Records each document's checksum, date, issuer, authority rank, in-force status, superseded-by, and clause-level amendments. | It encodes "the rule currently in force wins". There are only 16 documents, and supersession is a legal judgement, so it is hand-curated. |
| Ingestion (`planner/ingest`) | Extracts page-exact text, strips repeated headers and footers, and drops footnotes holding repealed text (docs 13/14). Hybrid chunking: clause boundaries where the text has clause numbers, a recursive splitter (with overlap) where it doesn't, and a 2,000-character cap everywhere; chunks never cross a page. DOCX list numbering is rebuilt so citations read "Criterion 6". A document that yields no text (e.g. a scanned PDF) stops ingest with a clear error. | Citations need a real page and a real quote; the fallback and cap keep unstructured documents searchable. |
| Retrieval (`planner/retrieval`) | Runs LanceDB vector search and BM25 per query, then: RRF fusion → penalty for superseded documents → cross-encoder rerank (jina-reranker-v1-turbo) → amendment linking (an amended clause pulls in its amending document) → token-budget packing → evidence check. | BM25 catches exact regulatory terms; embeddings catch paraphrases. Reranking keeps the expensive LLM context small. |
| `analyze` step | Turns the scenario into actors, sub-questions and search queries in the regulators' wording. | Better recall. |
| `draft` step | Returns plan JSON that cites a `chunk_id` plus a verbatim quote. The code fills in document, page and section. | The model can't invent page numbers. |
| `verify` + repair | A deterministic fuzzy check confirms each quote appears in the cited chunk; citations to superseded documents are dropped. An optional LLM judge checks that each quote supports its claim. If most claims fail, the answer is re-drafted once. Claims left without a citation become open questions. | Hallucination control. |
| Gateway (`planner/llm`) | Handles retries, fallback, rate limits and budgets. See "Concurrency, failure and cost". | Assignment §4.3. |
| Optimizer (`planner/optimize`) | Searches for the cheapest model per step that meets the quality bar. See "Choosing models automatically". | Assignment §4.2. |

**Conflict handling.** Superseded documents (10 → 11, 13 → 14) are penalised in retrieval and their citations are dropped in verification. Amended clauses (05/06 amended by 08; 01's dates extended by 02) are anchored in `documents.yaml` by quotes on both sides; when one is retrieved, the amending passage is retrieved alongside and the model sees the amending quote in an `AMENDED` tag. Only amendments the documents state explicitly are active; derived or inferred ones (04 ← 02, 05 ¶2.4 ← 08) wait for human review and never reach the model. `tests/test_registry.py` checks every quote against the documents. The prompt states the precedence rules:
- newer beats older;
- a regulation beats a circular, which beats an FAQ.

The answer lists the conflicts it resolved in `relied_on`.

**Word documents** (06, 07) have no pages. Their citations carry `"page": null` plus `"section": "Criterion 6"`.

## Models

Models are configured in `config/models.yaml`. Adding or swapping one is a config change only:

```yaml
models:
  - id: small-fast                 # your name for it
    api: openai                    # openai (any Chat Completions endpoint) | anthropic (Messages API)
    base_url: https://.../v1
    api_key_env: SMALL_FAST_KEY    # key is read from this environment variable
    model: provider-model-name
    price_per_million_tokens: {input: 0.15, output: 0.60}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
    # optional:
    timeout_s: 60
    json_mode: false               # send response_format=json_object (OpenAI-compatible only)
    max_output_tokens: null        # provider ceiling
    send_temperature: true         # set false for models that reject sampling params
    reasoning_tokens: 0            # extra output tokens for models that think before answering
    extra_body: {}                 # merged into the request body, e.g. {output_config: {effort: low}}
```

Configurations provided:
- **`config/models.yaml`:** the development set: OpenRouter free models (`OPENROUTER_API_KEY`), Google AI Studio's Gemini Flash-Lite and Gemma 4 (`GEMINI_API_KEY`) and Groq's gpt-oss-20b (`GROQ_API_KEY`). A model whose key variable is unset is skipped by `optimize` and by fallback chains, so any subset of keys works. Free models bill $0, so the file uses *reference* prices to keep the cost search meaningful. Replace them with real prices.
- **`config/models.example.yaml`:** OpenAI, Anthropic and local Ollama entries. Select it with `MODELS_CONFIG=config/models.example.yaml`.

`config/selected.yaml`, written by `optimize`, holds the model chain for each step: a primary model plus fallbacks. Until you run `optimize`, every step uses the cheapest configured model, so the service always starts. Model ids in `selected.yaml` that are no longer configured are ignored.

## Running locally (without Docker)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install ./client
python -m planner ingest                            # validate, parse, chunk, embed, index (~2 min on CPU)
python -m planner serve                             # http://localhost:8000
python -m planner plan "A research analyst wants to sell a black-box strategy ..."
```

## Choosing models automatically (`optimize`)

```bash
python -m planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
# with Docker:
docker compose run --rm planner python -m planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
```

This writes `config/selected.yaml`, `reports/optimize.csv` (every combination tried: quality, hallucination rate, cost per answer, p50/p95 latency) and `reports/optimize_log.txt`.

**How the search works.** The LLM steps are `analyze`, `draft` and `verify`, and `verify` can also be switched off. Price is the only strength signal that works for any model list, so models are ranked per step by estimated step cost.
1. **Baseline:** the most expensive model on every step, scored on a 6-scenario screening subset that covers every category.
2. **Coordinate descent:** steps are taken in order of cost share. For each one, models are tried from cheapest upwards and the first that keeps screening quality at or above the bar + 0.03 is kept. This costs at most |models| evaluations per step, instead of |models|^3 for an exhaustive search.
3. **Successive halving:** the 3 cheapest passing combinations are scored on 12 scenarios, and the best 2 on all scenarios. The winner is the cheapest combination whose **full-set** quality meets the bar.
4. **Money cap:** every pipeline call and judge call is charged to an optimizer ledger that never exceeds `--budget-usd`. Before each evaluation, its estimated cost is checked against what is left. If the budget runs out, the best result so far is written.
5. **Cache:** step outputs (temperature 0) are cached in SQLite, so combinations that share an upstream model don't pay twice. Cached calls still *report* their cost, so cost per answer stays honest.

The chosen step's fallback chain is the next stronger models, then cheaper ones. Give `optimize` a different `models.yaml` and it adapts with no code change.

## Evaluation

```bash
python -m planner eval --eval eval/scenarios.jsonl --repeats 3   # -> reports/eval/{report.md,summary.json,results.jsonl,ragas.jsonl}
python scripts/compare_evals.py reports/eval_before reports/eval_after   # paired comparison, says "noise" or "better/worse"
python scripts/judge_calibration.py sample reports/eval --n 30          # blind labelling sheet; then: ... score
```

`eval/scenarios.jsonl` has 22 scenarios: 6 allowed, 7 not allowed, 4 unsettled by the documents, and 5 where an older document was amended or replaced. Each scenario lists the key points a correct answer must contain, keyword groups for checking them, and the expected source documents and pages. Every expected page was checked to contain its key point's wording. Two unsettled scenarios (s14: crypto on an overseas exchange; s16: a per-algo registration fee) have no expected citation on purpose: the documents are silent, so a correct answer puts the point under open questions instead of citing anything.

| Metric | How it is measured |
|---|---|
| key-point recall | A key point counts as covered if every keyword group matches the answer. If an eval judge is configured (`evaluation.judge_model` in `pipeline.yaml`, or `EVAL_JUDGE_MODEL`), the judge decides instead. The judge is fixed across all combinations so scores stay comparable. |
| citation recall | Share of key points where the answer cites an expected document within ±1 page. |
| category check | Forbidden items appear under `not_allowed`; unsettled points under `open_questions`; superseded documents are not cited. |
| **accuracy** | `0.6·key-point recall + 0.2·citation recall + 0.2·category` |
| **hallucination rate** | Unsupported claims ÷ all claims. A claim is a plan step or a not-allowed item. It is unsupported if it has no citation, if no quote is found on the cited page (re-checked against the full page text, independently of the pipeline's own verifier), or if the judge says the quote doesn't support the claim. |
| citation precision | Valid citations ÷ all citations. |
| cost per answer | The sum of the real token usage of every call in the request, priced from `models.yaml`. |
| latency | p50 and p95 of end-to-end request time. |
| quality (optimizer objective) | `0.8·accuracy + 0.2·(1 − hallucination rate)` |
| context recall | Share of key points whose expected page (±1) was among the chunks the drafting model saw. Computed exactly from the labels, no LLM. |
| miss type | Every missed key point is classified: **retrieval** (its page never reached the model) or **drafting** (the page was in the context; the answer missed it). This says which half of the pipeline to fix. |
| citation support | Share of quote-valid citations that the judge says actually support their claim. |

**Uncertainty.** The free models vary between runs even at temperature 0 (a control re-run of unchanged code moved quality by 0.05). So `--repeats N` runs each scenario N times, and every headline number is a mean with a **95% bootstrap interval over scenarios** (`planner/evaluation/stats.py`), plus the spread of the per-run means. `scripts/compare_evals.py` compares two setups **scenario by scenario** (paired bootstrap of the differences) and calls a change real only if its interval excludes zero.

**Judge.** `evaluation.judge_model` is a fixed chain, `[gemini-flash-lite, groq-gpt-oss-20b]`: a different provider and model family from the drafting models, so the system isn't graded by its own model. Keyword scoring is still computed for every key point, and the report shows judge-vs-keyword agreement. `scripts/judge_calibration.py` produces a blind sheet of about 30 key-point decisions (disagreements first) for a person to label, then reports judge and keyword agreement with the human, and Cohen's kappa. Without a configured key, the judge is skipped and keyword scoring is used.

**Why not RAGAS as the main metric.** The brief defines hallucination per citation ("a citation that does not say what is claimed"); RAGAS faithfulness checks statements against the whole retrieved context, a weaker test. It also needs several judge calls per answer per metric. RAGAS's context recall is computed here exactly from the labels. Every run also writes `ragas.jsonl` (`user_input`, `response`, `retrieved_contexts`, `reference`), so the same answers can be re-scored with RAGAS without re-running the pipeline. The response holds the answer's claims only: no quotes, which are copied from the contexts and would inflate faithfulness, and no open questions.

**RAGAS as a second opinion** (`scripts/ragas_score.py`, RAGAS 0.4.4, optional and kept out of the service image):

```bash
pip install -r requirements-ragas.txt            # separate venv recommended (~580 MB)
python scripts/ragas_score.py reports/eval_final --run 0   # -> reports/ragas_eval_final/report.md
```

Re-scoring the final eval (22 answers; judge `gemini-flash-lite`; 66 free judge calls; about 15 minutes):

| RAGAS metric | Result | What it adds |
|---|---|---|
| Faithfulness | 0.88 (lowest 0.67) | Checks the *wording* of each step against the retrieved text. Our hallucination rate checks each *quote*. The lowest answers (s11, s12) apply rules to the scenario's own facts, such as a fee amount, which no document states. Rank correlation with our quality is about 0.2, so it measures something different. |
| Context recall (answerable scenarios) | 0.88 | LLM-judged, and independent of our page labels. It flags the same failures: our three lowest-quality answers (s13, s18, s04) get 0.00, 0.00 and 0.50. Rank correlation with our quality is about 0.6. |

One judge and one run, so treat differences of about ±0.05 as noise.

## Concurrency, failure and cost

- **Rate limits:** each model has a sliding 60-second window covering both requests and tokens. A token bucket that starts full would let through twice the limit in one minute, so a window is used instead. Calls wait for capacity, up to 20 s, then fall back to the next model.
- **Retries:** 429, 5xx and timeouts are retried twice with exponential backoff and jitter, honouring `Retry-After`. After that, the next model in the step's chain is tried. Invalid JSON gets one repair retry, with the validation error shown to the model, then falls back.
- **Cost caps:**
  - Before each call, the worst-case cost (prompt estimate + `max_tokens`) is reserved under one lock, against both the per-request cap (`max_cost_usd`, or `PER_REQUEST_CAP_USD`) and `TOTAL_BUDGET_USD`.
  - After the call, the reservation is replaced by the real cost.
  - If a cap would be crossed, the request fails with **402 `budget_exceeded`** before any money is spent.
  - Spend is persisted in `LEDGER_FILE`.
  - By default the service runs as a single process, so the in-process lock is authoritative. With `REDIS_URL` set, the ledger lives in Redis instead (see "Scaling out").
- **Errors:** every error body is `{"error": {"type", "message"}}`, with these statuses:

  | Status | Type |
  |---|---|
  | 422 | `invalid_request` |
  | 401 | `unauthorized` |
  | 402 | `budget_exceeded` |
  | 429 | `rate_limited` (with `Retry-After`) |
  | 502 | `upstream_error` |
  | 503 | `overloaded` |
  | 504 | `timeout` |
  | 500 | `internal_error` |

| Variable | Default | Meaning |
|---|---|---|
| `PER_REQUEST_CAP_USD` | 0.05 | Maximum spend per request; `max_cost_usd` can only lower it. |
| `TOTAL_BUDGET_USD` | 5.00 | Total spend across all requests. |
| `SERVICE_API_KEYS` | (empty) | Comma-separated keys required in `X-API-Key`. Empty disables auth. |
| `INBOUND_RPM_PER_KEY` | 600 | Rate limit per caller. |
| `MAX_INFLIGHT` | 64 | Requests beyond this get 503. |
| `MODELS_CONFIG`, `SELECTED_CONFIG`, `PIPELINE_CONFIG` | `config/*.yaml` | Config file paths. |
| `EVAL_JUDGE_MODEL` | (none) | Model id used as the eval judge. |
| `REDIS_URL` | (empty) | Shared state for several workers/replicas (see below). Empty = in-process. |
| `REDIS_PREFIX` | `planner:` | Prefix of every Redis key. |
| `WORKERS` | 1 | Worker processes for `serve` (`--workers`). More than 1 requires `REDIS_URL`. |
| `ANSWER_CACHE_TTL_S` | 86400 | Lifetime of an answer in the shared (Redis) answer cache. |

### Scaling out

```bash
docker compose -f docker-compose.scale.yml up --build --scale planner=3   # WORKERS=2 for 2 processes per replica
```

This starts Redis, N planner replicas (no host port) and nginx on :8000. nginx re-resolves the replicas through Docker's DNS every 5 s and spreads requests across them, with buffering off so `/v1/plan/stream` still streams. The plain `docker compose up` is unchanged: one process, no Redis.

With `REDIS_URL` set, this state is shared by every worker and replica:
- **Per-model rate limits:** the 60-second request/token windows, so N replicas together stay under each provider's limit.
- **Total budget:** spend plus in-flight reservations, checked and reserved atomically. Reservations expire, so a crashed worker cannot hold budget forever. `/v1/usage` reports the shared total.
- **Benched API keys:** a key that got a 429 or 401 is benched for every replica.
- **Answer cache:** keyed by a hash of the normalised scenario and the selected models, so a new `selected.yaml` never serves old answers. It expires after `ANSWER_CACHE_TTL_S`. Each process also keeps its in-process LRU as a front cache.
- **Inbound limit:** `INBOUND_RPM_PER_KEY` is a sliding-window counter in Redis. API keys are hashed before they become Redis keys.

Redis failures in the answer cache or the inbound limiter are logged and the request continues. `/healthz` pings Redis and returns 503 when Redis is unreachable.

These stay per process:
- **`MAX_INFLIGHT`:** counted per worker, so the cluster-wide limit is `MAX_INFLIGHT × workers × replicas`.
- **Prometheus metrics:** each replica exposes its own. Scrape them per replica.
- **Models:** each worker loads its own embedding and reranker models, which costs a few hundred MB of RAM per worker.

`python -m planner serve --workers N` (or `WORKERS=N`) refuses N > 1 without `REDIS_URL`. Without it, every worker would apply the model rate limits and `TOTAL_BUDGET_USD` on its own, which multiplies both.

**The bottleneck is the model providers, not the server.** A request spends almost all of its time waiting on LLM calls, and the shared limiters cap the whole cluster at each provider's RPM/TPM. More replicas add headroom for retrieval and reranking CPU, for streaming connections and for cache hits. They do not raise model throughput: for that you need more provider keys or higher provider limits.

**Measured** (3 replicas, 25 parallel requests through nginx, real OpenRouter models; `reports/loadtest_scaled.json`):
- 25 of 25 returned 200, p50 90 s, p95 145 s.
- The sum of the response costs equals the shared ledger's increase ($0.098547).
- Sampling Redis every 2 s, the busiest models peaked at exactly **16 requests in the 60 s window**, their configured limit, with all three replicas sending. Latency is about the same as one process (p50 83 s), which shows the provider limit is the bottleneck.
- `python scripts/limiter_proof.py` proves the same with 3 OS processes against a real Redis: no window exceeded the RPM limit, and spend never passed the budget.

## Results (OpenRouter free models, reference prices)

**Final measurement** (`reports/eval_final`: 22 scenarios × 3 runs, judge-graded, 95% intervals; 24 answers lost to a network outage on the evaluating machine were re-run and are excluded, as the report states):

| Quality | Accuracy | Key-point recall | Citation recall | Hallucination | Context recall | $/answer | p50 / p95 |
|---|---|---|---|---|---|---|---|
| **0.885** [0.830, 0.935] | 0.865 [0.798, 0.927] | 0.807 [0.694, 0.908] | 0.903 [0.828, 0.972] | 0.035 [0.017, 0.054] | 0.950 | 0.0038 | 27 s / 46 s |

- Per-run quality 0.878 / 0.896 / 0.882: stable once graded by the judge.
- **27 drafting misses vs 2 retrieval misses:** the right page reaches the model 95% of the time; remaining errors are in the draft step.
- **Tried and rejected:** raising the draft's plan cap from 8 to 12 steps plus a "cover every question" rule (`reports/eval_draft_coverage`, paired vs `reports/eval_final` with `scripts/compare_evals.py`): quality −0.007 [−0.054, +0.031] = noise, cost +16% = worse. Half the plans hit the 8-step cap, but the extra room produced longer answers, not better coverage.
- The judge is stricter than keyword scoring (key-point recall 0.81 vs 0.90; they agree on 87% of key points), and it catches quotes that exist but don't support their claim (hallucination 3.5% vs ~0% before). **Numbers below were keyword-scored single runs and are not directly comparable.**

| | Quality | Hallucination | $/answer | p50 / p95 |
|---|---|---|---|---|
| Full eval, `ultra` on every step (`reports/eval_baseline_ultra`) | 0.921 | 0.00 | 0.0155 | 72 s / 198 s |
| Full eval, `lightning / super / super` (`reports/eval_fast`) | 0.942 | 0.00 | 0.0046 | 33 s / 61 s |
| Optimizer pick on all 22 scenarios: `lightning / super / judge off` (`reports/optimize.csv`) | 0.914 | 0.03 | 0.0038 | |
| Full eval, selected models, old retrieval (`reports/eval_retrieval_old`) | 0.939 | 0.005 | 0.0042 | 30 s / 74 s |
| Full eval, selected models, **new retrieval** (`reports/eval_retrieval_new`) | **0.967** | 0.004 | **0.0040** | 37 s / 52 s |

- **Retrieval benchmark** (`python scripts/retrieval_bench.py`, `reports/retrieval_bench/results.csv`): measures, with no draft LLM calls ($0), whether the context given to the draft step contains the labelled page (±1) for each of the 48 key points with expected citations. 9 local setups compared:

  | Setup | Right page in context | Retrieval time |
  |---|---|---|
  | bge-small + MiniLM-L6 reranker (old) | 91.7% | 1.56 s |
  | + contextual chunk headers | 93.8% | 1.36 s |
  | jina-reranker-v1-turbo | 95.8% | 1.14 s |
  | bge-reranker-v2-m3 (int8) | 97.9% | 21 s (too slow on CPU) |
  | bge-base / arctic-embed-m embeddings | 87.5% / 75.0% | ~1.4 s |
  | **headers + jina-turbo (adopted)** | **97.9%** | **1.24 s** |

  Table-aware parsing (`ingest.tables` in `config/pipeline.yaml`, PyMuPDF `find_tables()` → markdown rows, per-page fallback to flat text) is built but off by default: page recall unchanged (97.9%), verifier drops 3.1% → 1.6%, but one full eval scored lower (0.967 → 0.933, `reports/eval_tables`), so it waits for repeated runs.

  **Run-to-run variance:** the same code and models score differently between runs (free models, one run per setup). A control re-run of unchanged code scored 0.918 where an earlier run had 0.967, so treat differences under ~0.03 in quality as noise. In the same time window, the robustness fixes below scored **0.937** vs **0.918** for the unchanged code (`reports/eval_robustness`, `reports/eval_control_master`).

  **Hybrid chunking** (after an independent review of how corpus-specific the ingestion was): clause-only 47/48, plain recursive at 1,000 characters 44/48, hybrid **48/48** with ~15% less context; turning the synonyms file off costs 2 key points, so it stays on as a config file.

  Bigger embedding models were worse, so the reranker, not the embedding model, was the bottleneck. In the full eval above, the new retrieval raised key-point recall from 0.896 to 0.977 and accuracy from 0.926 to 0.960, at slightly lower cost. Two scenarios got worse on citation or category checks, but in both the expected page was in the context: the draft model cited another page. One run each, so treat ±1 scenario as noise.

- **Optimizer run:** all 22 scenarios, 8 models from 3 providers (OpenRouter, Google AI Studio, Groq). It tried 10 of 576 combinations, spent $0.42 of its $5 budget and took 22 minutes. Gemma (Google 503s) and Groq (free 8K tokens/minute, below one draft prompt) trials came back *incomplete* (provider failures, not scored as low quality). The pick costs $0.0038 per answer vs $0.0138 for the strongest model everywhere (−72%), at quality 0.914. Fallbacks cross providers: draft `nemotron-super` → `gemini-flash-lite`.
- **Load test** (`python scripts/loadtest.py --n 25`) against the Docker service: 25 of 25 succeeded, p50 83 s, p95 94 s. Summed per-request costs equal the ledger increase exactly.
  - The first attempt (`reports/loadtest_before_fix.json`) got only 12 of 25. Fallback calls from the analyze step had used up the draft step's primary model's per-minute budget.
  - The fix: a call now queues up to `gateway.limiter_max_wait_s` (120 s) before falling back.
- The 2-page write-up is in `docs/writeup.pdf`.

## Python client

```bash
pip install ./client
```

```python
from nubra_client import PlannerClient, AsyncPlannerClient, BudgetExceededError

with PlannerClient("http://localhost:8000", api_key=None) as c:
    r = c.plan("A fintech app wants to place orders for users via one shared API key ...", max_cost_usd=0.05)
    for step in r.plan:
        print(step.step, [(x.document, x.page) for x in step.citations])
```

The client has typed request and response models (pydantic). Its exceptions are `InvalidRequestError`, `AuthenticationError`, `BudgetExceededError`, `RateLimitedError`, `TimeoutError`, `ServerError` and `ConnectionError`.

It retries 429, 502, 503, 504, timeouts and connection errors with backoff, honouring `Retry-After`. It never retries 401, 402 or 422. `AsyncPlannerClient` has the same API.

## Tests

```bash
python -m pytest -q                 # ingestion, gateway, API, load, failure injection, eval, optimizer
cd client && python -m pytest -q    # client library
```

The tests use a fake provider (`api: fake`) with configurable latency and injected failures (429, 500, timeout, bad JSON), so they need no keys. They cover:
- 50 parallel requests under a tight budget: spend never exceeds the budget, and total cost equals the sum of per-request costs;
- 25 parallel requests within RPM limits;
- fallback when the primary model fails;
- the optimizer choosing the cheapest passing combination and staying within its budget.
- scale-out against an in-memory Redis (`fakeredis`): two app instances share the answer cache and the inbound limit, and Redis errors never fail a request;
- the registry: every amendment quote is on its stated page and every explicit amendment fires;
- chunking: no false clause labels for amounts or times, recursive fallback, size caps, and a scanned PDF stopping ingest.

## Layout

```
planner/ ingest/ retrieval/ llm/ pipeline/ api/ evaluation/ optimize/ observability/
config/  documents.yaml models.yaml models.example.yaml pipeline.yaml selected.yaml
data/raw/ (16 source documents)   eval/scenarios.jsonl   reports/   client/   tests/   deploy/
```
