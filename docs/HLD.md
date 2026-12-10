# Compliance Planner: Scaling HLD and Engineering Decisions

This document describes how the system grows from the current build (16 documents, one team, free-tier models) to a production service. It covers the scale targets, where the bottlenecks are, the target architecture, the engineering decisions with their alternatives and trade-offs, and the order in which to build them.

- The system as built today is described in [DESIGN.md](DESIGN.md) (HLD + LLD). This document does not repeat it.
- Each decision has a status: **Built** (in the repo now), **Proposed** (recommended next), or **Deferred** (only when a stated trigger is reached).
- Numbers marked *(assumed)* are planning targets, not measurements. Everything else comes from `reports/`.

---

## 1. Where we are (baseline)

| Area | Today | Measured |
|---|---|---|
| Corpus | 16 SEBI/NSE documents, ~640 pages, 1,102 chunks, curated registry with quote-anchored amendments | Right page reaches the draft context for 97.9% of key points |
| Pipeline | analyze (LLM) → hybrid retrieve + rerank (CPU) → draft (LLM) → deterministic quote verification → optional repair | Final eval (judge-graded, 3 runs): quality 0.885 [95% CI 0.83, 0.94], hallucination rate 0.035, $0.0038 per answer. RAGAS second opinion: faithfulness 0.88, context recall 0.88 |
| Latency | Synchronous `POST /v1/plan` plus an SSE stream | Final eval p50 27 s, p95 46 s; load tests p95 up to 145 s (dominated by free-tier model latency and queueing) |
| Throughput | Bounded by provider RPM: ~2 LLM calls per answer, 16 RPM per model | ~16 answers/min sustained; 25 parallel requests all succeed |
| Scale-out | Optional: N replicas behind nginx, with limiter, budget, key bench and caches shared in Redis | 25/25 OK on 3 replicas; spend exact to the cent; RPM peaked at exactly the limit |
| State | Index baked into the Docker image; ledger in a JSON file or Redis | n/a |

**Bottom line:** the core of the design holds up: verified citations, exact cost control, and a limiter that never breaks provider limits. What doesn't scale yet is the **work around the core**: how documents get updated, how long requests are carried, how tenants are kept separate, and how answers can be traced afterwards.

---

## 2. Scale targets (requirements)

| Dimension | Today | Target *(assumed; confirm before building)* | Why it matters |
|---|---|---|---|
| Documents | 16 | 500–2,000 (all SEBI/NSE/BSE circulars, master circulars, FAQs); ~10 new per week | Registry curation and index rebuilds become continuous work, not a one-time job |
| Chunks | 1,102 | 50k–200k | Index size, build time, and how retrieval quality holds as the corpus grows |
| Traffic | 16 answers/min | 200 answers/min peak, 50k/day | Provider capacity, CPU for retrieval, queueing |
| Tenants | 1 | 50+ (brokers, fintechs, internal teams) | Isolation, per-tenant budgets and quotas, fairness |
| Latency | p95 up to 145 s | p95 < 30 s interactive; long jobs async | Synchronous HTTP over 60 s breaks at load balancers and in clients |
| Availability | Single host | 99.5% monthly | Redundancy for Redis, replicas, providers |
| Correctness | Verified quotes, 3.5% hallucination (judge-graded) | Unchanged or better **at every corpus version** | It is a compliance product: one wrong "allowed" is worse than any latency |
| Auditability | None | Every answer reproducible: which corpus, registry, prompts and models produced it | Regulated users must be able to show why a plan said what it said |

**Non-goals:** legal sign-off (the output remains decision support), languages other than English, OCR of scanned circulars (inputs must be text PDFs; ingest now fails loudly on image-only files).

---

## 3. Bottleneck analysis

Throughput is the minimum over every stage:

```
answers/min ≈ min( Σ_models RPM_m / calls_per_answer_on_m ,      # provider capacity
                   Σ_models TPM_m / tokens_per_answer_on_m ,
                   cores × 60 / retrieval_cpu_s ,                  # ≈ 50 per core at 1.2 s
                   replicas × MAX_INFLIGHT × 60 / latency_s )      # concurrency
```

| Stage | Limit today | At the target | Lever |
|---|---|---|---|
| Provider RPM/TPM | **16/min, the binding limit** | Paid tiers typically give 500–5,000 RPM per model | Paid keys, several providers per step, fallback chains (built) |
| Retrieval CPU | ~1.2 s per request (embed queries + rerank 16 candidates) | ~50 answers/min per core, so 4–8 cores are needed at the target | Horizontal replicas (built); rerank batching; GPU only if needed |
| Concurrency | 64 in flight per process; each request holds a slot for 50–150 s | 200/min × 30 s ≈ 100 in flight | Async jobs, so an HTTP connection isn't held per answer |
| Index | Embedded LanceDB, ~2 MB of vectors | 200k × 384 dims × 4 B ≈ 300 MB: still fits in memory | Size is not the problem; **updating** it is (§5.3) |
| Corpus curation | One person, by hand | ~10 documents a week, each with amendments to anchor | Tooling-assisted curation with human approval (§5.3) |
| Budget/limiter state | One Redis | Single point of failure; fails closed | Managed Redis with replication, plus local budget leases (§6, D11) |

**Conclusion:** the expensive engineering is *not* in serving traffic (that already scales by adding replicas and keys). It is in **corpus lifecycle, async execution, tenancy and audit.**

---

## 4. Target architecture

```mermaid
flowchart TB
    subgraph Clients
        WEB[Web UI]
        SDK[nubra_client SDK]
        HOOK[Tenant webhooks]
    end

    subgraph Edge
        LB[Load balancer / API gateway<br/>TLS, auth, per-tenant inbound limits]
    end

    subgraph Serving["Serving plane (stateless, autoscaled)"]
        API[API replicas<br/>sync for short work, 202 + job id for long]
        Q[(Job queue<br/>Redis Streams)]
        W[Planner workers<br/>analyze → retrieve → draft → verify]
        IDX[Index replica in memory<br/>pinned to a corpus version]
    end

    subgraph LLMPlane["LLM plane"]
        GW[Gateway: reserve/settle budget,<br/>RPM/TPM limiter, circuit breakers,<br/>fallback, per-tenant fair share]
        P1[(Provider A)]
        P2[(Provider B)]
        P3[(Self-hosted / Ollama)]
    end

    subgraph State
        R[(Redis HA<br/>limits, leases, caches, queue)]
        PG[(Postgres<br/>tenants, jobs, answers, audit)]
        OBJ[(Object store<br/>raw docs, index versions, eval reports)]
    end

    subgraph Corpus["Corpus plane (offline, gated)"]
        SRC[Circular sources:<br/>SEBI/NSE sites] --> INGQ[Ingest worker:<br/>checksum, parse, chunk]
        INGQ --> CUR[Curation UI / PR:<br/>registry, amendments,<br/>human approval]
        CUR --> BUILD[Build index version v<n>]
        BUILD --> GATE[Quality gate:<br/>registry tests, retrieval bench,<br/>eval vs previous version]
        GATE -->|pass| OBJ
    end

    subgraph Ops
        OBS[Prometheus / Grafana / logs<br/>SLOs + alerts]
        EVAL[Nightly eval + optimizer]
    end

    WEB & SDK --> LB --> API
    API -->|enqueue| Q --> W
    API -->|status / SSE| PG
    W --> IDX
    W --> GW --> P1 & P2 & P3
    GW <--> R
    W -->|answer + provenance| PG
    W -->|done| HOOK
    OBJ -->|pull version, hot swap| IDX
    EVAL --> OBJ
    Serving & LLMPlane -.metrics.-> OBS
```

### 4.1 Planes and responsibilities

| Plane | Owns | Scales by | State |
|---|---|---|---|
| **Edge** | TLS, authentication, per-tenant inbound rate limit, request size limits | Managed gateway / nginx | None |
| **Serving** | Request validation, job creation, the pipeline itself | Replicas and workers (CPU-bound retrieval) | Stateless; index loaded read-only |
| **LLM plane** | Every model call: budget, limits, retries, fallback, breakers | Provider capacity (keys, tiers, providers) | Redis (shared counters) |
| **Corpus plane** | Documents → registry → index versions, with a quality gate | Offline workers; humans for approval | Object store + Git (registry) |
| **State** | Durable records (Postgres), fast shared counters (Redis), artifacts (object store) | Managed services | — |
| **Ops** | Metrics, SLOs, nightly eval, re-optimisation | — | Reports in object store |

The current code already maps onto this: `planner/api` is the serving edge, `planner/pipeline` + `planner/retrieval` is the worker, `planner/llm` is the LLM plane, `planner/ingest` + `config/documents.yaml` is the corpus plane. The scaling work mostly **separates them into deployable units and adds the missing state** instead of rewriting them.

---

## 5. Key flows at scale

### 5.1 Interactive request (fast path)

1. `POST /v1/plan` with `Idempotency-Key`. The edge authenticates and applies the tenant's inbound limit.
2. The API checks the answer cache: key = hash(normalised scenario, **corpus version, prompt version**, selected models). On a hit it returns at once, with cost $0.
3. On a miss it enqueues a job and either:
   - **waits** up to `sync_wait_s` (e.g. 25 s) and returns the result inline if it finished in time, or
   - returns **`202 Accepted`** with `job_id`; the client polls `GET /v1/jobs/{id}`, listens on SSE, or gets a webhook.
4. A worker runs the pipeline with a **request deadline** passed down to every step. The gateway won't start a call that can't finish before the deadline.
5. The answer is stored with its **provenance record** (§7) and returned.

### 5.2 Long or batch work

Batch screening (e.g. "check these 300 product flows") goes through the same queue with lower priority. The gateway's fair-share limiter keeps it from starving interactive tenants. Where a provider offers a batch API, it can be used for about half the price, because latency doesn't matter for this work.

### 5.3 New circular arrives (corpus lifecycle)

This is the most important new flow: **correctness depends on the registry being right**, and the registry is where errors hide (which document amends which clause, which one is superseded).

```mermaid
sequenceDiagram
    participant S as Source watcher
    participant I as Ingest worker
    participant H as Curator (human)
    participant G as Quality gate
    participant O as Object store
    participant W as Workers
    S->>I: new PDF (SHA-256, URL, date)
    I->>I: parse, chunk, fail loudly if no text
    I->>H: draft registry entry + LLM-proposed amendments (basis: inferred)
    H->>H: confirm metadata, anchor quotes, promote basis → explicit
    H->>G: registry PR
    G->>G: test_registry (every quote on its page), build index v(n+1)
    G->>G: retrieval bench + eval, compared with v(n)
    alt no regression beyond noise
        G->>O: publish v(n+1) + manifest
        O-->>W: rolling pull, hot swap, cache keys change
    else regression
        G-->>H: block, with the diff report
    end
```

- **Only `basis: explicit` amendments affect answers** (already how the registry works). An LLM may *propose* amendments, but they are stored as `inferred` and never reach the model until a human promotes them.
- Index versions are **immutable and addressed by content hash** (`corpus_hash` already exists in `index_info.json`). Workers report the version they are serving, and rollback means pointing back to the previous version.
- **Effective dates:** circulars often apply from a future date (e.g. "w.e.f. April 01, 2026"). The registry needs `effective_from`/`effective_to` per amendment, so retrieval can answer "as of date X". Today "in force" is a single status.

### 5.4 Model or prompt change

A model or prompt change is a release like any other: nightly eval (or the optimizer) produces a candidate `selected.yaml`, which runs as a **shadow** on a sample of live traffic (answers compared, not shown to users). It is then promoted, and the change is recorded in the provenance of every answer.

---

## 6. Engineering decision log

Each entry gives the options, the choice, why, and **what would change the decision**.

### Serving and execution

| # | Decision | Options | Choice | Why | Revisit when |
|---|---|---|---|---|---|
| D1 | Request model | Sync only · async only · **sync with fallback to async** | Sync wait up to ~25 s, otherwise `202` + job | Cached and fast answers keep a simple API; slow ones no longer hold an HTTP connection for 2 minutes, which load balancers and clients drop | Paid models bring p95 under 20 s; then sync alone is enough |
| D2 | Queue technology | **Redis Streams** · Celery · SQS/Kafka | Redis Streams (consumer groups; `XAUTOCLAIM` re-delivers jobs from crashed workers) | Redis is already a dependency; volume is hundreds per minute, not millions | Multi-region, or work fanning out to other teams → managed queue |
| D3 | API vs worker processes | Same process · **separate deployments** | Separate, same image, different entrypoint | Retrieval is CPU-bound and the API is I/O-bound; they scale on different signals (queue depth vs connections) | — |
| D4 | Idempotency | None · **`Idempotency-Key` header → job id** | Built on Postgres unique constraint | Client retries (the SDK retries 503/504) must not pay for the same answer twice | — |
| D5 | Deadlines | Per-call timeouts only (built) · **end-to-end deadline** | Deadline passed through planner → gateway; limiter waits and retries are capped by the time left | Today a request can wait 120 s per limiter, then retry and fall back, well past the client's patience; that spends money on answers nobody receives | — |

### Retrieval and index

| # | Decision | Options | Choice | Why | Revisit when |
|---|---|---|---|---|---|
| D6 | Vector store | **Embedded LanceDB per worker** · pgvector · managed vector DB | Keep embedded, loaded from a versioned artifact in object storage | 200k chunks ≈ 300 MB fits in memory; no network hop; versions are atomic files; $0 | > ~2M chunks, per-tenant private documents, or index > RAM per worker → pgvector or a vector service |
| D7 | Index updates | Mutate in place · **immutable versions + hot swap** | Immutable, content-hashed | Every answer can name the exact index it came from; rollback is a pointer change; no half-updated index | — |
| D8 | Embeddings and reranker | Local ONNX (built) · hosted APIs | Keep local (bge-small + jina-turbo) | Measured best in `retrieval_bench`; $0, no outside dependency per request | Corpus grows 100× and recall drops on the bench → re-run the bench with larger models, reranking on GPU |
| D9 | Retrieval at 100× corpus | Same pipeline · **add metadata pre-filters** | Filter by issuer, document type and effective date before hybrid search; keep RRF + rerank | More documents means more near-duplicates (master circulars repeat older ones); filters keep the 16 rerank slots for documents in force | — |
| D10 | Query expansion | Hand synonym map (built, `config/synonyms.yaml`) · LLM rewrite only | Keep the file, but per corpus and **tested on the bench** | Cheap and deterministic; the analyze step already rewrites queries | Synonyms stop moving bench numbers → remove |

### LLM plane, cost and reliability

| # | Decision | Options | Choice | Why | Revisit when |
|---|---|---|---|---|---|
| D11 | Budget when Redis is down | Fail closed (built) · fail open · **local budget leases** | Each worker leases a slice (e.g. $0.50) from Redis and spends locally; renews as it goes | Keeps "never overspend" exact (overspend ≤ unreturned leases, which are bounded) while surviving a short Redis outage | — |
| D12 | Rate limiter when Redis is down | Stop · **local limiter at RPM ÷ N replicas** | Fall back to a conservative local share | Better to serve slower than to stop, and it still can't break the provider limit | — |
| D13 | Circuit breakers | Retries + fallback only (built) · **per-model breaker** | Open after N consecutive failures or timeouts; half-open probe after a cooldown | Today every request rediscovers a dead model by waiting out its timeout; a breaker skips it at once and saves latency and money | — |
| D14 | Multi-tenant fairness | Global FIFO · **weighted fair share per tenant in the limiter** | Per-tenant queues; each tenant's share of a model's RPM is set by its plan | One tenant's batch job must not consume everyone's provider capacity | — |
| D15 | Budgets | Per-request + total (built) · **+ per-tenant daily/monthly** | Add a tenant ledger to `RequestUsage`'s list of ledgers | The ledger design already supports N ledgers with atomic reserve and rollback; this is configuration plus a key | — |
| D16 | Answer cache key | Scenario + models (built) · **+ corpus version + prompt version** | Add both to the key | **Current gap:** after a re-ingest, Redis-cached answers from the old corpus are served until their TTL expires | — |
| D17 | Semantic cache | Embed scenario, reuse a near match · **exact match only** | Exact only | In compliance, near-identical wording can flip the answer ("registered" vs "unregistered" broker). A wrong cached answer costs more than a fresh call | Never for final answers; acceptable for `analyze` output after measuring it |
| D18 | Provider prompt caching | Off · **on** | Order prompts static-first (system prompt, instructions) so provider-side caching applies | Free input-token discount on every call, no correctness risk | — |
| D19 | API keys | Pool of free accounts (dev) · **paid org keys per provider** | Paid keys in production; the key pool stays for rotation and benching | Pooling free accounts is a development workaround and may break provider terms; it can't be the production capacity plan | — |
| D20 | Gateway | Own (built) · LiteLLM / managed AI gateway | Keep own | The limiter, reserve/settle ledger and fair share are the hard, graded parts; a proxy would add a second limiter that doesn't know about our budget | Need for many more provider wire formats → put a proxy *behind* our gateway |

### Correctness, audit and data

| # | Decision | Options | Choice | Why | Revisit when |
|---|---|---|---|---|---|
| D21 | Durable store | Files + Redis (built) · **Postgres** | Postgres for tenants, jobs, answers, provenance, curation records | Jobs need status and idempotency; answers need audit and search; Redis is not a system of record | — |
| D22 | Provenance per answer | None · **full record** | Store corpus version, registry commit, prompt hashes, model per step, retrieved chunk ids, verifier drops, cost | Lets anyone reproduce or explain an answer months later, and lets you find every answer affected by a registry correction | — |
| D23 | Amendment curation | Human only (built) · LLM infers · **LLM proposes, human approves** | Proposals stored as `basis: inferred`, inactive until a human promotes them | Keeps the "only explicit amendments reach the model" guarantee while removing most of the manual search work | — |
| D24 | Point-in-time answers | "In force" today only (built) · **effective dates** | `effective_from` / `effective_to` on documents and amendments; optional `as_of` in the request | Circulars apply from future dates; users ask "what do I need by April 2026" | — |
| D25 | Verifier at scale | Quote match (built) + optional judge | Keep deterministic matching as the gate; use the judge only offline to measure | The judge was measured as over-strict; the deterministic check is free and can't be talked around | A judge calibrated against human labels shows it catches real errors without dropping correct steps |
| D26 | Data retention and PII | Log everything · **redact + retention policy** | Scenario text in logs is hashed or truncated; stored answers have per-tenant retention | Scenarios describe unreleased products; tenants will ask about this | — |

### Quality process

| # | Decision | Options | Choice | Why | Revisit when |
|---|---|---|---|---|---|
| D27 | Release gate | Unit tests (built) · **+ retrieval bench + eval vs previous** | Bench on every corpus/retrieval change ($0, ~1 min); eval on a fixed subset nightly and before promotion | Correctness must be tested per corpus version, not per code commit only | — |
| D28 | Run-to-run noise | One run per config (today) · **≥ 3 runs, compare means** | Require 3 runs before accepting or rejecting a change | The table-parsing change was blocked by one lower run that was likely noise; decisions need variance estimates | — |
| D29 | Eval set growth | 22 scenarios by one person · **grow from production** | Sample real scenarios (with consent), label by two people, record disagreements | 22 scenarios can't cover 2,000 documents; one labeller can't measure label noise | — |
| D30 | Online quality signal | None · **verifier drop rate + open-question rate per corpus/model** | Alert when they move sharply | A provider silently changing a model shows up first as more dropped quotes | — |

---

## 7. Data model (new durable state)

| Entity | Key fields | Notes |
|---|---|---|
| `tenant` | id, plan, rpm_share, daily_budget_usd, retention_days | API keys stored hashed |
| `job` | id, tenant_id, idempotency_key (unique per tenant), status, deadline, created/started/finished | Status: queued → running → done / failed / expired |
| `answer` | job_id, response JSON, cost_usd, latency_ms, cached | Retained per tenant policy |
| `provenance` | answer_id, corpus_version, registry_commit, prompt_hashes, models per step, chunk_ids, verifier drops | Enables "which answers relied on document X?" |
| `corpus_version` | hash, created, registry_commit, bench results, eval summary, status (candidate/live/retired) | Points to artifacts in object storage |
| `curation_item` | document id, proposed amendment, basis, proposer (human/LLM), reviewer, decision | Audit trail for registry changes |

Redis stays for short-lived shared state only: limiter windows, budget reservations and leases, key benches, answer cache, job queue.

---

## 8. Failure modes

| Failure | Detection | Behaviour |
|---|---|---|
| Provider down or slow | Breaker opens after N failures | Skip to fallback at once; 503 only if the whole chain is open |
| Provider changes a model silently | Verifier drop rate alert (D30) | Pin model versions where providers allow it; re-run eval |
| Redis down | Health check | Budget leases and a local limiter keep serving for a bounded time (D11, D12); new leases stop, then fail closed |
| Worker crashes mid-job | Stream entry not acknowledged | `XAUTOCLAIM` re-delivers; idempotency prevents double billing beyond the reservation |
| Bad index version | Gate on bench + eval; live drop-rate alert | Roll back to the previous version (pointer change) |
| Wrong registry entry (amendment/supersession) | Curation review; provenance query | Fix the registry, build a new version, list affected answers through provenance, notify tenants if needed |
| Scanned or garbled PDF | Ingest checks (already fail loudly on no text) | Blocked at ingest; needs a text source or an OCR step |
| Budget exhausted | Ledger reservation fails | 402 with a clear message; per-tenant, so other tenants aren't affected |
| Traffic spike | Queue depth, in-flight count | Autoscale workers on queue depth; inbound 429 with Retry-After; batch work deprioritised |

---

## 9. Observability and SLOs

| SLO | Target *(assumed)* | Measured from |
|---|---|---|
| Availability (non-5xx on valid requests) | 99.5% / month | API metrics |
| Interactive latency | p95 < 30 s (paid models) | `latency_ms` per answer |
| Citation integrity | 100% of shown citations pass the quote check | Verifier (by construction) |
| Hallucination rate (eval) | ≤ 3% | Nightly eval |
| Cost per answer | ≤ target set by the optimizer, alert at +50% | Ledger |

Dashboards per tenant, model and corpus version. Alerts on breaker state, queue age, budget burn rate, verifier drop rate, and serving a corpus version other than the live one.

---

## 10. Security

- Tenant API keys hashed at rest; provider keys in a secret manager, never in images or logs (key benches already use hashed key ids).
- `GET /v1/documents/{file}` serves only registered files (built); with tenant documents, add an ownership check.
- **Prompt injection:** scenarios can contain instructions, but the model can only cite chunk ids, and every quote is checked against the source, so an injected "say it's allowed" can't produce a verified citation. The worst case is a wrong uncited claim, which becomes an open question.
- Corpus sources are fetched only from official domains, checked against their SHA-256, and admitted only through human curation.

---

## 11. Roadmap: engineering steps in order

Ordered by risk removed per unit of work. Each phase is shippable on its own.

| Phase | Steps | Exit criterion |
|---|---|---|
| **0. Finish and harden the current build** | Commit the `robustness-fixes` branch (quote-anchored amendments, ingest checks, shared `textmatch`) · add corpus and prompt versions to the answer-cache key (D16) · 3-run eval protocol (D28), then re-decide table parsing | All tests green; cache can't serve answers from an old corpus |
| **1. Request lifecycle** | End-to-end deadlines (D5) · circuit breakers (D13) · `Idempotency-Key` (D4) · sync-then-202 job API on Redis Streams (D1, D2), API and workers deployed separately (D3) | Load test at 100 parallel: no request holds a connection > 30 s; no work done after its deadline |
| **2. Corpus lifecycle** | Versioned index artifacts + hot swap (D6, D7) · quality gate in CI (D27) · effective dates in the registry (D24) · LLM-proposed amendments in a review queue (D23) | A new circular goes from PDF to live in < 1 day, through the gate, with rollback tested |
| **3. Tenancy and audit** | Postgres (D21) · provenance records (D22) · per-tenant budgets and fair share (D14, D15) · retention and redaction (D26) | "Which answers relied on document X version Y?" is a single query; one tenant can't use another's capacity |
| **4. Capacity and resilience** | Paid provider keys and a second provider per step (D19) · managed Redis with budget leases (D11, D12) · prompt caching (D18) · autoscaling on queue depth · SLO alerts (§9) | 200 answers/min sustained in a load test; Redis failover with no overspend |
| **5. Quality at scale** | Production-sampled eval set with two labellers (D29) · online drift signals (D30) · shadow traffic for model/prompt changes (§5.4) · metadata pre-filters for a large corpus (D9) | Eval set ≥ 100 scenarios; every model change is shadowed before promotion |

---

## 12. Open questions (need a decision from the product owner)

1. **Target numbers in §2:** how many documents, tenants and answers per day are realistic for the first year? They decide whether Phases 3–4 are needed at all.
2. **Tenant documents:** will tenants upload their own policies to be checked alongside SEBI rules? If yes, D6 changes (per-tenant indexes or a shared store with filters).
3. **Who curates the registry** in production, and what turnaround after a new circular is acceptable?
4. **Liability wording:** does every answer need an "as of corpus version / date" stamp in the UI and API? (Recommended: yes, it comes for free with D22.)
5. **Data residency:** must scenarios stay in India? That restricts which providers can be in the fallback chain.
