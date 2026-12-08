"""HTTP API (the "API gateway" layer): auth, inbound rate limit, overload protection,
request ids, JSON error envelope, POST /v1/plan (+ SSE stream), /metrics, /healthz."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from planner import state as shared
from planner.config import env_float, load_models, load_selected
from planner.llm.errors import Overloaded, PlannerError, RateLimited, Unauthorized
from planner.llm.ledger import Ledger

try:
    from planner.llm.ledger import make_total_ledger
except ImportError:  # pragma: no cover - until the Redis ledger lands
    def make_total_ledger(budget_usd, state_file):
        return Ledger(budget_usd, "total budget", state_file=state_file)
from planner.observability import metrics
from planner.observability.logging import request_id, setup_logging
from planner.pipeline.planner import Planner
from planner.pipeline.schemas import PlanRequest, PlanResponse
from planner.registry import ROOT, load_registry

STATIC = Path(__file__).parent / "static"

log = logging.getLogger("planner.api")


def error_body(type_: str, message: str) -> dict:
    return {"error": {"type": type_, "message": message}}


class InboundLimiter:
    """Per-API-key requests-per-minute limit on our own API (protects the shared budget).
    In-process sliding window; used when REDIS_URL is not set (one server process)."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self.hits: dict[str, deque] = defaultdict(deque)

    async def check(self, key: str) -> None:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.rpm:
            raise RateLimited(f"more than {self.rpm} requests per minute for this API key",
                              retry_after=max(1.0, 60 - (now - q[0])))
        q.append(now)


# Sliding-window estimate over two fixed 60 s windows (current count + previous count
# weighted by how much of it still overlaps the last 60 s). Check and increment in one
# script, so concurrent workers can never both take the last slot.
_INBOUND_LUA = """
local cur = tonumber(redis.call('GET', KEYS[1]) or '0')
local prev = tonumber(redis.call('GET', KEYS[2]) or '0')
if prev * tonumber(ARGV[1]) + cur >= tonumber(ARGV[2]) then return 0 end
redis.call('INCR', KEYS[1])
redis.call('PEXPIRE', KEYS[1], ARGV[3])
return 1
"""


class RedisInboundLimiter:
    """The same limit, shared by every worker/replica through Redis. Fails open: if Redis
    is unreachable the request is let through (the budget ledger still protects spend)."""

    WINDOW_S = 60

    def __init__(self, rpm: int):
        self.rpm = rpm

    async def check(self, key: str) -> None:
        now = time.time()
        idx = int(now // self.WINDOW_S)
        weight = 1 - (now - idx * self.WINDOW_S) / self.WINDOW_S
        # hash the caller: API keys are secrets and must not appear in Redis key names
        caller = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        k_cur, k_prev = (shared.key("inbound", caller, str(i)) for i in (idx, idx - 1))
        try:
            ok = await shared.async_client().eval(_INBOUND_LUA, 2, k_cur, k_prev, weight, self.rpm,
                                                  2 * self.WINDOW_S * 1000)
        except Exception as e:
            log.warning("inbound limiter unavailable, allowing request", extra={"error": str(e)[:200]})
            return
        if not int(ok):
            raise RateLimited(f"more than {self.rpm} requests per minute for this API key",
                              retry_after=max(1.0, (idx + 1) * self.WINDOW_S - now))


def build_planner() -> Planner:
    from planner.retrieval.retriever import Retriever
    models = load_models()
    state = Path(os.environ.get("LEDGER_FILE", ROOT / "data" / "ledger.json"))
    state.parent.mkdir(parents=True, exist_ok=True)
    total = make_total_ledger(env_float("TOTAL_BUDGET_USD", 5.0), state)
    retriever = Retriever()
    retriever.warm_up()  # load embedding + reranker models before the first request
    return Planner(models, load_selected(models), retriever, global_ledger=total,
                   answer_cache_size=int(os.environ.get("ANSWER_CACHE_SIZE", "256")))


def create_app(planner: Planner | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.planner is None:
            app.state.planner = await asyncio.to_thread(build_planner)
        yield

    app = FastAPI(title="Compliance Planner", version="1.0.0", lifespan=lifespan)
    app.state.planner = planner
    api_keys = {k.strip() for k in os.environ.get("SERVICE_API_KEYS", "").split(",") if k.strip()}
    max_inflight = int(os.environ.get("MAX_INFLIGHT", "64"))  # per worker process
    rpm = int(os.environ.get("INBOUND_RPM_PER_KEY", "600"))
    inbound = RedisInboundLimiter(rpm) if shared.enabled() else InboundLimiter(rpm)
    state = {"inflight": 0}

    async def admit(request: Request) -> None:
        key = request.headers.get("x-api-key", "")
        if api_keys and key not in api_keys:
            raise Unauthorized("missing or invalid X-API-Key")
        caller = key or (request.client.host if request.client else "anon")
        await inbound.check(caller)
        if state["inflight"] >= max_inflight:
            raise Overloaded(f"server busy ({max_inflight} requests in flight); retry shortly")

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id.reset(token)
        response.headers["x-request-id"] = rid
        return response

    @app.exception_handler(PlannerError)
    async def planner_error(_: Request, e: PlannerError):
        metrics.requests.labels(status=str(e.status)).inc()
        headers = {}
        if isinstance(e, RateLimited) and e.retry_after:
            headers["Retry-After"] = str(int(e.retry_after + 0.999))
        return JSONResponse(error_body(e.type, e.message), status_code=e.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, e: RequestValidationError):
        metrics.requests.labels(status="422").inc()
        msg = "; ".join(f"{'.'.join(str(x) for x in err['loc'][1:])}: {err['msg']}" for err in e.errors())
        return JSONResponse(error_body("invalid_request", msg), status_code=422)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, e: Exception):
        log.exception("unhandled error")
        metrics.requests.labels(status="500").inc()
        return JSONResponse(error_body("internal_error", "internal server error"), status_code=500)

    @app.post("/v1/plan", response_model=PlanResponse, response_model_exclude_none=False)
    async def plan(body: PlanRequest, request: Request):
        await admit(request)
        state["inflight"] += 1
        metrics.inflight.inc()
        t0 = time.perf_counter()
        try:
            result = await app.state.planner.plan(body.scenario, body.max_cost_usd)
        finally:
            state["inflight"] -= 1
            metrics.inflight.dec()
        metrics.requests.labels(status="200").inc()
        metrics.request_latency.observe(time.perf_counter() - t0)
        u = result.response.usage
        log.info("plan done", extra={"cost_usd": u.cost_usd, "latency_ms": u.latency_ms,
                                     "models": [m.model_dump() for m in u.models],
                                     "dropped": result.response.verification.citations_dropped})
        return result.response

    @app.post("/v1/plan/stream")
    async def plan_stream(body: PlanRequest, request: Request):
        """Server-sent events: progress per pipeline step, then the final result
        (event: result) or an error (event: error) using the same JSON shapes."""
        await admit(request)
        queue: asyncio.Queue = asyncio.Queue()

        async def on_event(name: str, data: dict) -> None:
            await queue.put((name, data))

        async def run():
            state["inflight"] += 1
            try:
                r = await app.state.planner.plan(body.scenario, body.max_cost_usd, on_event=on_event)
                await queue.put(("result", r.response.model_dump()))
            except PlannerError as e:
                await queue.put(("error", error_body(e.type, e.message)))
            except Exception:
                log.exception("stream failed")
                await queue.put(("error", error_body("internal_error", "internal server error")))
            finally:
                state["inflight"] -= 1
                await queue.put(None)

        async def events():
            task = asyncio.create_task(run())
            try:
                while (item := await queue.get()) is not None:
                    name, data = item
                    yield f"event: {name}\ndata: {json.dumps(data)}\n\n"
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/", include_in_schema=False)
    async def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/v1/documents/{filename}")
    async def document(filename: str):
        """The source document behind a citation (only the 16 registered files)."""
        meta = load_registry().by_file(filename)
        if meta is None:
            return JSONResponse(error_body("not_found", "unknown document"), status_code=404)
        media = "application/pdf" if filename.endswith(".pdf") else             "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        return FileResponse(ROOT / "data" / "raw" / meta.file, media_type=media,
                            headers={"Content-Disposition": f'inline; filename="{meta.file}"'})

    @app.get("/healthz")
    async def healthz():
        if not shared.enabled():
            return {"status": "ok"}
        try:
            await asyncio.wait_for(shared.async_client().ping(), timeout=2)
        except Exception as e:
            # without Redis this replica cannot see the shared budget or limits: report
            # unhealthy so the orchestrator / load balancer can act on it
            return JSONResponse({"status": "degraded", "redis": f"error: {type(e).__name__}"},
                                status_code=503)
        return {"status": "ok", "redis": "ok"}

    @app.get("/v1/usage")
    async def usage():
        ledger = app.state.planner.global_ledger
        if shared.enabled():  # Redis-backed ledger: blocking round trip, keep it off the loop
            return await asyncio.to_thread(ledger.snapshot)
        return ledger.snapshot()

    @app.get("/metrics")
    async def prom():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def app_factory() -> FastAPI:
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    return create_app()
