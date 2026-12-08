"""HTTP API (the "API gateway" layer): auth, inbound rate limit, overload protection,
request ids, JSON error envelope, POST /v1/plan (+ SSE stream), /metrics, /healthz."""
from __future__ import annotations

import asyncio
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

from planner.config import env_float, load_models, load_selected
from planner.llm.errors import Overloaded, PlannerError, RateLimited, Unauthorized
from planner.llm.ledger import Ledger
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
    """Per-API-key requests-per-minute limit on our own API (protects the shared budget)."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.rpm:
            raise RateLimited(f"more than {self.rpm} requests per minute for this API key",
                              retry_after=max(1.0, 60 - (now - q[0])))
        q.append(now)


def build_planner() -> Planner:
    from planner.retrieval.retriever import Retriever
    models = load_models()
    state = Path(os.environ.get("LEDGER_FILE", ROOT / "data" / "ledger.json"))
    state.parent.mkdir(parents=True, exist_ok=True)
    total = Ledger(env_float("TOTAL_BUDGET_USD", 5.0), "total budget", state_file=state)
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
    max_inflight = int(os.environ.get("MAX_INFLIGHT", "64"))
    inbound = InboundLimiter(int(os.environ.get("INBOUND_RPM_PER_KEY", "600")))
    state = {"inflight": 0}

    def admit(request: Request) -> None:
        key = request.headers.get("x-api-key", "")
        if api_keys and key not in api_keys:
            raise Unauthorized("missing or invalid X-API-Key")
        caller = key or (request.client.host if request.client else "anon")
        inbound.check(caller)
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
        admit(request)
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
        admit(request)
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
        return {"status": "ok"}

    @app.get("/v1/usage")
    async def usage():
        return app.state.planner.global_ledger.snapshot()

    @app.get("/metrics")
    async def prom():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def app_factory() -> FastAPI:
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    return create_app()
