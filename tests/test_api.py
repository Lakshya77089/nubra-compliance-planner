import asyncio

import httpx
import pytest

from planner.api.main import create_app
from planner.config import StepChoice
from tests.conftest import fake_model

SCENARIO = "A stockbroker wants to let its retail clients run their own Python strategies through its trading API."


def client(planner):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(planner)), base_url="http://t")


async def test_plan_response_shape_and_verification(make_planner):
    async with client(make_planner()) as c:
        r = await c.post("/v1/plan", json={"scenario": SCENARIO})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) >= {"plan", "not_allowed", "open_questions", "usage"}
    # the real quote survives, with document/page filled from the chunk
    assert len(body["plan"]) == 1
    cit = body["plan"][0]["citations"][0]
    assert cit["document"].endswith((".pdf", ".docx")) and cit["quote"]
    # invented quote -> moved to open questions; bogus chunk id but real quote -> re-pointed
    assert any("Invented requirement" in q["question"] for q in body["open_questions"])
    assert len(body["not_allowed"]) == 1
    assert body["verification"]["citations_dropped"] == 1
    u = body["usage"]
    assert u["cost_usd"] > 0 and u["input_tokens"] > 0
    assert {m["step"] for m in u["models"]} == {"analyze", "draft", "verify"}


async def test_validation_error_envelope(make_planner):
    async with client(make_planner()) as c:
        r = await c.post("/v1/plan", json={"scenario": "short"})
    assert r.status_code == 422
    assert r.json()["error"]["type"] == "invalid_request"


async def test_per_request_cap_returns_402(make_planner):
    async with client(make_planner()) as c:
        r = await c.post("/v1/plan", json={"scenario": SCENARIO, "max_cost_usd": 0.0000001})
    assert r.status_code == 402
    assert r.json()["error"]["type"] == "budget_exceeded"


async def test_provider_failure_falls_back(make_planner):
    models = {"bad": fake_model("bad", fail_mode="server_error", fail_rate=1.0), "good": fake_model("good")}
    sel = {s: StepChoice(model="bad", fallbacks=["good"]) for s in ("analyze", "draft", "verify")}
    async with client(make_planner(models, sel)) as c:
        r = await c.post("/v1/plan", json={"scenario": SCENARIO})
    assert r.status_code == 200
    assert {m["model"] for m in r.json()["usage"]["models"]} == {"good"}


async def test_all_providers_down_returns_502(make_planner):
    models = {"bad": fake_model("bad", fail_mode="server_error", fail_rate=1.0)}
    sel = {s: StepChoice(model="bad") for s in ("analyze", "draft", "verify")}
    p = make_planner(models, sel)
    p.gateway.settings.backoff_base_s = 0.01
    async with client(p) as c:
        r = await c.post("/v1/plan", json={"scenario": SCENARIO})
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_error"


async def test_parallel_load_costs_add_up_and_budget_holds(make_planner):
    p = make_planner(budget=0.02)
    async with client(p) as c:
        rs = await asyncio.gather(*[c.post("/v1/plan", json={"scenario": SCENARIO}) for _ in range(50)])
    ok = [r for r in rs if r.status_code == 200]
    over = [r for r in rs if r.status_code == 402]
    assert len(ok) + len(over) == 50
    led = p.global_ledger
    assert led.spent <= 0.02 + 1e-12 and led.reserved == pytest.approx(0)
    # every billed call belongs to exactly one response or one failed request; nothing lost
    assert sum(r.json()["usage"]["cost_usd"] for r in ok) <= led.spent + 1e-9


async def test_parallel_25_within_rate_limits(make_planner):
    models = {"m1": fake_model("m1", rpm=200, latency_ms=30)}
    sel = {s: StepChoice(model="m1") for s in ("analyze", "draft", "verify")}
    p = make_planner(models, sel)
    async with client(p) as c:
        rs = await asyncio.gather(*[c.post("/v1/plan", json={"scenario": SCENARIO}) for _ in range(25)])
    assert all(r.status_code == 200 for r in rs)
    reqs, _ = p.gateway.limiters["m1"].in_window()
    assert reqs <= 200
    total = sum(r.json()["usage"]["cost_usd"] for r in rs)
    assert total == pytest.approx(p.global_ledger.spent)


async def test_sse_stream(make_planner):
    async with client(make_planner()) as c:
        r = await c.post("/v1/plan/stream", json={"scenario": SCENARIO})
    events = [l.split(": ", 1)[1] for l in r.text.splitlines() if l.startswith("event: ")]
    assert events[:4] == ["analyze", "retrieve", "draft", "verify"] and events[-1] == "result"


async def test_auth(make_planner, monkeypatch):
    monkeypatch.setenv("SERVICE_API_KEYS", "k1")
    async with client(make_planner()) as c:
        assert (await c.post("/v1/plan", json={"scenario": SCENARIO})).status_code == 401
        r = await c.post("/v1/plan", json={"scenario": SCENARIO}, headers={"X-API-Key": "k1"})
        assert r.status_code == 200


async def test_frontend_and_documents(make_planner):
    async with client(make_planner()) as c:
        home = await c.get("/")
        assert home.status_code == 200 and "Compliance Planner" in home.text
        assert (await c.get("/static/app.js")).status_code == 200
        doc = await c.get("/v1/documents/11_NSE_2026-04-30_Trading-Software-Circular.pdf")
        assert doc.status_code == 200 and doc.headers["content-type"] == "application/pdf"
        assert (await c.get("/v1/documents/..%2F.env")).status_code == 404
        assert (await c.get("/v1/documents/secret.pdf")).status_code == 404


async def test_repeated_scenario_served_from_answer_cache(make_planner):
    p = make_planner()
    p.answer_cache_size = 8
    async with client(p) as c:
        first = (await c.post("/v1/plan", json={"scenario": SCENARIO})).json()
        second = (await c.post("/v1/plan", json={"scenario": "  " + SCENARIO.upper() + " "})).json()
    assert not first["usage"]["cached"] and second["usage"]["cached"]
    assert second["usage"]["cost_usd"] == 0 and second["plan"] == first["plan"]
