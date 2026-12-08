"""Scale-out (REDIS_URL set): several app instances share one (fake) Redis, the way several
workers or replicas share the real one."""
import fakeredis
import httpx
import pytest

import planner.__main__ as cli
from planner import state
from planner.api.main import create_app
from planner.config import StepChoice

SCENARIO = "A stockbroker wants to let its retail clients run their own Python strategies through its trading API."


class Shared:
    """Patches planner.state so every component talks to one in-memory Redis server. The
    async client is created lazily, inside the test's event loop (pytest-asyncio uses a
    fresh loop per test)."""

    def __init__(self):
        self.server = fakeredis.FakeServer()
        self.sync = fakeredis.FakeRedis(server=self.server, decode_responses=True)
        self._async = None
        self.broken = None  # set of (method, key fragment) pairs whose calls fail

    def async_client(self, url=None):
        if self._async is None:
            self._async = fakeredis.FakeAsyncRedis(server=self.server, decode_responses=True)
        if self.broken:
            return Broken(self._async, self.broken)
        return self._async


class Broken:
    """Delegates to the real fake client but fails the named methods when one of their
    arguments contains the key fragment (so only the component under test sees Redis
    errors; "" matches every call)."""

    def __init__(self, inner, rules):
        self._inner, self._rules = inner, rules

    def __getattr__(self, name):
        real = getattr(self._inner, name)
        frags = [f for m, f in self._rules if m == name]
        if not frags:
            return real

        async def maybe_fail(*a, **kw):
            if any(f in str(x) for f in frags for x in (*a, "")):
                raise ConnectionError("redis down")
            return await real(*a, **kw)
        return maybe_fail


@pytest.fixture
def shared(monkeypatch):
    s = Shared()
    monkeypatch.setenv("REDIS_URL", "redis://fake:6379/0")
    monkeypatch.setenv("REDIS_PREFIX", "test:")
    monkeypatch.setattr(state, "sync_client", lambda url=None: s.sync)
    monkeypatch.setattr(state, "async_client", s.async_client)
    return s


def client(planner):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(planner)), base_url="http://t")


def cached_planner(make_planner, **kw):
    p = make_planner(**kw)
    p.answer_cache_size = 8  # the API turns the cache on (ANSWER_CACHE_SIZE)
    return p


async def test_answer_cache_shared_between_instances(shared, make_planner):
    p1, p2 = cached_planner(make_planner), cached_planner(make_planner)
    async with client(p1) as c1, client(p2) as c2:
        first = (await c1.post("/v1/plan", json={"scenario": SCENARIO})).json()
        second = (await c2.post("/v1/plan", json={"scenario": "  " + SCENARIO.upper()})).json()
    assert not first["usage"]["cached"] and first["usage"]["cost_usd"] > 0
    assert second["usage"]["cached"] and second["usage"]["cost_usd"] == 0
    assert second["usage"]["input_tokens"] == 0 and second["plan"] == first["plan"]
    assert p2.global_ledger.spent == 0  # the second instance made no model calls
    keys = [k async for k in shared.async_client().scan_iter("test:answer:*")]
    assert len(keys) == 1 and 0 < await shared.async_client().ttl(keys[0]) <= 86400


async def test_different_model_selection_misses(shared, make_planner):
    p1 = cached_planner(make_planner)
    sel = {s: StepChoice(model="m2", fallbacks=["m1"]) for s in ("analyze", "draft", "verify")}
    p2 = cached_planner(make_planner, selected=sel)
    async with client(p1) as c1, client(p2) as c2:
        await c1.post("/v1/plan", json={"scenario": SCENARIO})
        other = (await c2.post("/v1/plan", json={"scenario": SCENARIO})).json()
    assert not other["usage"]["cached"] and other["usage"]["cost_usd"] > 0


async def test_redis_error_never_fails_request(shared, make_planner, monkeypatch):
    # every answer-cache and inbound-limiter call fails (model rate limiters keep working)
    shared.broken = {("get", ":answer:"), ("set", ":answer:"), ("eval", ":inbound:")}
    monkeypatch.setenv("INBOUND_RPM_PER_KEY", "1")
    p = cached_planner(make_planner)
    async with client(p) as c:
        r1 = await c.post("/v1/plan", json={"scenario": SCENARIO})
        r2 = await c.post("/v1/plan", json={"scenario": SCENARIO})
    assert r1.status_code == 200 and r2.status_code == 200  # limiter fails open
    assert r2.json()["usage"]["cached"]  # the in-process front cache still works


async def test_inbound_limit_shared_between_instances(shared, make_planner, monkeypatch):
    monkeypatch.setenv("INBOUND_RPM_PER_KEY", "3")
    p = cached_planner(make_planner)
    hdr = {"X-API-Key": "caller-a"}
    async with client(p) as c1, client(p) as c2:
        codes = [(await c.post("/v1/plan", json={"scenario": SCENARIO}, headers=hdr)).status_code
                 for c in (c1, c2, c1)]
        over = await c2.post("/v1/plan", json={"scenario": SCENARIO}, headers=hdr)
        other = await c2.post("/v1/plan", json={"scenario": SCENARIO}, headers={"X-API-Key": "caller-b"})
    assert codes == [200, 200, 200]
    assert over.status_code == 429 and over.json()["error"]["type"] == "rate_limited"
    assert int(over.headers["Retry-After"]) >= 1
    assert other.status_code == 200
    keys = [k async for k in shared.async_client().scan_iter("test:inbound:*")]
    assert keys and not any("caller-a" in k for k in keys)  # API keys are hashed


async def test_healthz_reports_redis(shared, make_planner):
    async with client(make_planner()) as c:
        ok = await c.get("/healthz")
        shared.broken = {("ping", "")}
        down = await c.get("/healthz")
    assert ok.status_code == 200 and ok.json() == {"status": "ok", "redis": "ok"}
    assert down.status_code == 503 and down.json()["redis"].startswith("error")


async def test_healthz_without_redis(make_planner, monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    async with client(make_planner()) as c:
        assert (await c.get("/healthz")).json() == {"status": "ok"}


@pytest.fixture
def no_uvicorn(monkeypatch):
    import uvicorn
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **kw: None)
    return calls


@pytest.mark.parametrize("argv,env", [(["serve", "--workers", "2"], None), (["serve"], "3")])
def test_serve_refuses_workers_without_redis(no_uvicorn, monkeypatch, argv, env):
    monkeypatch.delenv("REDIS_URL", raising=False)
    if env:
        monkeypatch.setenv("WORKERS", env)
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert "REDIS_URL" in str(e.value.code) and not no_uvicorn


def test_serve_workers(no_uvicorn, monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("WORKERS", raising=False)
    cli.main(["serve"])
    assert no_uvicorn[-1]["workers"] == 1
    monkeypatch.setenv("REDIS_URL", "redis://fake:6379/0")
    cli.main(["serve", "--workers", "4"])
    assert no_uvicorn[-1]["workers"] == 4
