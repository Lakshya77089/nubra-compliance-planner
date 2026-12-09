import asyncio

import pytest

from planner.config import FakeBehaviour, Limits, ModelConfig, Price
from planner.llm.errors import BudgetExceeded, RateLimited, UpstreamError
from planner.llm.gateway import Gateway, GatewaySettings, extract_json
from planner.llm.ledger import Ledger, RequestUsage
from planner.llm.limiter import LimiterTimeout, RateLimiter
from planner.llm.providers import set_fake_responder

FAST = GatewaySettings(max_retries=2, backoff_base_s=0.01, backoff_max_s=0.05, limiter_max_wait_s=2)


def fake(id, price=(1.0, 2.0), rpm=1000, tpm=10_000_000, **fb):
    return ModelConfig(id=id, api="fake", model=id, price_per_million_tokens=Price(input=price[0], output=price[1]),
                       limits=Limits(requests_per_minute=rpm, tokens_per_minute=tpm), timeout_s=0.5,
                       fake=FakeBehaviour(latency_ms=5, **fb))


@pytest.fixture(autouse=True)
def responder():
    set_fake_responder(lambda mid, s, u: '{"answer": "%s"}' % mid)


def usage(*budgets):
    return RequestUsage([Ledger(b) for b in budgets] or [Ledger(None)])


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": {"b": 2}} hope it helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_extract_json_strips_reasoning_blocks():
    # Gemma 4 and similar models write their thinking into the answer; braces inside it
    # must not be mistaken for the JSON object.
    text = '<thought>Plan: output {"x": 0} shaped data.</thought>\n{"a": 1}'
    assert extract_json(text) == {"a": 1}
    assert extract_json('<think>\nhmm {draft}\n</think>```json\n{"b": 2}\n```') == {"b": 2}


def test_has_key(monkeypatch):
    m = ModelConfig(id="x", api="openai", model="x", api_key_env="X_TEST_KEY")
    monkeypatch.delenv("X_TEST_KEY", raising=False)
    assert not m.has_key()
    monkeypatch.setenv("X_TEST_KEY", " , ")
    assert not m.has_key()
    monkeypatch.setenv("X_TEST_KEY", "k1,k2")
    assert m.has_key()
    assert ModelConfig(id="local", api="openai", model="llama").has_key()  # no key needed


async def test_reasoning_tokens_are_reserved_against_the_cap():
    # 100 output tokens at $2/M = $0.0002 (+ tiny input). 5,000 extra thinking tokens push
    # the worst case to ~$0.0102, so a $0.005 cap must refuse the call before spending.
    plain = fake("plain")
    thinker = fake("thinker").model_copy(update={"reasoning_tokens": 5000})
    gw = Gateway({"plain": plain, "thinker": thinker}, FAST)
    assert (await gw.run("draft", ["plain"], "s", "u", 100, usage(0.005))).model == "plain"
    with pytest.raises(BudgetExceeded):
        await gw.run("draft", ["thinker"], "s", "u", 100, usage(0.005))


async def test_model_without_key_is_skipped_without_a_call(monkeypatch):
    monkeypatch.delenv("X_TEST_KEY", raising=False)
    nokey = ModelConfig(id="nokey", api="openai", model="m", base_url="http://127.0.0.1:9",
                        api_key_env="X_TEST_KEY")
    gw = Gateway({"nokey": nokey, "b": fake("b")}, FAST)
    u = usage(None)
    r = await gw.run("draft", ["nokey", "b"], "s", "u", 50, u)
    assert r.model == "b"
    assert all(c.model == "b" for c in u.calls)  # no attempt was made on the keyless model
    with pytest.raises(UpstreamError, match="X_TEST_KEY is not set"):
        await gw.run("draft", ["nokey"], "s", "u", 50, usage(None))


async def test_success_records_usage_and_cost():
    gw = Gateway({"a": fake("a")}, FAST)
    u = usage(None)
    r = await gw.run("draft", ["a"], "sys", "user", 100, u)
    assert r.value == {"answer": "a"} and r.model == "a"
    assert u.cost_usd > 0 and u.input_tokens > 0
    assert u.ledgers[0].spent == pytest.approx(u.cost_usd)
    assert u.ledgers[0].reserved == pytest.approx(0)


async def test_fallback_on_persistent_rate_limit():
    gw = Gateway({"a": fake("a", fail_mode="rate_limit", fail_rate=1.0), "b": fake("b")}, FAST)
    u = usage(None)
    r = await gw.run("draft", ["a", "b"], "s", "u", 50, u)
    assert r.model == "b"
    assert u.models_by_step() == [{"step": "draft", "model": "b"}]
    assert sum(1 for c in u.calls if c.model == "a" and not c.ok) == FAST.max_retries + 1


async def test_fallback_on_timeout_and_bad_json():
    gw = Gateway({"t": fake("t", fail_mode="timeout", fail_rate=1.0),
                  "j": fake("j", fail_mode="bad_json", fail_rate=1.0),
                  "ok": fake("ok")}, FAST)
    r = await gw.run("draft", ["t", "j", "ok"], "s", "u", 50, usage(None))
    assert r.model == "ok"


async def test_all_rate_limited_maps_to_429():
    gw = Gateway({"a": fake("a", fail_mode="rate_limit", fail_rate=1.0)}, FAST)
    with pytest.raises(RateLimited):
        await gw.run("draft", ["a"], "s", "u", 50, usage(None))


async def test_all_server_errors_map_to_502():
    gw = Gateway({"a": fake("a", fail_mode="server_error", fail_rate=1.0)}, FAST)
    with pytest.raises(UpstreamError):
        await gw.run("draft", ["a"], "s", "u", 50, usage(None))


async def test_request_cap_blocks_before_spending():
    gw = Gateway({"pricey": fake("pricey", price=(1000.0, 1000.0))}, FAST)
    u = usage(0.001)
    with pytest.raises(BudgetExceeded):
        await gw.run("draft", ["pricey"], "s", "u" * 1000, 1000, u)
    assert u.ledgers[0].spent == 0 and u.calls == []


async def test_budget_falls_back_to_cheaper_model():
    gw = Gateway({"pricey": fake("pricey", price=(1000.0, 1000.0)), "cheap": fake("cheap", price=(0.1, 0.1))}, FAST)
    r = await gw.run("draft", ["pricey", "cheap"], "s", "u", 100, usage(0.01))
    assert r.model == "cheap"


async def test_global_budget_never_overspent_under_parallel_load():
    gw = Gateway({"a": fake("a", price=(10.0, 10.0))}, FAST)
    glob = Ledger(0.02)
    ok = failed = 0

    async def one():
        nonlocal ok, failed
        u = RequestUsage([Ledger(None), glob])
        try:
            await gw.run("draft", ["a"], "s", "u" * 300, 200, u)
            ok += 1
        except BudgetExceeded:
            failed += 1
        return u

    usages = await asyncio.gather(*[one() for _ in range(60)])
    assert glob.spent <= 0.02 + 1e-12
    assert glob.reserved == pytest.approx(0)
    assert ok > 0 and failed > 0
    assert sum(u.cost_usd for u in usages) == pytest.approx(glob.spent)


async def test_limiter_never_exceeds_rpm_in_window():
    clock = [0.0]

    async def fake_sleep(dt):
        clock[0] += dt

    lim = RateLimiter(rpm=5, tpm=10_000, clock=lambda: clock[0], sleep=fake_sleep)
    times = []
    for _ in range(12):
        await lim.acquire(10, max_wait_s=1000)
        times.append(clock[0])
    for t in times:
        assert sum(1 for x in times if t <= x < t + 60) <= 5


async def test_limiter_tpm_and_timeout():
    clock = [0.0]

    async def fake_sleep(dt):
        clock[0] += dt

    lim = RateLimiter(rpm=100, tpm=1000, clock=lambda: clock[0], sleep=fake_sleep)
    await lim.acquire(800, max_wait_s=1)
    with pytest.raises(LimiterTimeout):
        await lim.acquire(300, max_wait_s=5)
    await lim.acquire(300, max_wait_s=120)  # waits for the window to roll
    assert clock[0] >= 60


async def test_parallel_calls_respect_rpm():
    gw = Gateway({"a": fake("a", rpm=10)}, GatewaySettings(limiter_max_wait_s=0.2))
    results = await asyncio.gather(*[gw.run("draft", ["a"], "s", "u", 10, usage(None)) for _ in range(25)],
                                   return_exceptions=True)
    ok = [r for r in results if not isinstance(r, Exception)]
    assert len(ok) == 10  # only 10 fit in the minute; the rest fail cleanly instead of breaking the limit
    assert all(isinstance(r, RateLimited) for r in results if isinstance(r, Exception))


def test_key_pool_rotates_and_benches():
    from planner.llm.errors import ProviderError
    from planner.llm.providers import KeyPool
    pool = KeyPool(["k1", "k2", "k3"])
    assert [pool.next() for _ in range(3)] == ["k1", "k2", "k3"]
    e = pool.report("k1", ProviderError("client", "bad key", retryable=False, status=401))
    assert e.retryable  # another healthy key exists -> retry on it
    assert "k1" not in [pool.next() for _ in range(4)]
    pool.report("k2", ProviderError("rate_limit", "429", retryable=True, retry_after=60, status=429))
    assert {pool.next() for _ in range(3)} == {"k3"}
    single = KeyPool(["only"])
    err = ProviderError("client", "bad", retryable=False, status=401)
    assert single.report("only", err) is err


async def test_key_rotation_over_http():
    import httpx
    import respx
    from planner.config import ModelConfig
    from planner.llm.providers import call_model
    import os
    os.environ["ROT_KEYS"] = "bad,good"
    m = ModelConfig(id="r", api="openai", base_url="https://x.test/v1", api_key_env="ROT_KEYS", model="m")
    ok = {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    with respx.mock:
        respx.post("https://x.test/v1/chat/completions").mock(
            side_effect=lambda req: httpx.Response(401, json={"error": "no"}) if req.headers["authorization"] == "Bearer bad"
            else httpx.Response(200, json=ok))
        gw = Gateway({"r": m}, FAST)
        r = await gw.run("draft", ["r"], "s", "u", 10, usage(None))
    assert r.model == "r"


def test_daily_quota_429_benches_key_until_reset():
    import time as _t
    import httpx
    from planner.llm.errors import ProviderError
    from planner.llm.providers import KeyPool, _raise_for_status
    reset_ms = int((_t.time() + 3600) * 1000)
    resp = httpx.Response(429, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(reset_ms)},
                          text="free-models-per-day")
    try:
        _raise_for_status(resp)
    except ProviderError as e:
        assert 3500 < e.retry_after <= 3600
        pool = KeyPool(["dead", "live"])
        assert pool.report("dead", e).retryable
        assert {pool.next() for _ in range(4)} == {"live"}
