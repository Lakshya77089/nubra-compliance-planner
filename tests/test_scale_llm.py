"""Shared state in Redis (REDIS_URL set): limiters, total budget and key benching are
respected across several replicas. Each replica is simulated by its own client on one
shared fakeredis server."""
from __future__ import annotations

import asyncio
import random
import threading

import fakeredis
import pytest

from planner import state
from planner.llm.errors import BudgetExceeded, ProviderError
from planner.llm.ledger import Ledger, RedisLedger, make_total_ledger
from planner.llm.limiter import (LimiterTimeout, RateLimiter, RedisRateLimiter, make_limiter)
from planner.llm.providers import KeyPool


@pytest.fixture
def server():
    return fakeredis.FakeServer()


def aclient(server):
    return fakeredis.FakeAsyncRedis(server=server, decode_responses=True)


def sclient(server):
    return fakeredis.FakeStrictRedis(server=server, decode_responses=True)


def rlimiter(server, rpm, tpm, model="m1", **kw):
    return RedisRateLimiter(model, rpm, tpm, client=aclient(server), sync_client=sclient(server), **kw)


def test_factories_without_redis(monkeypatch, tmp_path):
    monkeypatch.delenv("REDIS_URL", raising=False)
    assert type(make_limiter("m1", 10, 100)) is RateLimiter
    led = make_total_ledger(1.0, tmp_path / "s.json")
    assert type(led) is Ledger and led._state_file == tmp_path / "s.json"


def test_factories_with_redis(monkeypatch, tmp_path):
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6399/0")  # never contacted here
    lim = make_limiter("gpt-x", 10, 100)
    assert isinstance(lim, RedisRateLimiter) and all("gpt-x" in k for k in lim.keys)
    assert isinstance(make_total_ledger(1.0, tmp_path / "s.json"), RedisLedger)


def test_two_replicas_share_rpm_and_tpm(server):
    async def go():
        a, b = rlimiter(server, rpm=5, tpm=1000), rlimiter(server, rpm=5, tpm=1000)
        results = await asyncio.gather(*[(a if i % 2 else b).acquire(100, max_wait_s=0)
                                         for i in range(12)], return_exceptions=True)
        admitted = [r for r in results if not isinstance(r, Exception)]
        assert len(admitted) == 5
        assert all(isinstance(r, LimiterTimeout) for r in results if isinstance(r, Exception))
        assert a.in_window() == b.in_window() == (5, 500)

        c, d = rlimiter(server, rpm=100, tpm=1000, model="m2"), rlimiter(server, rpm=100, tpm=1000, model="m2")
        results = await asyncio.gather(*[(c if i % 2 else d).acquire(300, max_wait_s=0)
                                         for i in range(8)], return_exceptions=True)
        assert sum(not isinstance(r, Exception) for r in results) == 3  # 900 <= 1000 tokens
        assert c.in_window() == (3, 900)
    asyncio.run(go())


def test_oversized_call_runs_alone_and_timeout(server):
    async def go():
        lim = rlimiter(server, rpm=10, tpm=1000)
        s = await lim.acquire(5000, max_wait_s=0)  # capped at tpm: may run alone
        assert s.tokens == 1000
        with pytest.raises(LimiterTimeout):
            await lim.acquire(1, max_wait_s=5)  # would need ~60 s
    asyncio.run(go())


def test_waits_for_window_then_admits(server):
    async def go():
        lim = rlimiter(server, rpm=2, tpm=10_000, window_s=0.3)
        for _ in range(2):
            await lim.acquire(10, max_wait_s=0)
        with pytest.raises(LimiterTimeout):
            await lim.acquire(10, max_wait_s=0.05)
        await lim.acquire(10, max_wait_s=2)  # sleeps until the oldest slot leaves the window
        assert lim.in_window()[0] <= 2
    asyncio.run(go())


def test_reconcile_lowers_usage(server):
    async def go():
        a, b = rlimiter(server, rpm=10, tpm=1000), rlimiter(server, rpm=10, tpm=1000)
        slot = await a.acquire(900, max_wait_s=0)
        with pytest.raises(LimiterTimeout):
            await b.acquire(500, max_wait_s=0)
        await a.areconcile(slot, 200)
        assert b.in_window() == (1, 200)
        await b.acquire(500, max_wait_s=0)
        a.reconcile(slot, 100)  # sync variant
        assert a.in_window() == (2, 600)
    asyncio.run(go())


def test_limiter_keys_expire(server):
    async def go():
        lim = rlimiter(server, rpm=10, tpm=1000, model="exp-model")
        await lim.acquire(10, max_wait_s=0)
        r = sclient(server)
        for k in lim.keys:
            assert "exp-model" in k and 0 < r.pttl(k) <= 120_000
        short = rlimiter(server, rpm=10, tpm=1000, model="short", window_s=0.05)
        await short.acquire(10, max_wait_s=0)
        await asyncio.sleep(0.15)
        assert not any(r.exists(k) for k in short.keys)
    asyncio.run(go())


def test_redis_ledger_concurrent_replicas_never_overspend(server):
    budget = 1.0
    replicas = [RedisLedger(budget, client=sclient(server)) for _ in range(3)]
    settled: list[float] = []
    lock = threading.Lock()
    rnd = random.Random(7)
    plan = [[(rnd.uniform(0.01, 0.1), rnd.random()) for _ in range(40)] for _ in range(6)]
    peak = [0.0]

    def worker(i):
        led = replicas[i % 3]
        for amount, frac in plan[i]:
            try:
                r = led.reserve(amount)
            except BudgetExceeded:
                continue
            snap = led.snapshot()
            with lock:
                peak[0] = max(peak[0], snap["spent_usd"] + snap["reserved_usd"])
            if frac < 0.2:
                led.release(r)
            else:
                actual = amount * frac
                led.settle(r, actual, 10, 5)
                with lock:
                    settled.append(actual)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    snap = replicas[0].snapshot()
    assert peak[0] <= budget + 1e-9
    assert snap["spent_usd"] <= budget + 1e-9 and snap["reserved_usd"] == pytest.approx(0)
    assert snap["spent_usd"] == pytest.approx(sum(settled))
    assert snap["calls"] == len(settled) and snap["input_tokens"] == 10 * len(settled)
    assert replicas[1].spent == pytest.approx(sum(settled))


def test_redis_ledger_budget_exceeded_and_expiry(server):
    a = RedisLedger(0.10, client=sclient(server), reservation_ttl_s=0.1)
    b = RedisLedger(0.10, client=sclient(server), reservation_ttl_s=0.1)
    r = a.reserve(0.08)
    with pytest.raises(BudgetExceeded, match=r"total budget of \$0.1000 would be exceeded"):
        b.reserve(0.05)
    assert b.remaining() == pytest.approx(0.02)
    import time
    time.sleep(0.15)  # a's replica "crashed": its reservation expires
    assert b.reserved == pytest.approx(0)
    r2 = b.reserve(0.05)
    a.settle(r, 0.03)  # settling after expiry still counts the spend
    assert a.spent == pytest.approx(0.03) and a.reserved == pytest.approx(0.05)
    b.release(r2)
    assert b.snapshot()["reserved_usd"] == 0 and b.snapshot()["calls"] == 1


def test_redis_ledger_unlimited(server):
    led = RedisLedger(None, client=sclient(server))
    r = led.reserve(1e6)
    led.settle(r, 5.0)
    assert led.remaining() == float("inf") and led.spent == 5.0


def test_key_bench_shared_across_pools(server):
    keys = ["sk-secret-aaa", "sk-secret-bbb"]
    p1, p2 = KeyPool(keys, redis_client=sclient(server)), KeyPool(keys, redis_client=sclient(server))
    err = p1.report("sk-secret-aaa", ProviderError("rate_limit", "429", retryable=True,
                                                   retry_after=20.0, status=429))
    assert err.retryable
    assert {p2.next() for _ in range(4)} == {"sk-secret-bbb"}  # p2 never benched it locally
    assert not p2.healthy_others("sk-secret-bbb")
    names = sclient(server).keys("*")
    assert names and not any("sk-secret" in n for n in names)
    assert 0 < sclient(server).pttl(names[0]) <= 20_000


def test_key_pool_redis_errors_fall_back_to_local():
    class Broken:
        def mget(self, *a, **k):
            raise ConnectionError("down")

        def set(self, *a, **k):
            raise ConnectionError("down")

    pool = KeyPool(["k1", "k2"], redis_client=Broken())
    pool.report("k1", ProviderError("rate_limit", "429", retryable=True, retry_after=30.0, status=429))
    assert {pool.next() for _ in range(3)} == {"k2"}


def test_key_pool_unshared_without_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    assert not KeyPool(["a", "b"])._shared()
    assert state.enabled() is False
