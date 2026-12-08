"""Multi-process proof that the Redis-backed limiter and budget hold across processes.

Spawns N worker processes against one real Redis:
  1. limiter: each process runs many concurrent acquires on RedisRateLimiter for one
     model. Every admit's Redis server time is recorded; no sliding window may contain
     more than rpm admits across all processes combined.
  2. ledger: each process races reserve/settle/release on RedisLedger with a small
     budget. Final spent must be <= budget and equal the sum of every settle.

    python scripts/limiter_proof.py [redis_url] [--procs 3] [--rpm 20] [--window 5]

Exits 1 if a check fails. Uses a fresh key prefix per run and deletes its keys after.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import random
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def limiter_worker(url: str, prefix: str, rpm: int, window: float, duration: float,
                   concurrency: int) -> list[int]:
    os.environ["REDIS_PREFIX"] = prefix
    import redis.asyncio as aioredis
    from planner.llm.limiter import LimiterTimeout, RedisRateLimiter

    async def run() -> list[int]:
        client = aioredis.Redis.from_url(url, decode_responses=True)
        lim = RedisRateLimiter("proof-model", rpm, 10_000_000, client=client, window_s=window)
        admits: list[int] = []
        stop = time.monotonic() + duration

        async def task():
            while time.monotonic() < stop:
                try:
                    slot = await lim.acquire(100, max_wait_s=max(0.0, stop - time.monotonic()))
                except LimiterTimeout:
                    return
                admits.append(round(slot.at * 1000))

        await asyncio.gather(*[task() for _ in range(concurrency)])
        await client.aclose()
        return admits

    return asyncio.run(run())


def ledger_worker(url: str, prefix: str, budget: float, ops: int, seed: int) -> dict:
    os.environ["REDIS_PREFIX"] = prefix
    import redis
    from planner.llm.errors import BudgetExceeded
    from planner.llm.ledger import RedisLedger

    led = RedisLedger(budget, client=redis.Redis.from_url(url, decode_responses=True))
    rnd = random.Random(seed)
    settled, rejected, peak = [], 0, 0.0
    for _ in range(ops):
        amount = rnd.uniform(0.005, 0.05)
        try:
            r = led.reserve(amount)
        except BudgetExceeded:
            rejected += 1
            continue
        snap = led.snapshot()
        peak = max(peak, snap["spent_usd"] + snap["reserved_usd"])
        if rnd.random() < 0.2:
            led.release(r)
        else:
            actual = amount * rnd.uniform(0.3, 1.0)
            led.settle(r, actual, 100, 50)
            settled.append(actual)
    return {"settled": settled, "rejected": rejected, "peak": peak}


def max_in_window(times_ms: list[int], window_ms: int) -> int:
    """Largest number of admits inside any half-open window [t, t + window)."""
    ts, best, j = sorted(times_ms), 0, 0
    for i, t in enumerate(ts):
        while j < len(ts) and ts[j] < t + window_ms:
            j += 1
        best = max(best, j - i)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default=os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--rpm", type=int, default=20)
    ap.add_argument("--window", type=float, default=5.0, help="limiter window in seconds (60 in production)")
    ap.add_argument("--windows", type=float, default=2.5, help="how many windows the limiter test runs")
    ap.add_argument("--concurrency", type=int, default=20, help="concurrent acquires per process")
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--ops", type=int, default=300, help="reserve attempts per process")
    a = ap.parse_args()

    import redis
    r = redis.Redis.from_url(a.url, decode_responses=True)
    r.ping()
    prefix = f"proof-{uuid.uuid4().hex[:8]}:"
    ctx = mp.get_context("spawn")
    try:
        t0 = time.monotonic()
        with ctx.Pool(a.procs) as pool:
            per_proc = pool.starmap(limiter_worker, [(a.url, prefix, a.rpm, a.window, a.window * a.windows,
                                                      a.concurrency)] * a.procs)
        admits = [t for p in per_proc for t in p]
        worst = max_in_window(admits, int(a.window * 1000))
        limiter = {"processes": a.procs, "rpm": a.rpm, "window_s": a.window,
                   "concurrent_acquires": a.procs * a.concurrency, "admits_total": len(admits),
                   "admits_per_process": [len(p) for p in per_proc],
                   "max_admits_in_any_window": worst, "ok": worst <= a.rpm and len(admits) > a.rpm,
                   "seconds": round(time.monotonic() - t0, 1)}

        t0 = time.monotonic()
        with ctx.Pool(a.procs) as pool:
            res = pool.starmap(ledger_worker, [(a.url, prefix, a.budget, a.ops, i) for i in range(a.procs)])
        os.environ["REDIS_PREFIX"] = prefix
        from planner.llm.ledger import RedisLedger
        snap = RedisLedger(a.budget, client=r).snapshot()
        settled_sum = sum(x for p in res for x in p["settled"])
        n_settled = sum(len(p["settled"]) for p in res)
        peak = max(p["peak"] for p in res)
        ledger = {"processes": a.procs, "budget_usd": a.budget, "spent_usd": snap["spent_usd"],
                  "sum_of_settles_usd": round(settled_sum, 8), "settles": n_settled,
                  "calls_recorded": snap["calls"], "reserved_left_usd": snap["reserved_usd"],
                  "rejected_reserves": sum(p["rejected"] for p in res),
                  "peak_spent_plus_reserved_usd": round(peak, 8),
                  "ok": (snap["spent_usd"] <= a.budget + 1e-9 and peak <= a.budget + 1e-9
                         and abs(snap["spent_usd"] - settled_sum) < 1e-6 and snap["calls"] == n_settled
                         and snap["reserved_usd"] == 0),
                  "seconds": round(time.monotonic() - t0, 1)}
    finally:
        left = list(r.scan_iter(prefix + "*"))
        if left:
            r.delete(*left)

    ok = limiter["ok"] and ledger["ok"]
    print(json.dumps({"ok": ok, "limiter": limiter, "ledger": ledger}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
