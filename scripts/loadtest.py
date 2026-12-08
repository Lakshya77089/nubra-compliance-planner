"""Parallel load test against a running server, using the client library.

    python scripts/loadtest.py --n 25 --url http://localhost:8000

Works the same against the scaled stack (docker-compose.scale.yml): requests go through
nginx to every replica, and /v1/usage reports the shared Redis ledger, so the cost check
still covers all replicas (provided nothing else is using the deployment meanwhile).

Sends N different scenarios at once (eval scenarios with a numbered suffix, so the answer
cache can't serve them) and reports status codes, latency percentiles, and whether the
sum of per-request costs equals the increase in the server's total-spend ledger.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import httpx
from nubra_client import AsyncPlannerClient, PlannerError

ROOT = Path(__file__).resolve().parent.parent


async def main(n: int, url: str, out: str | None) -> None:
    scenarios = [json.loads(l)["scenario"] for l in open(ROOT / "eval" / "scenarios.jsonl", encoding="utf-8")]
    batch = [f"{scenarios[i % len(scenarios)]} (case {i + 1})" for i in range(n)]
    async with httpx.AsyncClient() as h:
        before = (await h.get(f"{url}/v1/usage")).json()

    results = []

    async def one(i: int, s: str):
        t = time.perf_counter()
        # max_retries=0: measure what the server does under load, not the client's retries
        async with AsyncPlannerClient(url, max_retries=0, timeout=600) as c:
            try:
                r = await c.plan(s)
                results.append({"i": i, "status": 200, "s": time.perf_counter() - t, "cost": r.usage.cost_usd,
                                "models": [m.model for m in r.usage.models]})
            except PlannerError as e:
                results.append({"i": i, "status": e.status or e.type, "s": time.perf_counter() - t,
                                "cost": 0.0, "error": f"{e.type}: {e.message[:160]}"})

    t0 = time.perf_counter()
    await asyncio.gather(*[one(i, s) for i, s in enumerate(batch)])
    wall = time.perf_counter() - t0
    async with httpx.AsyncClient() as h:
        after = (await h.get(f"{url}/v1/usage")).json()

    ok = [r for r in results if r["status"] == 200]
    lat = sorted(r["s"] for r in ok)
    summed = sum(r["cost"] for r in results)
    ledger_delta = after["spent_usd"] - before["spent_usd"]
    report = {
        "requests": n, "wall_s": round(wall, 1),
        "status_counts": dict(Counter(str(r["status"]) for r in results)),
        "p50_s": round(statistics.median(lat), 1) if lat else None,
        "p95_s": round(lat[int(0.95 * (len(lat) - 1))], 1) if lat else None,
        "sum_of_response_costs_usd": round(summed, 6),
        "ledger_increase_usd": round(ledger_delta, 6),
        # failed requests return no usage, but steps that finished before the failure were billed
        "spent_by_failed_requests_usd": round(ledger_delta - summed, 6),
        "costs_match_when_all_succeed": abs(summed - ledger_delta) < 1e-6 if len(ok) == n else None,
        "models_used": dict(Counter(m for r in ok for m in r["models"])),
        "errors": [r["error"] for r in results if "error" in r][:10],
    }
    print(json.dumps(report, indent=2))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"report": report, "results": results}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default="reports/loadtest.json")
    a = ap.parse_args()
    asyncio.run(main(a.n, a.url, a.out))
