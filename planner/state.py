"""Shared state for running several server processes or replicas.

Without REDIS_URL, every component keeps its state in-process (one server process, as in
the default `docker compose up`). With REDIS_URL set, the rate limiters, the total-budget
ledger, API-key benching, the answer cache and the inbound limiter live in Redis, so N
workers/replicas together respect each model's limits and never overspend.

All keys are prefixed with REDIS_PREFIX (default "planner:") so several deployments can
share one Redis.
"""
from __future__ import annotations

import os
from functools import lru_cache

import redis
import redis.asyncio as aioredis


def redis_url() -> str | None:
    return os.environ.get("REDIS_URL") or None


def prefix() -> str:
    return os.environ.get("REDIS_PREFIX", "planner:")


def enabled() -> bool:
    return redis_url() is not None


@lru_cache(maxsize=None)
def sync_client(url: str | None = None) -> redis.Redis:
    """Blocking client, for operations called from sync code (ledger, key pool). Each call
    is one round trip (<1 ms on a local network), small next to an LLM call."""
    return redis.Redis.from_url(url or redis_url(), decode_responses=True,
                                socket_timeout=5, socket_connect_timeout=5)


_async_clients: dict[str, aioredis.Redis] = {}


def async_client(url: str | None = None) -> aioredis.Redis:
    url = url or redis_url()
    c = _async_clients.get(url)
    if c is None:
        c = _async_clients[url] = aioredis.Redis.from_url(url, decode_responses=True,
                                                          socket_timeout=5, socket_connect_timeout=5)
    return c


def key(*parts: str) -> str:
    return prefix() + ":".join(parts)
