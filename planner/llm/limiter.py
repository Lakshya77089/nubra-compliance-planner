"""Per-model rate limiter (requests per minute AND tokens per minute).

A sliding 60-second window, not a token bucket: a bucket that starts full lets through
up to 2x the limit inside one minute, which would break the configured limits.

Tokens are reserved before the call using an upper-bound estimate (prompt + max_tokens)
and corrected to the real usage afterwards.

`RateLimiter` keeps its window in this process (one server process). `RedisRateLimiter`
keeps it in Redis, so several workers/replicas share one window per model; pick with
`make_limiter`.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Callable

from planner import state

WINDOW_S = 60.0


class LimiterTimeout(Exception):
    """Could not get capacity before the deadline; the caller should fall back."""


@dataclass
class Slot:
    at: float
    tokens: int


class RateLimiter:
    def __init__(self, rpm: int, tpm: int, clock: Callable[[], float] = time.monotonic,
                 sleep=asyncio.sleep):
        self.rpm, self.tpm = rpm, tpm
        self._clock, self._sleep = clock, sleep
        self._slots: deque[Slot] = deque()
        self._lock = asyncio.Lock()

    def _prune(self, now: float) -> None:
        while self._slots and now - self._slots[0].at >= WINDOW_S:
            self._slots.popleft()

    def _wait_needed(self, now: float, tokens: int) -> float:
        """Seconds until a request of `tokens` fits, or 0 if it fits now."""
        self._prune(now)
        wait = 0.0
        if len(self._slots) >= self.rpm:
            oldest_needed = self._slots[len(self._slots) - self.rpm]
            wait = max(wait, oldest_needed.at + WINDOW_S - now)
        used = sum(s.tokens for s in self._slots)
        if used + tokens > self.tpm:
            excess = used + tokens - self.tpm
            freed = 0
            for s in self._slots:
                freed += s.tokens
                if freed >= excess:
                    wait = max(wait, s.at + WINDOW_S - now)
                    break
        return wait

    async def acquire(self, tokens: int, max_wait_s: float) -> Slot:
        tokens = min(tokens, self.tpm)  # a single call larger than TPM can still run alone
        deadline = self._clock() + max_wait_s
        while True:
            async with self._lock:
                now = self._clock()
                wait = self._wait_needed(now, tokens)
                if wait <= 0:
                    slot = Slot(at=now, tokens=tokens)
                    self._slots.append(slot)
                    return slot
            if now + wait > deadline:
                raise LimiterTimeout(f"no capacity within {max_wait_s:.0f}s")
            await self._sleep(min(wait + 0.01, max(0.01, deadline - now)))

    def reconcile(self, slot: Slot, actual_tokens: int) -> None:
        """Replace the estimate with the real token count once the call has finished."""
        slot.tokens = actual_tokens

    async def areconcile(self, slot: Slot, actual_tokens: int) -> None:
        """Same as reconcile; the gateway awaits this so both limiter kinds share one call shape."""
        self.reconcile(slot, actual_tokens)

    def in_window(self) -> tuple[int, int]:
        now = self._clock()
        self._prune(now)
        return len(self._slots), sum(s.tokens for s in self._slots)


@dataclass
class RedisSlot(Slot):
    id: str = ""


# Shared by all scripts: drop entries that left the window from the zset and the hash.
_PRUNE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local window = tonumber(ARGV[1])
local old = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now - window)
for i = 1, #old, 500 do
  redis.call('HDEL', KEYS[2], unpack(old, i, math.min(i + 499, #old)))
end
if #old > 0 then redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window) end
"""

# KEYS: slots zset (id -> admit time, ms), tokens hash (id -> tokens)
# ARGV: window_ms, tokens, rpm, tpm, slot id, key ttl_ms
# Returns {1, admit_time_ms} or {0, wait_ms}; same arithmetic as RateLimiter._wait_needed.
_ACQUIRE = _PRUNE + """
local tokens, rpm, tpm = tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4])
local ids = redis.call('ZRANGE', KEYS[1], 0, -1, 'WITHSCORES')
local n = #ids / 2
local wait = 0
if n >= rpm then
  wait = math.max(wait, tonumber(ids[2 * (n - rpm) + 2]) + window - now)
end
if n > 0 then
  local ks = {}
  for i = 1, n do ks[i] = ids[2 * i - 1] end
  local toks = {}
  local used = 0
  for i = 1, n, 500 do
    local part = redis.call('HMGET', KEYS[2], unpack(ks, i, math.min(i + 499, n)))
    for j = 1, #part do
      local v = tonumber(part[j]) or 0
      toks[i + j - 1] = v
      used = used + v
    end
  end
  if used + tokens > tpm then
    local excess = used + tokens - tpm
    local freed = 0
    for i = 1, n do
      freed = freed + toks[i]
      if freed >= excess then
        wait = math.max(wait, tonumber(ids[2 * i]) + window - now)
        break
      end
    end
  end
end
if wait <= 0 then
  redis.call('ZADD', KEYS[1], now, ARGV[5])
  redis.call('HSET', KEYS[2], ARGV[5], tokens)
  redis.call('PEXPIRE', KEYS[1], ARGV[6])
  redis.call('PEXPIRE', KEYS[2], ARGV[6])
  return {1, tostring(now)}
end
return {0, tostring(wait)}
"""

# ARGV: window_ms, slot id, actual tokens. Only touches a slot still in the window.
_RECONCILE = _PRUNE + """
if redis.call('ZSCORE', KEYS[1], ARGV[2]) then
  redis.call('HSET', KEYS[2], ARGV[2], ARGV[3])
end
return 1
"""

# ARGV: window_ms. Returns {requests, tokens} in the window.
_IN_WINDOW = _PRUNE + """
local used = 0
for _, v in ipairs(redis.call('HVALS', KEYS[2])) do used = used + (tonumber(v) or 0) end
return {redis.call('ZCARD', KEYS[1]), used}
"""


class RedisRateLimiter:
    """The same sliding window as RateLimiter, kept in Redis so every worker/replica
    shares it. Per model: a sorted set of slot ids scored by admit time and a hash of
    slot id -> tokens. One Lua script prunes, computes the wait and admits atomically,
    using Redis server time so replicas on different hosts agree on the clock. Both keys
    expire after two windows of inactivity.

    `client` is an async redis client; without one, state.async_client() is looked up on
    every call (never cached here, so a client is not reused across event loops)."""

    def __init__(self, model_id: str, rpm: int, tpm: int, client=None, sync_client=None,
                 window_s: float = WINDOW_S, clock: Callable[[], float] = time.monotonic,
                 sleep=asyncio.sleep):
        self.model_id, self.rpm, self.tpm = model_id, rpm, tpm
        self._client, self._sync_client = client, sync_client
        self.window_ms = int(window_s * 1000)
        self._clock, self._sleep = clock, sleep
        self.keys = [state.key("rl", model_id, "slots"), state.key("rl", model_id, "tokens")]

    def _aclient(self):
        return self._client if self._client is not None else state.async_client()

    def _sclient(self):
        return self._sync_client if self._sync_client is not None else state.sync_client()

    async def acquire(self, tokens: int, max_wait_s: float) -> Slot:
        tokens = min(tokens, self.tpm)  # a single call larger than TPM can still run alone
        deadline = self._clock() + max_wait_s
        client = self._aclient()
        while True:
            sid = uuid.uuid4().hex
            ok, val = await client.eval(_ACQUIRE, 2, *self.keys, self.window_ms, tokens, self.rpm,
                                        self.tpm, sid, 2 * self.window_ms)
            if int(ok) == 1:
                return RedisSlot(at=float(val) / 1000, tokens=tokens, id=sid)
            wait = float(val) / 1000
            now = self._clock()
            if now + wait > deadline:
                raise LimiterTimeout(f"no capacity within {max_wait_s:.0f}s")
            await self._sleep(min(wait + 0.01, max(0.01, deadline - now)))

    async def areconcile(self, slot: Slot, actual_tokens: int) -> None:
        """Replace the estimate with the real token count once the call has finished."""
        slot.tokens = actual_tokens
        await self._aclient().eval(_RECONCILE, 2, *self.keys, self.window_ms,
                                   getattr(slot, "id", ""), actual_tokens)

    def reconcile(self, slot: Slot, actual_tokens: int) -> None:
        """Blocking variant (one round trip) for sync callers."""
        slot.tokens = actual_tokens
        self._sclient().eval(_RECONCILE, 2, *self.keys, self.window_ms,
                             getattr(slot, "id", ""), actual_tokens)

    def in_window(self) -> tuple[int, int]:
        n, used = self._sclient().eval(_IN_WINDOW, 2, *self.keys, self.window_ms)
        return int(n), int(used)


def make_limiter(model_id: str, rpm: int, tpm: int) -> RateLimiter | RedisRateLimiter:
    """Redis-backed limiter when REDIS_URL is set, else the in-process one."""
    if state.enabled():
        return RedisRateLimiter(model_id, rpm, tpm)
    return RateLimiter(rpm, tpm)
