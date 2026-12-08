"""Cost accounting that never overspends, even with many requests in parallel.

Every model call first *reserves* its worst-case cost:
    estimated_input_tokens * input_price + max_tokens * output_price
(max_tokens is always sent to the provider, so output can't exceed it). The reservation
is checked against the request cap and the global budget under one lock. After the
call, the reservation is replaced by the real cost.

So at any moment: spent + reserved <= budget, and the sum of per-request costs equals
the global total.

`Ledger` lives in this process. With REDIS_URL set, the total budget is a `RedisLedger`
shared by every worker/replica (per-request caps stay in-process); see `make_total_ledger`.
"""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from planner import state
from planner.llm.errors import BudgetExceeded

EPS = 1e-12


@dataclass
class Reservation:
    amount: float
    settled: bool = False


class Ledger:
    """A budget with reserve/settle semantics. Used for the global budget, for each
    request's cap, and for the optimizer's search budget."""

    def __init__(self, budget_usd: float | None, name: str = "budget",
                 state_file: Path | None = None):
        self.budget = budget_usd  # None = unlimited
        self.name = name
        self.spent = 0.0
        self.reserved = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self._lock = threading.Lock()  # sync lock: critical sections never await
        self._state_file = state_file
        if state_file and state_file.exists():
            data = json.loads(state_file.read_text())
            self.spent = float(data.get("spent_usd", 0.0))
            self.input_tokens = int(data.get("input_tokens", 0))
            self.output_tokens = int(data.get("output_tokens", 0))
            self.calls = int(data.get("calls", 0))

    def remaining(self) -> float:
        if self.budget is None:
            return float("inf")
        return self.budget - self.spent - self.reserved

    def reserve(self, amount: float) -> Reservation:
        with self._lock:
            if self.budget is not None and self.spent + self.reserved + amount > self.budget + EPS:
                raise BudgetExceeded(
                    f"{self.name} of ${self.budget:.4f} would be exceeded: "
                    f"spent ${self.spent:.4f}, reserved ${self.reserved:.4f}, "
                    f"this call needs up to ${amount:.4f}")
            self.reserved += amount
            return Reservation(amount)

    def settle(self, r: Reservation, actual: float, input_tokens: int = 0, output_tokens: int = 0) -> None:
        with self._lock:
            if r.settled:
                return
            r.settled = True
            self.reserved -= r.amount
            self.spent += actual
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.calls += 1
            self._persist()

    def release(self, r: Reservation) -> None:
        """Call failed before using any tokens we can bill."""
        with self._lock:
            if not r.settled:
                r.settled = True
                self.reserved -= r.amount

    def _persist(self) -> None:
        if not self._state_file:
            return
        tmp = self._state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"spent_usd": self.spent, "input_tokens": self.input_tokens,
                                   "output_tokens": self.output_tokens, "calls": self.calls}))
        tmp.replace(self._state_file)

    def snapshot(self) -> dict:
        with self._lock:
            return {"budget_usd": self.budget, "spent_usd": round(self.spent, 8),
                    "reserved_usd": round(self.reserved, 8), "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens, "calls": self.calls}


@dataclass
class RedisReservation(Reservation):
    id: str = ""


# KEYS: reservations zset (id -> expiry ms), amounts hash (id -> usd), stats hash.
# Every script starts by dropping expired reservations, so a replica that crashed
# mid-call holds budget for at most the reservation TTL.
_PRUNE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local old = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now)
for i = 1, #old, 500 do
  redis.call('HDEL', KEYS[2], unpack(old, i, math.min(i + 499, #old)))
end
if #old > 0 then redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now) end
local function totals()
  local reserved = 0
  for _, v in ipairs(redis.call('HVALS', KEYS[2])) do reserved = reserved + tonumber(v) end
  return tonumber(redis.call('HGET', KEYS[3], 'spent_usd') or '0'), reserved
end
"""

# ARGV: amount, budget (negative = unlimited), eps, id, ttl_ms.
# Returns {1|0, spent, reserved} (spent/reserved as before this reservation).
_RESERVE = _PRUNE + """
local amount, budget, eps = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
local spent, reserved = totals()
if budget >= 0 and spent + reserved + amount > budget + eps then
  return {0, tostring(spent), tostring(reserved)}
end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[5]), ARGV[4])
redis.call('HSET', KEYS[2], ARGV[4], ARGV[1])
redis.call('PEXPIRE', KEYS[1], ARGV[5])
redis.call('PEXPIRE', KEYS[2], ARGV[5])
return {1, tostring(spent), tostring(reserved)}
"""

# ARGV: id, actual usd, input tokens, output tokens. Adds the spend even if the
# reservation already expired: the money was spent either way.
_SETTLE = _PRUNE + """
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('HDEL', KEYS[2], ARGV[1])
redis.call('HINCRBYFLOAT', KEYS[3], 'spent_usd', ARGV[2])
redis.call('HINCRBY', KEYS[3], 'input_tokens', ARGV[3])
redis.call('HINCRBY', KEYS[3], 'output_tokens', ARGV[4])
redis.call('HINCRBY', KEYS[3], 'calls', 1)
return 1
"""

# ARGV: id
_RELEASE = _PRUNE + """
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('HDEL', KEYS[2], ARGV[1])
return 1
"""

_SNAPSHOT = _PRUNE + """
local spent, reserved = totals()
local s = redis.call('HMGET', KEYS[3], 'input_tokens', 'output_tokens', 'calls')
return {tostring(spent), tostring(reserved), s[1] or '0', s[2] or '0', s[3] or '0'}
"""


class RedisLedger:
    """The total budget, shared by every worker/replica through Redis. Same interface as
    Ledger. Each reservation is stored with an expiry (default 600 s, longer than any call
    including retries) so a crashed replica cannot hold budget forever. Spend and token
    totals persist in Redis (no state file in this mode).

    Methods are sync (Ledger is called from sync code): one round trip each."""

    def __init__(self, budget_usd: float | None, name: str = "total budget", client=None,
                 namespace: str = "total", reservation_ttl_s: float = 600.0):
        self.budget = budget_usd  # None = unlimited
        self.name = name
        self._client = client
        self.ttl_ms = int(reservation_ttl_s * 1000)
        self.keys = [state.key("budget", namespace, "reservations"),
                     state.key("budget", namespace, "amounts"),
                     state.key("budget", namespace, "stats")]

    def _c(self):
        return self._client if self._client is not None else state.sync_client()

    def reserve(self, amount: float) -> RedisReservation:
        rid = uuid.uuid4().hex
        budget = -1.0 if self.budget is None else self.budget
        ok, spent, reserved = self._c().eval(_RESERVE, 3, *self.keys, repr(float(amount)),
                                             repr(float(budget)), repr(EPS), rid, self.ttl_ms)
        if int(ok) != 1:
            raise BudgetExceeded(
                f"{self.name} of ${self.budget:.4f} would be exceeded: "
                f"spent ${float(spent):.4f}, reserved ${float(reserved):.4f}, "
                f"this call needs up to ${amount:.4f}")
        return RedisReservation(amount, id=rid)

    def settle(self, r: Reservation, actual: float, input_tokens: int = 0, output_tokens: int = 0) -> None:
        if r.settled:
            return
        r.settled = True
        self._c().eval(_SETTLE, 3, *self.keys, getattr(r, "id", ""), repr(float(actual)),
                       int(input_tokens), int(output_tokens))

    def release(self, r: Reservation) -> None:
        """Call failed before using any tokens we can bill."""
        if not r.settled:
            r.settled = True
            self._c().eval(_RELEASE, 3, *self.keys, getattr(r, "id", ""))

    def _read(self) -> tuple[float, float, int, int, int]:
        sp, rs, it, ot, n = self._c().eval(_SNAPSHOT, 3, *self.keys)
        return float(sp), float(rs), int(it), int(ot), int(n)

    def remaining(self) -> float:
        if self.budget is None:
            return float("inf")
        spent, reserved, *_ = self._read()
        return self.budget - spent - reserved

    @property
    def spent(self) -> float:
        return self._read()[0]

    @property
    def reserved(self) -> float:
        return self._read()[1]

    @property
    def input_tokens(self) -> int:
        return self._read()[2]

    @property
    def output_tokens(self) -> int:
        return self._read()[3]

    @property
    def calls(self) -> int:
        return self._read()[4]

    def snapshot(self) -> dict:
        spent, reserved, it, ot, n = self._read()
        return {"budget_usd": self.budget, "spent_usd": round(spent, 8),
                "reserved_usd": round(reserved, 8), "input_tokens": it,
                "output_tokens": ot, "calls": n}


def make_total_ledger(budget_usd: float | None, state_file: Path | None) -> Ledger | RedisLedger:
    """The global budget: shared in Redis when REDIS_URL is set, else in-process and
    persisted to `state_file`."""
    if state.enabled():
        return RedisLedger(budget_usd, "total budget")
    return Ledger(budget_usd, "total budget", state_file=state_file)


@dataclass
class CallRecord:
    step: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    ok: bool
    error: str | None = None
    cached: bool = False  # served from the optimizer's cache: reported cost, not billed again


@dataclass
class RequestUsage:
    """Usage of one /v1/plan request. Each request owns one, so parallel requests never
    mix their numbers."""
    ledgers: list  # Ledger | RedisLedger, e.g. [request cap ledger, global ledger]
    calls: list[CallRecord] = field(default_factory=list)

    def reserve(self, amount: float) -> list[Reservation]:
        done: list[tuple[Ledger, Reservation]] = []
        try:
            for led in self.ledgers:
                done.append((led, led.reserve(amount)))
        except BudgetExceeded:
            for led, r in done:
                led.release(r)
            raise
        return [r for _, r in done]

    def settle(self, rs: list[Reservation], actual: float, it: int, ot: int) -> None:
        for led, r in zip(self.ledgers, rs):
            led.settle(r, actual, it, ot)

    def release(self, rs: list[Reservation]) -> None:
        for led, r in zip(self.ledgers, rs):
            led.release(r)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    def models_by_step(self) -> list[dict]:
        """The model that produced each step's accepted output (last successful call)."""
        out: dict[str, str] = {}
        for c in self.calls:
            if c.ok:
                out[c.step] = c.model
        return [{"step": s, "model": m} for s, m in out.items()]


