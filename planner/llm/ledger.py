"""Cost accounting that never overspends, even with many requests in parallel.

Every model call first *reserves* its worst-case cost:
    estimated_input_tokens * input_price + max_tokens * output_price
(max_tokens is always sent to the provider, so output can't exceed it). The reservation
is checked against the request cap and the global budget under one lock. After the
call, the reservation is replaced by the real cost.

So at any moment: spent + reserved <= budget, and the sum of per-request costs equals
the global total.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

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
    ledgers: list[Ledger]  # e.g. [request cap ledger, global ledger]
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


