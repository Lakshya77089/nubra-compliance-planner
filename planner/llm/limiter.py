"""Per-model rate limiter (requests per minute AND tokens per minute).

A sliding 60-second window, not a token bucket: a bucket that starts full lets through
up to 2x the limit inside one minute, which would break the configured limits.

Tokens are reserved before the call using an upper-bound estimate (prompt + max_tokens)
and corrected to the real usage afterwards.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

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

    def in_window(self) -> tuple[int, int]:
        now = self._clock()
        self._prune(now)
        return len(self._slots), sum(s.tokens for s in self._slots)
