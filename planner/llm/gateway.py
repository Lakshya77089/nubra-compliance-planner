"""Model gateway: the only way the pipeline talks to models.

For one step call it walks the step's model chain (primary, then fallbacks). For each
model it:
  1. reserves the worst-case cost in the request ledger and the global ledger,
  2. waits for capacity in that model's RPM/TPM limiter (bounded wait),
  3. calls the provider with a timeout,
  4. retries transient errors with exponential backoff + jitter (honours Retry-After),
  5. parses/validates JSON, with one "repair" retry that shows the model its error,
  6. settles the real cost, or releases the reservation if nothing was billed.
If a model keeps failing, is rate-limited past the wait limit, or can't fit in the
budget, the next model in the chain is tried.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from planner.config import ModelConfig
from planner.llm.errors import (BudgetExceeded, PlannerError, ProviderError, RateLimited,
                                UpstreamError, UpstreamTimeout)
from planner.llm.cache import CachedCall, ResponseCache
from planner.llm.ledger import CallRecord, RequestUsage
from planner.llm.limiter import LimiterTimeout, make_limiter
from planner.llm.providers import call_model, estimate_tokens
from planner.observability import metrics

log = logging.getLogger("planner.gateway")

Validator = Callable[[Any], Any]  # raises ValueError if the parsed output is unusable


@dataclass
class GatewaySettings:
    max_retries: int = 2           # per model, for transient errors
    backoff_base_s: float = 0.5
    backoff_max_s: float = 8.0
    # How long a call queues for a saturated model before falling back. Too short and one
    # step's overflow spills onto (and starves) the next step's primary model.
    limiter_max_wait_s: float = 120.0
    json_repair_retries: int = 1

    @classmethod
    def from_config(cls) -> "GatewaySettings":
        try:
            from planner.config import load_pipeline
            cfg = load_pipeline().get("gateway") or {}
        except (OSError, KeyError):
            cfg = {}
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


@dataclass
class StepResult:
    value: Any          # validated output
    text: str
    model: str


def extract_json(text: str) -> Any:
    """Tolerant JSON extraction: strips reasoning blocks that some models put in the answer
    (<think>, <thought>, <thinking>), code fences, and prose around the outermost object."""
    t = re.sub(r"<(think|thought|thinking)>.*?</\1>", "", text, flags=re.S | re.I).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        return json.loads(t[start:end + 1])
    raise ValueError("no JSON object found in model output")


class Gateway:
    def __init__(self, models: dict[str, ModelConfig], settings: GatewaySettings | None = None,
                 cache: ResponseCache | None = None):
        self.models = models
        self.settings = settings or GatewaySettings.from_config()
        self.cache = cache  # only the optimizer sets this
        self.limiters = {mid: make_limiter(mid, m.limits.requests_per_minute, m.limits.tokens_per_minute)
                         for mid, m in models.items()}

    async def _reconcile(self, model_id: str, slot, tokens: int) -> None:
        """Correct the limiter's token estimate. Best effort: a shared-state (Redis) error
        here must not turn an already billed, successful call into a retry or fallback."""
        try:
            await self.limiters[model_id].areconcile(slot, tokens)
        except Exception as e:  # noqa: BLE001
            log.warning("limiter reconcile failed", extra={"model": model_id, "error": repr(e)[:200]})

    def worst_case_cost(self, m: ModelConfig, prompt: str, max_tokens: int) -> float:
        return m.cost(estimate_tokens(prompt), max_tokens)

    async def run(self, step: str, chain: list[str], system: str, user: str, max_tokens: int,
                  usage: RequestUsage, want_json: bool = True,
                  validate: Validator | None = None) -> StepResult:
        if not chain:
            raise UpstreamError(f"no model configured for step '{step}'")
        errors: list[Exception] = []
        for model_id in chain:
            m = self.models[model_id]
            if not m.has_key():
                # Skip without calling: a keyless request would only come back 401.
                errors.append(ProviderError("client", f"{model_id}: {m.api_key_env} is not set",
                                            retryable=False))
                continue
            try:
                return await self._run_one(step, m, system, user, max_tokens, usage, want_json, validate)
            except BudgetExceeded as e:
                errors.append(e)  # a cheaper fallback may still fit
            except (ProviderError, LimiterTimeout, ValueError) as e:
                errors.append(e)
            if model_id != chain[-1]:
                metrics.fallbacks.labels(step=step, from_model=model_id).inc()
                log.warning("fallback", extra={"step": step, "model": model_id, "error": str(errors[-1])})
        raise _final_error(step, errors)

    async def _run_one(self, step: str, m: ModelConfig, system: str, user: str, max_tokens: int,
                       usage: RequestUsage, want_json: bool, validate: Validator | None) -> StepResult:
        # Thinking models spend output tokens before the answer; give them headroom so the
        # JSON isn't cut off. Reserved like any output, so the cost caps stay exact.
        max_tokens += m.reasoning_tokens
        if m.max_output_tokens:
            max_tokens = min(max_tokens, m.max_output_tokens)
        s = self.settings
        if self.cache is not None:
            key = self.cache.key(step, m.id, system, user, max_tokens)
            hit = self.cache.get(key)
            if hit is not None:
                try:
                    parsed = extract_json(hit.text) if want_json else hit.text
                    value = validate(parsed) if validate else parsed
                    usage.calls.append(CallRecord(step, m.id, hit.input_tokens, hit.output_tokens,
                                                  m.cost(hit.input_tokens, hit.output_tokens), hit.latency_ms,
                                                  ok=True, cached=True))
                    return StepResult(value=value, text=hit.text, model=m.id)
                except (ValueError, TypeError):
                    pass  # stale/invalid entry: call the model again
        repairs_left = s.json_repair_retries
        attempt = 0
        prompt_user = user
        n_calls_before = len(usage.calls)
        while True:
            result = await self._call_once(step, m, system, prompt_user, max_tokens, usage, want_json, attempt)
            if result is None:  # transient failure, retry with backoff
                attempt += 1
                continue
            text, truncated = result
            try:
                parsed = extract_json(text) if want_json else text
                value = validate(parsed) if validate else parsed
                if self.cache is not None:
                    ok_calls = [c for c in usage.calls[n_calls_before:] if c.ok and c.model == m.id]
                    self.cache.put(key, CachedCall(text, sum(c.input_tokens for c in ok_calls),
                                                   sum(c.output_tokens for c in ok_calls),
                                                   sum(c.latency_ms for c in ok_calls)))
                return StepResult(value=value, text=text, model=m.id)
            except (ValueError, TypeError) as e:
                metrics.bad_outputs.labels(step=step, model=m.id).inc()
                if repairs_left <= 0:
                    raise ValueError(f"{m.id} returned unusable output: {e}") from e
                repairs_left -= 1
                prompt_user = (user + "\n\nYour previous answer was rejected: " + str(e)[:400] +
                               "\nReturn ONLY a corrected JSON object that follows the schema.")

    async def _call_once(self, step, m: ModelConfig, system, user, max_tokens, usage: RequestUsage,
                         want_json, attempt) -> str | None:
        """One provider call. Returns (text, truncated), None to signal 'retry', or raises to fall back."""
        s = self.settings
        prompt = system + user
        reservations = usage.reserve(self.worst_case_cost(m, prompt, max_tokens))
        slot = None
        t0 = time.perf_counter()
        try:
            slot = await self.limiters[m.id].acquire(estimate_tokens(prompt) + max_tokens,
                                                     s.limiter_max_wait_s)
            t0 = time.perf_counter()
            comp = await call_model(m, system, user, max_tokens, want_json)
        except LimiterTimeout:
            usage.release(reservations)
            metrics.calls.labels(step=step, model=m.id, outcome="limiter_timeout").inc()
            raise
        except ProviderError as e:
            usage.release(reservations)
            latency = (time.perf_counter() - t0) * 1000
            usage.calls.append(CallRecord(step, m.id, 0, 0, 0.0, latency, ok=False, error=e.kind))
            metrics.calls.labels(step=step, model=m.id, outcome=e.kind).inc()
            if slot is not None:
                await self._reconcile(m.id, slot, 0 if e.kind in ("rate_limit", "client") else slot.tokens)
            if not e.retryable or attempt >= s.max_retries:
                raise
            delay = min(s.backoff_max_s, s.backoff_base_s * (2 ** attempt)) * (0.5 + random.random())
            if e.retry_after:
                delay = max(delay, min(e.retry_after, s.backoff_max_s))
            await asyncio.sleep(delay)
            return None
        except BaseException:
            usage.release(reservations)
            raise
        latency = (time.perf_counter() - t0) * 1000
        cost = m.cost(comp.input_tokens, comp.output_tokens)
        usage.settle(reservations, cost, comp.input_tokens, comp.output_tokens)
        await self._reconcile(m.id, slot, comp.input_tokens + comp.output_tokens)
        usage.calls.append(CallRecord(step, m.id, comp.input_tokens, comp.output_tokens, cost, latency, ok=True))
        metrics.calls.labels(step=step, model=m.id, outcome="ok").inc()
        metrics.cost.labels(model=m.id).inc(cost)
        metrics.tokens.labels(model=m.id, kind="input").inc(comp.input_tokens)
        metrics.tokens.labels(model=m.id, kind="output").inc(comp.output_tokens)
        metrics.latency.labels(step=step, model=m.id).observe(latency / 1000)
        if comp.truncated:
            metrics.calls.labels(step=step, model=m.id, outcome="truncated").inc()
        return comp.text, comp.truncated


def _final_error(step: str, errors: list[Exception]) -> PlannerError:
    """Pick the most informative public error once every model in the chain failed."""
    if errors and all(isinstance(e, BudgetExceeded) for e in errors):
        return errors[0]  # type: ignore[return-value]
    kinds = [getattr(e, "kind", None) for e in errors]
    detail = "; ".join(str(e)[:160] for e in errors)
    if any(isinstance(e, BudgetExceeded) for e in errors):
        return BudgetExceeded(f"step '{step}': {detail}")
    if all(k == "rate_limit" or isinstance(e, LimiterTimeout) for k, e in zip(kinds, errors)):
        return RateLimited(f"step '{step}': all models rate-limited", retry_after=10)
    if all(k == "timeout" for k in kinds):
        return UpstreamTimeout(f"step '{step}': all models timed out")
    return UpstreamError(f"step '{step}': all models failed: {detail}")
