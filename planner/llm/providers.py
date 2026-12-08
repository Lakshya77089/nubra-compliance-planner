"""Provider adapters: OpenAI-compatible Chat Completions, Anthropic Messages, and a fake
provider for tests. Plain httpx, no vendor SDKs, so retries and timeouts are ours."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import time
from dataclasses import dataclass
from typing import Callable

import httpx

from planner import state
from planner.config import ModelConfig
from planner.llm.errors import ProviderError

log = logging.getLogger("planner.providers")


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    truncated: bool = False  # stopped at max_tokens


def estimate_tokens(text: str) -> int:
    """Deliberately pessimistic (3 chars/token, English averages ~4) so cost and TPM
    reservations are upper bounds."""
    return len(text) // 3 + 16


_client: httpx.AsyncClient | None = None


def http_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))
    return _client


def _raise_for_status(resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    body = resp.text[:300]
    if resp.status_code == 429:
        ra = resp.headers.get("retry-after")
        try:
            retry_after = float(ra) if ra else None
        except ValueError:
            retry_after = None
        # Quota-style limits (e.g. a daily free quota) send remaining=0 and an epoch reset
        # time; bench the key until then instead of retrying it every few seconds.
        reset = resp.headers.get("x-ratelimit-reset")
        if retry_after is None and resp.headers.get("x-ratelimit-remaining") == "0" and reset:
            try:
                reset_s = float(reset) / (1000 if float(reset) > 1e11 else 1)
                retry_after = max(1.0, reset_s - time.time())
            except ValueError:
                pass
        raise ProviderError("rate_limit", body, retryable=True, retry_after=retry_after, status=429)
    if resp.status_code in (408, 409, 500, 502, 503, 504, 529):
        raise ProviderError("server", f"HTTP {resp.status_code}: {body}", retryable=True, status=resp.status_code)
    # 400/401/403/404/422: our request or key is wrong for this model; retrying won't help,
    # but another key (401/402/403) or another model in the fallback chain may work.
    raise ProviderError("client", f"HTTP {resp.status_code}: {body}", retryable=False, status=resp.status_code)


class KeyPool:
    """Several API keys for one provider, given as a comma-separated environment variable.

    Calls rotate across healthy keys (spreads load over per-key quotas). A key that hits
    429 is benched until its Retry-After (default 30 s); a key rejected with 401/402/403 is
    benched for an hour. If another healthy key exists, those errors become retryable so
    the gateway retries on the next key before falling back to another model.

    With REDIS_URL set, benching is shared: report() also sets a Redis key named after a
    short sha256 of the API key (never the key itself) that expires with the bench, and a
    key counts as benched if it is benched here or in Redis. Redis errors are logged and
    the pool carries on with its local state."""

    def __init__(self, keys: list[str], redis_client=None):
        self.keys = keys
        self._i = 0
        self._bench: dict[str, float] = {}
        self._redis = redis_client

    @staticmethod
    def _rkey(key: str) -> str:
        return state.key("keybench", hashlib.sha256(key.encode()).hexdigest()[:16])

    def _shared(self) -> bool:
        return self._redis is not None or state.enabled()

    def _client(self):
        return self._redis if self._redis is not None else state.sync_client()

    def _bench_until(self) -> dict[str, float]:
        """Bench end per key (time.monotonic scale): local, merged with Redis if shared."""
        until = dict(self._bench)
        if not self._shared() or not self.keys:
            return until
        try:
            vals = self._client().mget([self._rkey(k) for k in self.keys])
        except Exception as e:  # never let shared state break a call
            log.warning("key bench lookup in redis failed: %s", e)
            return until
        offset = time.monotonic() - time.time()
        for k, v in zip(self.keys, vals):
            if v is not None:
                until[k] = max(until.get(k, 0), float(v) + offset)
        return until

    def next(self) -> str:
        if not self.keys:
            return ""
        now = time.monotonic()
        bench = self._bench_until()
        for _ in range(len(self.keys)):
            k = self.keys[self._i % len(self.keys)]
            self._i += 1
            if bench.get(k, 0) <= now:
                return k
        # every key benched: use the one that frees up first
        return min(self.keys, key=lambda k: bench.get(k, 0))

    def healthy_others(self, key: str) -> bool:
        now = time.monotonic()
        bench = self._bench_until()
        return any(k != key and bench.get(k, 0) <= now for k in self.keys)

    def _bench_key(self, key: str, seconds: float) -> None:
        self._bench[key] = time.monotonic() + seconds
        if not self._shared():
            return
        try:  # value = wall-clock end of the bench, for "frees up first"
            self._client().set(self._rkey(key), repr(time.time() + seconds),
                               px=max(1, int(seconds * 1000)))
        except Exception as e:
            log.warning("sharing key bench in redis failed: %s", e)

    def report(self, key: str, err: ProviderError) -> ProviderError:
        if not key or len(self.keys) < 2:
            return err
        if err.kind == "rate_limit":
            self._bench_key(key, err.retry_after or 30.0)
        elif err.status in (401, 402, 403):
            self._bench_key(key, 3600)
        else:
            return err
        if self.healthy_others(key):
            return ProviderError(err.kind, f"key rotated after {err.status or err.kind}", retryable=True,
                                 retry_after=0.0, status=err.status)
        return err


_pools: dict[str, KeyPool] = {}


def key_pool(m: ModelConfig) -> KeyPool:
    raw = m.api_key()
    pool = _pools.get(m.api_key_env)
    if pool is None or pool.keys != [k.strip() for k in raw.split(",") if k.strip()]:
        pool = _pools[m.api_key_env] = KeyPool([k.strip() for k in raw.split(",") if k.strip()])
    return pool


async def _openai(m: ModelConfig, system: str, user: str, max_tokens: int, want_json: bool) -> Completion:
    body = {
        "model": m.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
    }
    if m.send_temperature:
        body["temperature"] = 0
    body.update(m.extra_body)
    if want_json and m.json_mode:
        body["response_format"] = {"type": "json_object"}
    pool = key_pool(m)
    key = pool.next()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    resp = await http_client().post(m.base_url.rstrip("/") + "/chat/completions", json=body,
                                    headers=headers, timeout=m.timeout_s)
    try:
        _raise_for_status(resp)
    except ProviderError as e:
        raise pool.report(key, e) from None
    data = resp.json()
    if "error" in data and not data.get("choices"):
        raise ProviderError("server", str(data["error"])[:300], retryable=True)
    try:
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
    except (KeyError, IndexError) as e:
        raise ProviderError("bad_output", f"unexpected response shape: {e}", retryable=True)
    usage = data.get("usage") or {}
    return Completion(
        text=text,
        input_tokens=int(usage.get("prompt_tokens") or estimate_tokens(system + user)),
        output_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
        truncated=choice.get("finish_reason") == "length",
    )


async def _anthropic(m: ModelConfig, system: str, user: str, max_tokens: int, want_json: bool) -> Completion:
    body = {
        "model": m.model,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
    }
    # Current Claude models reject sampling params; thinking blocks are skipped below.
    body.update(m.extra_body)
    pool = key_pool(m)
    key = pool.next()
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    base = (m.base_url or "https://api.anthropic.com/v1").rstrip("/")
    resp = await http_client().post(base + "/messages", json=body, headers=headers, timeout=m.timeout_s)
    try:
        _raise_for_status(resp)
    except ProviderError as e:
        raise pool.report(key, e) from None
    data = resp.json()
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    usage = data.get("usage") or {}
    return Completion(
        text=text,
        input_tokens=int(usage.get("input_tokens") or estimate_tokens(system + user)),
        output_tokens=int(usage.get("output_tokens") or estimate_tokens(text)),
        truncated=data.get("stop_reason") == "max_tokens",
    )


# --- fake provider ---------------------------------------------------------------
# Tests register a responder: (model_id, system, user) -> response text.
FakeResponder = Callable[[str, str, str], str]
_fake_responder: FakeResponder = lambda model_id, system, user: "{}"  # noqa: E731


def set_fake_responder(fn: FakeResponder) -> None:
    global _fake_responder
    _fake_responder = fn


async def _fake(m: ModelConfig, system: str, user: str, max_tokens: int, want_json: bool) -> Completion:
    fb = m.fake
    latency = (fb.latency_ms if fb else 20) / 1000
    if fb and fb.fail_mode != "none" and random.random() < fb.fail_rate:
        if fb.fail_mode == "timeout":
            await asyncio.sleep(m.timeout_s + 0.05)
        await asyncio.sleep(latency)
        if fb.fail_mode == "rate_limit":
            raise ProviderError("rate_limit", "fake 429", retryable=True, retry_after=0.05)
        if fb.fail_mode == "server_error":
            raise ProviderError("server", "fake 500", retryable=True)
        if fb.fail_mode == "bad_json":
            return Completion("this is not json", estimate_tokens(system + user), 5)
    await asyncio.sleep(latency)
    text = _fake_responder(m.id, system, user)
    return Completion(text, estimate_tokens(system + user), min(max_tokens, estimate_tokens(text)))


_ADAPTERS = {"openai": _openai, "anthropic": _anthropic, "fake": _fake}


async def call_model(m: ModelConfig, system: str, user: str, max_tokens: int, want_json: bool) -> Completion:
    try:
        return await asyncio.wait_for(_ADAPTERS[m.api](m, system, user, max_tokens, want_json),
                                      timeout=m.timeout_s)
    except (asyncio.TimeoutError, httpx.TimeoutException) as e:
        raise ProviderError("timeout", f"{m.id} timed out after {m.timeout_s}s", retryable=True) from e
    except httpx.TransportError as e:
        raise ProviderError("server", f"{m.id} transport error: {e}", retryable=True) from e
