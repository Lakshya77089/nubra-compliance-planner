"""Provider adapters: OpenAI-compatible Chat Completions, Anthropic Messages, and a fake
provider for tests. Plain httpx, no vendor SDKs, so retries and timeouts are ours."""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Callable

import httpx

from planner.config import ModelConfig
from planner.llm.errors import ProviderError


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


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
        raise ProviderError("rate_limit", body, retryable=True, retry_after=retry_after)
    if resp.status_code in (408, 409, 500, 502, 503, 504, 529):
        raise ProviderError("server", f"HTTP {resp.status_code}: {body}", retryable=True)
    # 400/401/403/404/422: our request or key is wrong for this model; retrying won't help,
    # but another model in the fallback chain may work.
    raise ProviderError("client", f"HTTP {resp.status_code}: {body}", retryable=False)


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
    headers = {"Authorization": f"Bearer {m.api_key()}"} if m.api_key() else {}
    resp = await http_client().post(m.base_url.rstrip("/") + "/chat/completions", json=body,
                                    headers=headers, timeout=m.timeout_s)
    _raise_for_status(resp)
    data = resp.json()
    if "error" in data and not data.get("choices"):
        raise ProviderError("server", str(data["error"])[:300], retryable=True)
    try:
        text = data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError) as e:
        raise ProviderError("bad_output", f"unexpected response shape: {e}", retryable=True)
    usage = data.get("usage") or {}
    return Completion(
        text=text,
        input_tokens=int(usage.get("prompt_tokens") or estimate_tokens(system + user)),
        output_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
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
    headers = {"x-api-key": m.api_key(), "anthropic-version": "2023-06-01"}
    base = (m.base_url or "https://api.anthropic.com/v1").rstrip("/")
    resp = await http_client().post(base + "/messages", json=body, headers=headers, timeout=m.timeout_s)
    _raise_for_status(resp)
    data = resp.json()
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    usage = data.get("usage") or {}
    return Completion(
        text=text,
        input_tokens=int(usage.get("input_tokens") or estimate_tokens(system + user)),
        output_tokens=int(usage.get("output_tokens") or estimate_tokens(text)),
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
