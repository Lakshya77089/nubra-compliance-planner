"""Sync and async clients.

Retries (exponential backoff with jitter, honouring Retry-After) on: 429, 502, 503, 504,
timeouts and connection errors. Never retried: 401, 402, 422 (retrying cannot help, and a
402 retry could only spend more money).
"""
from __future__ import annotations

import asyncio
import random
import time
from typing import Optional, Union

import httpx

from nubra_client import errors
from nubra_client.models import PlanRequest, PlanResponse

RETRY_STATUS = {429, 502, 503, 504}
DEFAULT_TIMEOUT = 180.0  # a plan runs several model calls


class _Base:
    def __init__(self, base_url: str = "http://localhost:8000", api_key: Optional[str] = None,
                 timeout: float = DEFAULT_TIMEOUT, max_retries: int = 3, backoff_base: float = 1.0,
                 backoff_max: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max

    def _headers(self) -> dict:
        h = {"content-type": "application/json"}
        if self.api_key:
            h["x-api-key"] = self.api_key
        return h

    @staticmethod
    def _body(request: Union[PlanRequest, str], max_cost_usd: Optional[float]) -> dict:
        if isinstance(request, str):
            request = PlanRequest(scenario=request, max_cost_usd=max_cost_usd)
        return request.model_dump(exclude_none=True)

    def _delay(self, attempt: int, retry_after: Optional[float]) -> float:
        d = min(self.backoff_max, self.backoff_base * (2 ** attempt)) * (0.5 + random.random() / 2)
        if retry_after:
            d = max(d, min(retry_after, self.backoff_max))
        return d

    @staticmethod
    def _parse(resp: httpx.Response) -> PlanResponse:
        if resp.status_code == 200:
            return PlanResponse.model_validate(resp.json())
        try:
            body = resp.json()
        except ValueError:
            body = {"error": {"type": "error", "message": resp.text[:300]}}
        ra = resp.headers.get("retry-after")
        raise errors.from_response(resp.status_code, body, float(ra) if ra and ra.replace(".", "").isdigit() else None)


class PlannerClient(_Base):
    """Synchronous client.

    >>> c = PlannerClient("http://localhost:8000")
    >>> plan = c.plan("A broker wants to offer an API for retail algos ...")
    >>> plan.plan[0].citations[0].document
    """

    def __init__(self, *args, http_client: Optional[httpx.Client] = None, **kw):
        super().__init__(*args, **kw)
        self._http = http_client or httpx.Client(timeout=self.timeout)

    def plan(self, request: Union[PlanRequest, str], max_cost_usd: Optional[float] = None) -> PlanResponse:
        body = self._body(request, max_cost_usd)
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http.post(f"{self.base_url}/v1/plan", json=body, headers=self._headers())
                return self._parse(resp)
            except (errors.RateLimitedError, errors.ServerError, errors.TimeoutError) as e:
                if attempt >= self.max_retries or (e.status is not None and e.status not in RETRY_STATUS):
                    raise
                time.sleep(self._delay(attempt, getattr(e, "retry_after", None)))
            except httpx.TimeoutException as e:
                if attempt >= self.max_retries:
                    raise errors.TimeoutError(f"request timed out after {self.timeout}s", type="timeout") from e
                time.sleep(self._delay(attempt, None))
            except httpx.TransportError as e:
                if attempt >= self.max_retries:
                    raise errors.ConnectionError(str(e), type="connection_error") from e
                time.sleep(self._delay(attempt, None))
        raise AssertionError("unreachable")

    def health(self) -> bool:
        return self._http.get(f"{self.base_url}/healthz").status_code == 200

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class AsyncPlannerClient(_Base):
    """Asynchronous client with the same behaviour as PlannerClient."""

    def __init__(self, *args, http_client: Optional[httpx.AsyncClient] = None, **kw):
        super().__init__(*args, **kw)
        self._http = http_client or httpx.AsyncClient(timeout=self.timeout)

    async def plan(self, request: Union[PlanRequest, str], max_cost_usd: Optional[float] = None) -> PlanResponse:
        body = self._body(request, max_cost_usd)
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._http.post(f"{self.base_url}/v1/plan", json=body, headers=self._headers())
                return self._parse(resp)
            except (errors.RateLimitedError, errors.ServerError, errors.TimeoutError) as e:
                if attempt >= self.max_retries or (e.status is not None and e.status not in RETRY_STATUS):
                    raise
                await asyncio.sleep(self._delay(attempt, getattr(e, "retry_after", None)))
            except httpx.TimeoutException as e:
                if attempt >= self.max_retries:
                    raise errors.TimeoutError(f"request timed out after {self.timeout}s", type="timeout") from e
                await asyncio.sleep(self._delay(attempt, None))
            except httpx.TransportError as e:
                if attempt >= self.max_retries:
                    raise errors.ConnectionError(str(e), type="connection_error") from e
                await asyncio.sleep(self._delay(attempt, None))
        raise AssertionError("unreachable")

    async def health(self) -> bool:
        return (await self._http.get(f"{self.base_url}/healthz")).status_code == 200

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()
