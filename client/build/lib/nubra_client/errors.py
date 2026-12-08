"""Typed exceptions. Every API error maps to one class; `type` and `status` are kept."""
from __future__ import annotations

from typing import Optional


class PlannerError(Exception):
    """Base class for all client errors."""

    def __init__(self, message: str, *, type: str = "error", status: Optional[int] = None):
        super().__init__(message)
        self.message = message
        self.type = type
        self.status = status


class InvalidRequestError(PlannerError):
    """422: the request was rejected (e.g. scenario too short). Not retried."""


class AuthenticationError(PlannerError):
    """401: missing or wrong API key. Not retried."""


class BudgetExceededError(PlannerError):
    """402: the per-request cap or the server's total budget would be exceeded. Not retried."""


class RateLimitedError(PlannerError):
    """429: retried automatically; raised once retries are used up."""

    def __init__(self, message: str, *, retry_after: Optional[float] = None, **kw):
        super().__init__(message, **kw)
        self.retry_after = retry_after


class TimeoutError(PlannerError):  # noqa: A001 - deliberate, namespaced in nubra_client
    """504 from the server, or the client's own timeout."""


class ServerError(PlannerError):
    """5xx (502 upstream model failure, 503 overloaded, 500 internal)."""


class ConnectionError(PlannerError):  # noqa: A001
    """Could not reach the server."""


_BY_STATUS = {401: AuthenticationError, 402: BudgetExceededError, 422: InvalidRequestError,
              429: RateLimitedError, 504: TimeoutError}


def from_response(status: int, body: dict, retry_after: Optional[float]) -> PlannerError:
    err = (body or {}).get("error") or {}
    msg = err.get("message") or f"HTTP {status}"
    typ = err.get("type") or "error"
    cls = _BY_STATUS.get(status) or (ServerError if status >= 500 else PlannerError)
    if cls is RateLimitedError:
        return RateLimitedError(msg, retry_after=retry_after, type=typ, status=status)
    return cls(msg, type=typ, status=status)
