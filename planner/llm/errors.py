"""Error taxonomy. Public errors map 1:1 to an HTTP status and an error.type string."""
from __future__ import annotations


class PlannerError(Exception):
    status = 500
    type = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class BudgetExceeded(PlannerError):
    status = 402
    type = "budget_exceeded"


class RateLimited(PlannerError):
    status = 429
    type = "rate_limited"

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class UpstreamTimeout(PlannerError):
    status = 504
    type = "timeout"


class UpstreamError(PlannerError):
    status = 502
    type = "upstream_error"


class Overloaded(PlannerError):
    status = 503
    type = "overloaded"


class InvalidRequest(PlannerError):
    status = 422
    type = "invalid_request"


class Unauthorized(PlannerError):
    status = 401
    type = "unauthorized"


class ProviderError(Exception):
    """Internal: one failed provider call. kind decides retry/fallback behaviour."""

    def __init__(self, kind: str, message: str, retryable: bool, retry_after: float | None = None,
                 status: int | None = None):
        super().__init__(f"{kind}: {message}")
        self.kind = kind  # rate_limit | server | timeout | client | bad_output
        self.retryable = retryable
        self.retry_after = retry_after
        self.status = status
