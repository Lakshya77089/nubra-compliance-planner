import httpx
import pytest
import respx

from nubra_client import (AsyncPlannerClient, BudgetExceededError, InvalidRequestError, PlannerClient,
                          PlanRequest, RateLimitedError, ServerError, TimeoutError)

URL = "http://planner.test"
OK = {
    "plan": [{"step": "Whitelist static IP", "why": "rule",
              "citations": [{"document": "11_x.pdf", "page": 46, "quote": "static IP whitelisted"}]}],
    "not_allowed": [{"what": "shared key", "alternative": "unique keys", "citations": []}],
    "open_questions": [{"question": "q", "why_unclear": "w"}],
    "usage": {"cost_usd": 0.01, "input_tokens": 10, "output_tokens": 5, "latency_ms": 100,
              "models": [{"step": "draft", "model": "m"}]},
    "verification": {"citations_checked": 1},
}
SCEN = "A broker wants to offer retail clients API based algo trading."


def err(status, type_, headers=None):
    return httpx.Response(status, json={"error": {"type": type_, "message": "nope"}}, headers=headers or {})


def client(**kw):
    return PlannerClient(URL, backoff_base=0.001, **kw)


@respx.mock
def test_typed_response_and_api_key_header():
    route = respx.post(f"{URL}/v1/plan").mock(return_value=httpx.Response(200, json=OK))
    r = client(api_key="k").plan(SCEN, max_cost_usd=0.05)
    assert r.plan[0].citations[0].page == 46 and r.usage.models[0].model == "m"
    req = route.calls.last.request
    assert req.headers["x-api-key"] == "k"
    assert b'"max_cost_usd":0.05' in req.content


@pytest.mark.parametrize("status,type_,exc", [(402, "budget_exceeded", BudgetExceededError),
                                              (422, "invalid_request", InvalidRequestError)])
@respx.mock
def test_non_retryable_errors(status, type_, exc):
    route = respx.post(f"{URL}/v1/plan").mock(return_value=err(status, type_))
    with pytest.raises(exc) as e:
        client().plan(SCEN)
    assert e.value.type == type_ and route.call_count == 1


@respx.mock
def test_retries_then_succeeds():
    route = respx.post(f"{URL}/v1/plan").mock(side_effect=[err(429, "rate_limited", {"retry-after": "0"}),
                                                           err(503, "overloaded"),
                                                           httpx.Response(200, json=OK)])
    assert client().plan(SCEN).plan
    assert route.call_count == 3


@respx.mock
def test_retries_exhausted_raise_typed_error():
    respx.post(f"{URL}/v1/plan").mock(return_value=err(429, "rate_limited", {"retry-after": "0"}))
    with pytest.raises(RateLimitedError) as e:
        client(max_retries=2).plan(SCEN)
    assert e.value.retry_after == 0


@respx.mock
def test_server_and_timeout_errors():
    respx.post(f"{URL}/v1/plan").mock(return_value=err(502, "upstream_error"))
    with pytest.raises(ServerError):
        client(max_retries=0).plan(SCEN)
    respx.post(f"{URL}/v1/plan").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(TimeoutError):
        client(max_retries=1).plan(SCEN)


def test_request_validation_is_local():
    with pytest.raises(Exception):
        PlanRequest(scenario="short")


@respx.mock
async def test_async_client_parity():
    route = respx.post(f"{URL}/v1/plan").mock(side_effect=[err(504, "timeout"), httpx.Response(200, json=OK)])
    async with AsyncPlannerClient(URL, backoff_base=0.001) as c:
        r = await c.plan(PlanRequest(scenario=SCEN))
    assert r.not_allowed[0].what == "shared key" and route.call_count == 2
    respx.post(f"{URL}/v1/plan").mock(return_value=err(402, "budget_exceeded"))
    async with AsyncPlannerClient(URL) as c:
        with pytest.raises(BudgetExceededError):
            await c.plan(SCEN)
