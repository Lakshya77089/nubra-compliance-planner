"""Prometheus metrics, exposed at GET /metrics."""
from prometheus_client import Counter, Gauge, Histogram

requests = Counter("planner_requests_total", "Plan requests", ["status"])
request_latency = Histogram("planner_request_seconds", "End-to-end plan latency",
                            buckets=(0.5, 1, 2, 5, 10, 20, 40, 80, 160))
inflight = Gauge("planner_inflight_requests", "Requests being processed")
calls = Counter("planner_model_calls_total", "Model calls by outcome", ["step", "model", "outcome"])
fallbacks = Counter("planner_fallbacks_total", "Fallbacks to the next model", ["step", "from_model"])
bad_outputs = Counter("planner_bad_outputs_total", "Unparseable/invalid model outputs", ["step", "model"])
cost = Counter("planner_cost_usd_total", "Model spend in USD", ["model"])
tokens = Counter("planner_tokens_total", "Tokens used", ["model", "kind"])
latency = Histogram("planner_model_call_seconds", "Model call latency", ["step", "model"],
                    buckets=(0.25, 0.5, 1, 2, 5, 10, 20, 40, 80))
citations_dropped = Counter("planner_citations_dropped_total", "Citations removed by verification", ["reason"])
