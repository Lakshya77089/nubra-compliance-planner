"""CLI:  python -m planner {ingest|serve|plan|eval|optimize} ..."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys

from planner.registry import ROOT


def load_dotenv(path=ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines); real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if v[:1] in ('"', "'"):
            v = v[1:].split(v[0], 1)[0]  # quoted value: taken as is, up to the closing quote
        else:
            v = re.split(r"(?:^|\s+)#", v, maxsplit=1)[0].strip()  # drop an inline comment, as Docker Compose does
        os.environ.setdefault(k.strip(), v)


def cmd_ingest(_):
    from planner.config import load_pipeline
    from planner.retrieval.index import build_index, reranker
    print(json.dumps(build_index(), indent=2))
    # download the reranker now too, so a Docker image built with ingest starts offline
    reranker(load_pipeline()["retrieval"]["reranker_model"])


def cmd_serve(a):
    from planner import state
    workers = a.workers if a.workers is not None else int(os.environ.get("WORKERS", "1") or 1)
    if workers < 1:
        sys.exit("serve: --workers/WORKERS must be at least 1")
    if workers > 1 and not state.enabled():
        # Without Redis the rate limiters, the total-budget ledger, key benching, the answer
        # cache and the inbound limit live in each process: N workers would each allow the
        # full provider rate and each spend up to TOTAL_BUDGET_USD.
        sys.exit(f"serve: {workers} workers need shared state, but REDIS_URL is not set. Without it "
                 "every worker keeps its own rate limiters and budget ledger, so the model rate "
                 "limits and TOTAL_BUDGET_USD would be multiplied by the number of workers. Set "
                 "REDIS_URL (see docker-compose.scale.yml) or run with --workers 1.")
    import uvicorn
    # Each worker is a separate process that loads its own embedding + reranker models
    # (a few hundred MB of RAM per worker).
    uvicorn.run("planner.api.main:app_factory", factory=True, host=a.host, port=a.port, workers=workers)


def cmd_plan(a):
    from planner.api.main import build_planner
    planner = build_planner()
    r = asyncio.run(planner.plan(a.scenario, a.max_cost))
    print(json.dumps(r.response.model_dump(), indent=2, ensure_ascii=False))


def cmd_eval(a):
    from planner.evaluation.runner import main as run_eval
    run_eval(a)


def cmd_optimize(a):
    from planner.optimize.search import main as run_opt
    run_opt(a)


def main(argv=None):
    load_dotenv()
    p = argparse.ArgumentParser(prog="planner")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="validate, parse, chunk and index the documents").set_defaults(fn=cmd_ingest)
    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--workers", type=int, default=None,
                   help="worker processes (default: WORKERS env or 1); >1 requires REDIS_URL")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("plan", help="answer one scenario from the command line")
    s.add_argument("scenario")
    s.add_argument("--max-cost", type=float, default=None)
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("eval", help="run the evaluation set with the selected models")
    s.add_argument("--eval", default="eval/scenarios.jsonl")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--out", default="reports/eval")
    s.add_argument("--concurrency", type=int, default=4)
    s.add_argument("--repeats", type=int, default=1, help="run every scenario N times; report means with 95%% intervals")
    s.add_argument("--no-judge", action="store_true", help="keyword scoring only, even if a judge model is configured")
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("optimize", help="search model combinations; write selected.yaml + optimize.csv")
    s.add_argument("--eval", default="eval/scenarios.jsonl")
    s.add_argument("--min-quality", type=float, default=0.8)
    s.add_argument("--budget-usd", type=float, default=5.0)
    s.add_argument("--concurrency", type=int, default=4)
    s.set_defaults(fn=cmd_optimize)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
