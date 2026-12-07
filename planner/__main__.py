"""CLI:  python -m planner {ingest|serve|plan|eval|optimize} ..."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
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
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def cmd_ingest(_):
    from planner.retrieval.index import build_index
    print(json.dumps(build_index(), indent=2))


def cmd_serve(a):
    import uvicorn
    # one worker: rate limiters and the budget ledger live in this process
    uvicorn.run("planner.api.main:app_factory", factory=True, host=a.host, port=a.port, workers=1)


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
