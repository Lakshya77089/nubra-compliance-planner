"""Model search: find the cheapest model-per-step combination that meets a quality bar.

Search space: |models| ^ |LLM steps| (plus "off" for optional steps), too many to test.
Strategy, in order:

1. Price is the only strength signal that works for any model list, so models are
   ranked by the estimated cost of each step (price x that step's token profile).
2. Baseline: the most expensive model on every step, scored on a small screening subset.
3. Coordinate descent: for each step, the step with the biggest cost share first, try
   models from cheapest upwards (keeping the other steps fixed) and keep the first one
   whose screening quality >= bar + margin. Each step costs at most |models| evaluations.
4. Successive halving: the cheapest few combos that passed screening are re-scored on a
   larger subset, then the best on the full set. The winner is the cheapest combination
   whose FULL-set quality meets the bar.
5. Provider failures are not quality: an answer lost to a rate limit, timeout or 5xx
   (after retries and fallback) is left out of the quality mean. A trial with more than
   20% of its answers lost that way is "incomplete": it neither passes nor fails, and is
   re-scored if the search needs it again. Unusable output (bad JSON) still counts against
   the model.
6. Money: every call (pipeline and judge) is charged to an optimizer budget ledger, so the
   search stops cleanly before --budget-usd is exceeded. Before each evaluation the
   estimated cost is checked against what is left. Step outputs are cached (SQLite), so
   combinations sharing upstream models do not pay twice.

Outputs: reports/optimize.csv (every combination tried; rewritten after every trial, so an
interrupted run keeps what it measured) and config/selected.yaml. Fallbacks prefer a model
from a different provider, so one provider's outage can't take out a whole chain.
"""
from __future__ import annotations

import asyncio
import csv
import itertools
import json
import math
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from planner.config import CONFIG_DIR, ModelConfig, StepChoice, load_pipeline
from planner.evaluation.runner import EvalSummary, evaluate, load_scenarios
from planner.llm.cache import ResponseCache
from planner.llm.errors import BudgetExceeded
from planner.llm.ledger import Ledger
from planner.pipeline.planner import Planner
from planner.registry import ROOT

OFF = None  # optional step disabled
MARGIN = 0.03
INFRA_MAX = 0.2  # share of answers lost to provider failures above which a trial is incomplete
# Typical tokens per answer for each step (input, output); refined from the baseline run.
DEFAULT_PROFILE = {"analyze": (400, 300), "draft": (5500, 1500), "verify": (1500, 300)}

CSV_FIELDS = ["combo_id", "stage", "n_scenarios", "analyze_model", "draft_model", "verify_model", "quality",
              "accuracy", "key_point_recall", "citation_recall", "category_ok", "hallucination_rate",
              "citation_precision", "cost_per_answer_usd", "est_cost_per_answer_usd", "p50_ms", "p95_ms",
              "errors", "infra_errors", "quality_measured", "meets_bar", "optimizer_spend_usd"]


@dataclass
class Trial:
    combo: dict[str, str | None]
    stage: str
    summary: EvalSummary


@dataclass
class Search:
    planner: Planner
    models: dict[str, ModelConfig]
    steps: list[str]
    optional: set[str]
    scenarios: list[dict]
    min_quality: float
    ledger: Ledger
    concurrency: int = 4
    profile: dict[str, tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_PROFILE))
    trials: list[Trial] = field(default_factory=list)
    seen: dict[tuple, dict[str, EvalSummary]] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    reports_dir: Path | None = None   # if set, optimize.csv and the log are rewritten after every trial

    # ---- cost model -------------------------------------------------------------
    def step_cost(self, step: str, model: str | None) -> float:
        if model is None:
            return 0.0
        tin, tout = self.profile.get(step, (1000, 500))
        return self.models[model].cost(tin, tout)

    def est_cost(self, combo: dict) -> float:
        return sum(self.step_cost(s, m) for s, m in combo.items())

    def ranked(self, step: str) -> list[str | None]:
        """Candidates for a step, cheapest first; config order breaks ties (e.g. all free)."""
        order = {m: i for i, m in enumerate(self.models)}
        cands: list[str | None] = sorted(self.models, key=lambda m: (self.step_cost(step, m), order[m]))
        if step in self.optional:
            cands = [OFF, *cands]
        return cands

    # ---- evaluation -------------------------------------------------------------
    def subset(self, n: int) -> list[dict]:
        """First n scenarios, stratified by category so every type is represented."""
        by_cat: dict[str, list[dict]] = {}
        for s in self.scenarios:
            by_cat.setdefault(s["category"], []).append(s)
        out = []
        for row in itertools.zip_longest(*by_cat.values()):
            out += [s for s in row if s]
        return out[:n]

    async def score(self, combo: dict, n: int, stage: str) -> EvalSummary | None:
        key = tuple(combo[s] for s in self.steps)
        cached = self.seen.setdefault(key, {})
        if n in cached:
            return cached[n]
        subset = self.subset(n)
        need = self.est_cost(combo) * len(subset) * 1.5
        if need > self.ledger.remaining():
            self.log.append(f"skip {combo} on {n}: needs ~${need:.4f}, ${self.ledger.remaining():.4f} left")
            return None
        selection = {s: StepChoice(model=m) for s, m in combo.items()}
        try:
            summary, _ = await evaluate(self.planner, subset, selection, self.concurrency, [self.ledger])
        except BudgetExceeded as e:
            self.log.append(f"budget reached while scoring {combo}: {e.message}")
            raise
        incomplete = self.incomplete(summary)
        if not incomplete:
            cached[n] = summary  # an incomplete trial is re-scored if the search needs it again
        self.trials.append(Trial(dict(combo), stage + ("-incomplete" if incomplete else ""), summary))
        self.log.append(f"{stage:10} n={n:2} q={summary.quality_measured:.3f} halluc={summary.hallucination_rate:.2f} "
                        f"${summary.cost_per_answer_usd:.5f}/ans errors={summary.errors} "
                        f"(provider {summary.infra_errors}){' INCOMPLETE' if incomplete else ''} {combo}")
        print(self.log[-1], flush=True)
        if self.reports_dir is not None:
            write_csv(self, self.reports_dir / "optimize.csv")
            (self.reports_dir / "optimize_log.txt").write_text("\n".join(self.log), encoding="utf-8")
        return summary

    @staticmethod
    def incomplete(s: EvalSummary) -> bool:
        return s.infra_errors > INFRA_MAX * s.n

    def meets(self, s: EvalSummary | None, margin: float = 0.0) -> bool:
        """Quality over the answers actually measured; the model's own failures (bad output)
        count, provider failures don't, unless there are so many the trial is incomplete."""
        return (s is not None and not self.incomplete(s)
                and s.quality_measured >= self.min_quality + margin
                and s.errors - s.infra_errors <= max(1, s.n // 10))

    # ---- the search -------------------------------------------------------------
    async def run(self, screen_n: int, mid_n: int) -> tuple[dict | None, dict | None]:
        full_n = len(self.scenarios)
        strongest = {s: self.ranked(s)[-1] for s in self.steps}
        current = dict(strongest)
        try:
            base = await self.score(current, screen_n, "baseline")
            if base is None:
                return None, None
            # coordinate descent: biggest cost share first
            for step in sorted(self.steps, key=lambda s: -self.step_cost(s, current[s])):
                for cand in self.ranked(step):
                    if cand == current[step]:
                        break  # nothing cheaper passed
                    trial = {**current, step: cand}
                    s = await self.score(trial, screen_n, "screen")
                    if self.meets(s, MARGIN):
                        current = trial
                        break
            # successive halving over the combos that passed screening
            passed = [(self.est_cost(t.combo), t.combo) for t in self.trials
                      if t.summary.n == min(screen_n, full_n) and self.meets(t.summary, MARGIN)]
            if not passed:  # nothing cleared the bar: keep the best-quality combos for the record
                passed = [(self.est_cost(t.combo), t.combo) for t in
                          sorted(self.trials, key=lambda t: -t.summary.quality_measured)[:2]]
            uniq = []
            for c, combo in sorted(passed, key=lambda x: x[0]):
                if combo not in [u[1] for u in uniq]:
                    uniq.append((c, combo))
            mid = []
            for _, combo in uniq[:3]:
                s = await self.score(combo, mid_n, "halving")
                if s is not None:
                    mid.append((combo, s))
            finalists = sorted([m for m in mid if self.meets(m[1])], key=lambda m: self.est_cost(m[0]))[:2] \
                or sorted(mid, key=lambda m: -m[1].quality_measured)[:1]
            for combo, _ in finalists:
                await self.score(combo, full_n, "final")
        except BudgetExceeded:
            pass  # stop searching; choose from what we have
        return self.choose(full_n)

    def choose(self, full_n: int) -> tuple[dict | None, dict | None]:
        """Cheapest combo meeting the bar on the largest subset it was scored on (full set preferred)."""
        best_by_combo: dict[tuple, Trial] = {}
        for t in self.trials:
            if self.incomplete(t.summary):
                continue
            k = tuple(t.combo[s] for s in self.steps)
            if k not in best_by_combo or t.summary.n > best_by_combo[k].summary.n:
                best_by_combo[k] = t
        trials = list(best_by_combo.values())
        feasible = [t for t in trials if self.meets(t.summary)]
        if feasible:
            top_n = max(t.summary.n for t in feasible)
            pool = [t for t in feasible if t.summary.n == top_n]
            chosen = min(pool, key=lambda t: (t.summary.cost_per_answer_usd, self.est_cost(t.combo),
                                              -t.summary.quality_measured))
            return chosen.combo, {"met_quality_bar": True, "quality": chosen.summary.quality_measured,
                                  "evaluated_on": chosen.summary.n}
        if trials:
            chosen = max(trials, key=lambda t: (t.summary.n, t.summary.quality_measured))
            return chosen.combo, {"met_quality_bar": False, "quality": chosen.summary.quality_measured,
                                  "evaluated_on": chosen.summary.n}
        return None, None

    def provider(self, model: str) -> tuple[str, str]:
        m = self.models[model]
        return (m.base_url.rstrip("/"), m.api_key_env)

    def fallbacks_for(self, step: str, chosen: str | None) -> list[str]:
        """Fallback chain of two: the next stronger models first (keep quality), then cheaper
        ones. If any model of another provider exists, the first fallback is the preferred one
        of those, so one provider's outage (or exhausted quota) can't take out the whole chain."""
        if chosen is None:
            return []
        ranked = [m for m in self.ranked(step) if m is not None]
        i = ranked.index(chosen)
        order = ranked[i + 1:] + ranked[:i][::-1]
        other = [m for m in order if self.provider(m) != self.provider(chosen)]
        if not other:
            return order[:2]
        first = other[0]
        return [first, *[m for m in order if m != first][:1]]


def write_csv(search: Search, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    spend = 0.0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for i, t in enumerate(search.trials):
            r = t.summary.row()
            spend = search.ledger.spent  # final spend shown on every row
            w.writerow({
                "combo_id": "+".join(str(t.combo.get(s) or "off") for s in search.steps), "stage": t.stage,
                "n_scenarios": r["n"], "analyze_model": t.combo.get("analyze"), "draft_model": t.combo.get("draft"),
                "verify_model": t.combo.get("verify") or "off",
                **{k: r[k] for k in ("quality", "accuracy", "key_point_recall", "citation_recall", "category_ok",
                                     "hallucination_rate", "citation_precision", "cost_per_answer_usd",
                                     "p50_ms", "p95_ms", "errors", "infra_errors", "quality_measured")},
                "est_cost_per_answer_usd": round(search.est_cost(t.combo), 6),
                "meets_bar": search.meets(t.summary), "optimizer_spend_usd": round(spend, 6),
            })


def write_selected(search: Search, combo: dict, info: dict, path: Path) -> None:
    out = {
        "generated": str(date.today()),
        "min_quality": search.min_quality,
        **info,
        "steps": {s: {"model": combo[s], "fallbacks": search.fallbacks_for(s, combo[s])} for s in search.steps},
    }
    path.write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")


def main(args) -> None:
    from planner.api.main import build_planner
    from planner.llm.gateway import Gateway

    t0 = time.time()
    planner = build_planner()
    planner.gateway = Gateway(planner.models, cache=ResponseCache(ROOT / "data" / "optimize_cache.db"))
    cfg = load_pipeline()["llm_steps"]
    steps = list(cfg)
    optional = {s for s, c in cfg.items() if c.get("optional")}
    scenarios = load_scenarios(args.eval)
    ledger = Ledger(args.budget_usd, "optimizer budget")
    # Models whose key variable is unset can't be evaluated; leave them out of the search
    # instead of scoring them as failures.
    usable = {k: m for k, m in planner.models.items() if m.has_key()}
    for k, m in planner.models.items():
        if k not in usable:
            print(f"skipping model {k}: {m.api_key_env} is not set")
    if not usable:
        raise SystemExit("no model has its API key set; see .env.example")
    search = Search(planner, usable, steps, optional, scenarios, args.min_quality, ledger, args.concurrency,
                    reports_dir=ROOT / "reports")
    screen_n = min(6, len(scenarios))
    mid_n = min(12, len(scenarios))
    combo, info = asyncio.run(search.run(screen_n, mid_n))
    reports = ROOT / "reports"
    write_csv(search, reports / "optimize.csv")
    (reports / "optimize_log.txt").write_text("\n".join(search.log), encoding="utf-8")
    if combo is None:
        print("no combination could be evaluated within the budget; config/selected.yaml unchanged")
        return
    info.update({"optimizer_spend_usd": round(ledger.spent, 6),
                 "combinations_tried": len({tuple(t.combo.values()) for t in search.trials}),
                 "search_space": math.prod(len(search.ranked(s)) for s in steps),
                 "cache_hits": planner.gateway.cache.hits, "duration_s": round(time.time() - t0)})
    write_selected(search, combo, info, CONFIG_DIR / "selected.yaml")
    print(json.dumps({"selected": combo, **info}, indent=2))
    if not info["met_quality_bar"]:
        print(f"WARNING: no combination reached quality {args.min_quality}; selected the best one found.")
