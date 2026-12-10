import json

import pytest

from planner.config import StepChoice
from planner.evaluation.runner import evaluate, load_scenarios
from planner.evaluation.scorer import PageStore, score_answer
from planner.llm.cache import ResponseCache
from planner.llm.gateway import Gateway
from planner.llm.ledger import Ledger
from planner.llm.providers import set_fake_responder
from planner.optimize.search import Search
from tests.conftest import fake_llm, fake_model


def quality_aware_llm(model_id, system, user):
    """'cheap' invents quotes in the draft step; the others answer properly."""
    if model_id == "cheap" and "compliance planner" in system:
        return json.dumps({"plan": [{"step": "Do X", "why": "", "citations": [{"chunk_id": "x", "quote": "made up words that are nowhere"}]}],
                           "not_allowed": [], "open_questions": []})
    return fake_llm(model_id, system, user)


def test_scorer_flags_invented_quotes_and_rewards_keywords():
    pages = PageStore()
    sc = {"id": "t", "category": "allowed", "key_points": [
        {"id": "ip", "text": "", "keywords": [["static ip"]], "citations": [{"document": "11", "page": 46}]}],
        "expect_not_allowed": [], "expect_open_questions": [], "forbidden_documents": []}
    good = {"plan": [{"step": "Whitelist a static IP", "why": "", "citations": [{
        "document": "11_NSE_2026-04-30_Trading-Software-Circular.pdf", "page": 46,
        "quote": "access is being provided only through a unique client specific API key and static IP"}]}],
        "not_allowed": [], "open_questions": []}
    s = score_answer(sc, good, pages)
    assert s.key_point_recall == 1 and s.citation_recall == 1 and s.hallucination_rate == 0
    bad = json.loads(json.dumps(good))
    bad["plan"][0]["citations"][0]["quote"] = "brokers must file form XYZ with the moon authority"
    s2 = score_answer(sc, bad, pages)
    assert s2.hallucination_rate == 1 and s2.quality < s.quality


@pytest.fixture(autouse=True)
def high_request_cap(monkeypatch):
    monkeypatch.setenv("PER_REQUEST_CAP_USD", "10")


@pytest.fixture
def eval_rows():
    return load_scenarios("eval/scenarios.jsonl")


async def test_evaluate_runs_and_counts_cost(make_planner, eval_rows):
    p = make_planner()
    summary, results = await evaluate(p, eval_rows[:4], concurrency=4)
    assert summary.n == 4 and summary.errors == 0
    assert summary.cost_per_answer_usd > 0
    assert 0 <= summary.hallucination_rate <= 1


async def test_search_picks_cheapest_combo_meeting_bar(make_planner, eval_rows, tmp_path):
    set_fake_responder(quality_aware_llm)
    models = {"cheap": fake_model("cheap", pin=0.01, pout=0.01),
              "mid": fake_model("mid", pin=0.5, pout=1.0),
              "big": fake_model("big", pin=5.0, pout=20.0)}
    p = make_planner(models, {s: StepChoice(model="big") for s in ("analyze", "draft", "verify")})
    set_fake_responder(quality_aware_llm)
    p.gateway = Gateway(models, cache=ResponseCache(tmp_path / "c.db"))
    ledger = Ledger(5.0, "optimizer budget")
    # measure the achievable quality with the fake LLM, then set the bar just below it
    base, _ = await evaluate(p, eval_rows[:6], {s: StepChoice(model="big") for s in ("analyze", "draft", "verify")})
    search = Search(p, models, ["analyze", "draft", "verify"], {"verify"}, eval_rows[:8],
                    min_quality=base.quality - 0.04, ledger=ledger)
    combo, info = await search.run(screen_n=4, mid_n=6)
    assert info["met_quality_bar"]
    assert combo["draft"] == "mid"          # cheap draft hallucinates, big is overkill
    assert combo["analyze"] == "cheap"      # analyze quality doesn't matter with the fake LLM
    assert combo["verify"] is None          # judge adds cost, no quality with the fake LLM
    assert ledger.spent <= 5.0
    assert search.fallbacks_for("draft", "mid") == ["big", "cheap"]
    assert p.gateway.cache.hits > 0


async def test_search_respects_budget(make_planner, eval_rows, tmp_path):
    models = {"a": fake_model("a", pin=50.0, pout=50.0), "b": fake_model("b", pin=100.0, pout=100.0)}
    p = make_planner(models, {s: StepChoice(model="b") for s in ("analyze", "draft", "verify")})
    p.global_ledger = Ledger(None)
    ledger = Ledger(0.5, "optimizer budget")
    search = Search(p, models, ["analyze", "draft", "verify"], {"verify"}, eval_rows[:8], 0.5, ledger)
    await search.run(screen_n=4, mid_n=6)
    assert ledger.spent <= 0.5 + 1e-9


def test_selected_with_unknown_models_falls_back_to_configured_chain(tmp_path):
    """A new models.yaml (e.g. the reviewer's own models) with an old selected.yaml must
    still start, with fallbacks, before `optimize` is re-run."""
    from planner.config import ModelConfig, load_selected
    models = {i: ModelConfig(id=i, api="fake", model=i, price_per_million_tokens={"input": p, "output": p},
                             limits={"requests_per_minute": 60, "tokens_per_minute": 100000})
              for i, p in [("cheap", 0.1), ("mid", 1.0), ("big", 5.0)]}
    sel = tmp_path / "selected.yaml"
    sel.write_text("steps:\n  analyze: {model: gone, fallbacks: [also-gone]}\n"
                   "  draft: {model: gone, fallbacks: [big]}\n  verify: {model: null, fallbacks: []}\n")
    s = load_selected(models, sel)
    assert s["analyze"].chain() == ["cheap", "mid", "big"]
    assert s["draft"].chain() == ["big"]
    assert s["verify"].chain() == []


def test_selected_skips_models_without_a_key(tmp_path, monkeypatch):
    """Someone who clones the repo with only one provider's key must still get a working
    chain for every step, built from the models they can actually call."""
    from planner.config import ModelConfig, load_selected

    def m(i, env, price):
        return ModelConfig(id=i, api="openai", model=i, api_key_env=env, base_url="http://x",
                           price_per_million_tokens={"input": price, "output": price})
    models = {"a-big": m("a-big", "A_KEY", 5.0), "a-small": m("a-small", "A_KEY", 0.1),
              "b-mid": m("b-mid", "B_KEY", 1.0), "b-small": m("b-small", "B_KEY", 0.2)}
    sel = tmp_path / "selected.yaml"
    sel.write_text("steps:\n  analyze: {model: a-small, fallbacks: [b-small]}\n"
                   "  draft: {model: a-big, fallbacks: [a-small]}\n  verify: {model: null, fallbacks: []}\n")
    monkeypatch.delenv("A_KEY", raising=False)
    monkeypatch.setenv("B_KEY", "k")
    s = load_selected(models, sel)
    assert s["analyze"].chain() == ["b-small"]           # keyless a-small dropped
    assert s["draft"].chain() == ["b-small", "b-mid"]    # nothing usable left: cheapest keyed models
    assert s["verify"].chain() == []
    monkeypatch.delenv("B_KEY")                          # no key at all: chain kept, error names the variable
    assert load_selected(models, sel)["draft"].chain() == ["a-big", "a-small"]


def test_provider_failures_are_not_quality_failures():
    from planner.llm.errors import RateLimited, UpstreamError, UpstreamTimeout
    from planner.evaluation.runner import is_infra_error
    assert is_infra_error(RateLimited("step 'draft': all models rate-limited"))
    assert is_infra_error(UpstreamTimeout("all models timed out"))
    assert is_infra_error(UpstreamError("step 'draft': all models failed: server: HTTP 503: high demand"))
    assert not is_infra_error(UpstreamError("step 'draft': all models failed: m returned unusable output: no JSON"))


async def test_search_marks_provider_outage_incomplete_not_failed(make_planner, eval_rows, tmp_path):
    """'down' is the cheapest model but its provider rate-limits every call. Its trials must be
    'incomplete' (neither pass nor fail), the search must pick a working model, and the
    report must be written after every trial."""
    from planner.llm.gateway import GatewaySettings
    set_fake_responder(fake_llm)
    models = {"down": fake_model("down", pin=0.01, pout=0.01, fail_mode="rate_limit", fail_rate=1.0),
              "ok": fake_model("ok", pin=0.5, pout=1.0)}
    p = make_planner(models, {s: StepChoice(model="ok") for s in ("analyze", "draft", "verify")})
    p.gateway = Gateway(models, GatewaySettings(max_retries=0, backoff_base_s=0.01, backoff_max_s=0.01,
                                                limiter_max_wait_s=1), cache=ResponseCache(tmp_path / "c.db"))
    base, _ = await evaluate(p, eval_rows[:4], {s: StepChoice(model="ok") for s in ("analyze", "draft", "verify")})
    search = Search(p, models, ["analyze", "draft", "verify"], {"verify"}, eval_rows[:6],
                    min_quality=base.quality - 0.1, ledger=Ledger(5.0), reports_dir=tmp_path)
    combo, info = await search.run(screen_n=4, mid_n=6)
    down_trials = [t for t in search.trials if "down" in t.combo.values()]
    assert down_trials and all(t.stage.endswith("-incomplete") for t in down_trials)
    assert all(t.summary.infra_errors == t.summary.n for t in down_trials)
    assert "down" not in combo.values() and info["met_quality_bar"]
    rows = (tmp_path / "optimize.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == len(search.trials) + 1 and "infra_errors" in rows[0]


def test_fallbacks_prefer_another_provider():
    models = {"a1": fake_model("a1", pin=0.1, pout=0.1), "a2": fake_model("a2", pin=0.2, pout=0.2),
              "a3": fake_model("a3", pin=0.3, pout=0.3),
              "b1": fake_model("b1", pin=0.05, pout=0.05).model_copy(update={"base_url": "https://other.example/v1"})}
    search = Search(None, models, ["draft"], set(), [], 0.8, Ledger(1.0))
    # same-provider order would be [a3, a2]; the first fallback must come from provider b
    assert search.fallbacks_for("draft", "a1") == ["b1", "a2"]
    single = {k: m for k, m in models.items() if k != "b1"}
    assert Search(None, single, ["draft"], set(), [], 0.8, Ledger(1.0)).fallbacks_for("draft", "a1") == ["a2", "a3"]
