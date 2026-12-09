"""Eval rigour: repeats with confidence intervals, paired comparison, context recall and
miss classification, judge vs keyword bookkeeping, RAGAS export, judge calibration."""
import json

import pytest

from planner.evaluation.runner import evaluate, load_scenarios, write_report
from planner.evaluation.scorer import score_answer
from planner.evaluation.stats import bootstrap_ci, paired_diff, per_scenario_means
from scripts.compare_evals import compare
from scripts.judge_calibration import kappa


class FakePages:
    """Minimal PageStore: every quote is 'on the page'."""

    def doc_id(self, document):
        return document[:2]

    def text(self, doc_id, page, section):
        return "the broker must whitelist a static ip for every api key"


SC = {"id": "t", "category": "allowed", "key_points": [
    {"id": "ip", "text": "static IP", "keywords": [["static ip"]], "citations": [{"document": "11", "page": 46}]},
    {"id": "tops", "text": "10 orders per second", "keywords": [["orders per second"]], "citations": [{"document": "11", "page": 42}]},
    {"id": "auth", "text": "2FA", "keywords": [["two factor"]], "citations": [{"document": "16", "page": 30}]},
    {"id": "free", "text": "no source", "keywords": [["unicorn"]], "citations": []}],
    "expect_not_allowed": [], "expect_open_questions": [], "forbidden_documents": []}
RESP = {"plan": [{"step": "Whitelist a static IP for every API key", "why": "", "citations": [
    {"document": "11_x.pdf", "page": 46, "quote": "the broker must whitelist a static ip"}]}],
    "not_allowed": [], "open_questions": []}


def test_context_recall_and_miss_classes():
    # page 42 was in the context but not used (drafting miss); doc 16 never retrieved (retrieval miss)
    s = score_answer(SC, RESP, FakePages(), context=[("11", 46), ("11", 43)])
    assert s.context_recall == pytest.approx(2 / 3)
    assert s.misses == {"tops": "drafting", "auth": "retrieval", "free": "unlabelled"}
    assert s.key_point_recall == s.key_point_recall_keyword == 0.25


def test_judge_overrides_keywords_but_both_are_kept():
    s = score_answer(SC, RESP, FakePages(), judge_coverage={"ip": True, "tops": True, "auth": False, "free": False},
                     judge_support={0: True})
    assert s.key_point_recall == 0.5 and s.key_point_recall_keyword == 0.25
    assert s.judge_agreement == 0.75 and s.citation_support == 1.0
    assert {v["id"]: (v["keyword"], v["judge"]) for v in s.kp_verdicts}["tops"] == (False, True)


def test_bootstrap_ci_and_paired_diff():
    vals = [0.8, 0.9, 1.0, 0.7, 0.95]
    lo, hi = bootstrap_ci(vals)
    assert lo <= sum(vals) / len(vals) <= hi and lo < hi
    assert bootstrap_ci(vals) == bootstrap_ci(vals)  # seeded, reproducible
    a = {f"s{i}": 0.80 for i in range(20)}
    same = paired_diff(a, dict(a))
    assert same["mean_diff"] == 0 and not same["significant"]
    better = paired_diff(a, {k: v + 0.05 for k, v in a.items()})
    assert better["significant"] and better["ci_lo"] > 0 and better["better"] == 20
    assert per_scenario_means([("a", 1.0), ("a", 0.0), ("b", 1.0)]) == {"a": 0.5, "b": 1.0}


def test_kappa():
    assert kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert kappa([True, True, False, False], [True, False, True, False]) == 0.0


@pytest.fixture(autouse=True)
def high_request_cap(monkeypatch):
    monkeypatch.setenv("PER_REQUEST_CAP_USD", "10")


async def test_repeats_report_interval_and_ragas_export(make_planner, tmp_path):
    rows = load_scenarios("eval/scenarios.jsonl")[:4]
    p = make_planner()
    summary, results = await evaluate(p, rows, concurrency=4, repeats=2)
    assert summary.n == 8 and summary.n_scenarios == 4 and summary.repeats == 2
    assert len(summary.run_quality) == 2
    lo, hi = summary.ci["quality"]
    assert lo <= summary.quality <= hi
    assert summary.context_recall is not None  # the fake retriever's chunks were recorded
    assert {r["run"] for r in results} == {0, 1}
    row = summary.row()
    assert "quality_ci_lo" in row and "run_quality_max" in row

    write_report(summary, results, tmp_path, rows)
    ragas = [json.loads(l) for l in (tmp_path / "ragas.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ragas) == 8
    assert set(ragas[0]) >= {"user_input", "response", "retrieved_contexts", "reference"}
    assert ragas[0]["retrieved_contexts"] and ragas[0]["reference"]
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "95% bootstrap intervals" in report and "context recall" in report
    assert "_contexts_text" not in (tmp_path / "results.jsonl").read_text(encoding="utf-8")

    # the paired comparison of a run with itself finds no difference
    res = [json.loads(l) for l in (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    q = next(d for d in compare(res, res) if d["metric"] == "quality")
    assert q["mean_diff"] == 0 and not q["significant"]


async def test_merge_renumbers_runs_and_excludes_only_network_errors(make_planner, tmp_path):
    from scripts.merge_eval_runs import is_network_error, merge
    rows = load_scenarios("eval/scenarios.jsonl")[:3]
    p = make_planner()
    for name in ("a", "b"):
        summary, results = await evaluate(p, rows, concurrency=3, repeats=1)
        if name == "a":  # simulate the evaluating machine going offline / a real model failure
            results[0] = {"id": results[0]["id"], "run": 0, "error": "upstream_error: step 'analyze': all models "
                          "failed: server: m transport error: [Errno 11001] getaddrinfo failed"}
            results[1] = {"id": results[1]["id"], "run": 0, "error": "upstream_error: model returned invalid JSON"}
        write_report(summary, results, tmp_path / name, rows)
    merged, scores, ragas, excluded, _, _ = merge([str(tmp_path / "a"), str(tmp_path / "b")], exclude_network=True)
    assert excluded == 1 and len(scores) == 5
    assert sorted({r["run"] for r in merged}) == [0, 1]
    assert sum(1 for s in scores if s.error) == 1  # the non-network failure still counts
    assert is_network_error({"error": "x getaddrinfo failed"}) and not is_network_error({"error": "invalid JSON"})
