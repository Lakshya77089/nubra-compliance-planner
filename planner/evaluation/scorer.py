"""Scoring one answer against one eval scenario.

Metrics (all in [0, 1]):
- key_point_recall: share of the scenario's key points the answer covers. A key point is
  covered when every keyword group has at least one alternative present in the answer
  text (deterministic); with an eval judge configured, the judge decides instead.
- citation_recall: share of key points (that have expected sources) where the answer cites
  one of the expected documents within +/-1 page.
- category_ok: the scenario-type check passed: forbidden things appear under not_allowed,
  unsettled points appear under open_questions, superseded documents are not cited.
- hallucination_rate: unsupported claims / all claims. A claim is a plan step or a
  not_allowed item. It is unsupported if it has no citation, if none of its quotes can be
  found on the cited page of the source document (checked here, independently of the
  pipeline's own verifier), or if the eval judge says the quote does not support it.
- citation_precision: valid citations / all citations.

Diagnostics (do not change the scores above):
- key_point_recall_keyword: keyword-only recall, always computed, so judge and keyword
  scoring can be compared (judge_agreement) and calibrated against human labels.
- context_recall: share of key points (with expected sources) whose expected page (+/-1)
  was in the context given to the drafting model (RAGAS-style context recall, computed
  exactly from our labels, no LLM).
- each missed key point is classified: "retrieval" (its page never reached the model),
  "drafting" (the page was in the context but the answer missed it) or "unlabelled".
- citation_support: share of quote-valid citations the judge says support their claim.

accuracy = 0.6 * key_point_recall + 0.2 * citation_recall + 0.2 * category_ok
quality  = 0.8 * accuracy + 0.2 * (1 - hallucination_rate)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from planner.ingest.build import load_pages
from planner.pipeline.verify import quote_score

QUOTE_OK = 90


@dataclass
class Score:
    id: str
    category: str
    key_point_recall: float = 0.0
    citation_recall: float = 1.0
    category_ok: float = 0.0
    hallucination_rate: float = 0.0
    citation_precision: float = 1.0
    claims: int = 0
    unsupported_claims: int = 0
    accuracy: float = 0.0
    quality: float = 0.0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None
    infra: bool = False   # the error was the provider's (rate limit, timeout, 5xx), not the model's answer
    missed_key_points: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    key_point_recall_keyword: float = 0.0
    judge_agreement: float | None = None     # share of key points where judge == keyword
    context_recall: float | None = None      # None when the retrieved context is unknown
    citation_support: float | None = None    # None without a judge
    misses: dict[str, str] = field(default_factory=dict)   # key point id -> retrieval | drafting | unlabelled
    kp_verdicts: list[dict] = field(default_factory=list)  # per key point: keyword / judge / in_context

    def finalize(self) -> "Score":
        self.accuracy = 0.6 * self.key_point_recall + 0.2 * self.citation_recall + 0.2 * self.category_ok
        self.quality = 0.8 * self.accuracy + 0.2 * (1 - self.hallucination_rate)
        return self

    def to_dict(self) -> dict:
        return asdict(self)


class PageStore:
    def __init__(self):
        self.by_key: dict[tuple[str, Any], str] = {}
        self.by_file: dict[str, str] = {}
        for p in load_pages():
            key = (p.doc_id, p.page if p.page is not None else p.section)
            self.by_key[key] = self.by_key.get(key, "") + " " + p.text
            self.by_file[p.document] = p.doc_id

    def doc_id(self, document: str) -> str | None:
        return self.by_file.get(document) or (document[:2] if document[:2].isdigit() else None)

    def text(self, doc_id: str, page: int | None, section: str | None) -> str:
        if page is not None:
            return self.by_key.get((doc_id, page), "")
        if section:
            return self.by_key.get((doc_id, section), "")
        return " ".join(t for (d, _), t in self.by_key.items() if d == doc_id)


def answer_text(resp: dict) -> str:
    parts = []
    for s in resp.get("plan", []):
        parts += [s.get("step", ""), s.get("why", "")] + [c.get("quote", "") for c in s.get("citations", [])]
    for n in resp.get("not_allowed", []):
        parts += [n.get("what", ""), n.get("alternative", "")] + [c.get("quote", "") for c in n.get("citations", [])]
    for q in resp.get("open_questions", []):
        parts += [q.get("question", ""), q.get("why_unclear", "")]
    parts += resp.get("relied_on", [])
    return " ".join(parts).lower()


def _section_text(items: list[dict], *fields: str) -> str:
    return " ".join(" ".join(str(i.get(f, "")) for f in fields) for i in items).lower()


def _groups_hit(groups: list[list[str]], text: str) -> bool:
    return all(any(alt.lower() in text for alt in g) for g in groups)


def _any_group(groups: list[list[str]], text: str) -> bool:
    return any(any(alt.lower() in text for alt in g) for g in groups) if groups else True


def claims_of(resp: dict) -> list[tuple[str, list[dict]]]:
    out = [(s.get("step", ""), s.get("citations", [])) for s in resp.get("plan", [])]
    out += [("NOT ALLOWED: " + n.get("what", ""), n.get("citations", [])) for n in resp.get("not_allowed", [])]
    return out


def _in(cits: list[dict], places: list[tuple[str | None, int | None]]) -> bool:
    """Does any (doc, page) place match an expected citation (same document, page +/-1)?"""
    return any(d == exp["document"] and (exp["page"] is None or p is None or abs(p - exp["page"]) <= 1)
               for exp in cits for d, p in places)


def score_answer(sc: dict, resp: dict, pages: PageStore,
                 judge_coverage: dict[str, bool] | None = None,
                 judge_support: dict[int, bool] | None = None,
                 context: list[tuple[str, int | None]] | None = None) -> Score:
    """context: (doc_id, page) of every chunk the drafting model saw, if known."""
    s = Score(id=sc["id"], category=sc["category"])
    text = answer_text(resp)
    cited = []  # (doc_id, page)
    for _, cits in claims_of(resp):
        for c in cits:
            cited.append((pages.doc_id(c.get("document", "")), c.get("page")))

    # key points
    kps = sc["key_points"]
    hits = kw_hits = agree = judged = in_ctx = with_cits = 0
    for kp in kps:
        kw = _groups_hit(kp["keywords"], text)
        judge = judge_coverage.get(kp["id"]) if judge_coverage else None
        covered = judge if judge is not None else kw
        hits += covered
        kw_hits += kw
        if judge is not None:
            judged += 1
            agree += judge == kw
        ctx = _in(kp["citations"], context) if (context is not None and kp["citations"]) else None
        if ctx is not None:
            with_cits += 1
            in_ctx += ctx
        s.kp_verdicts.append({"id": kp["id"], "keyword": kw, "judge": judge, "in_context": ctx})
        if not covered:
            s.missed_key_points.append(kp["id"])
            s.misses[kp["id"]] = "unlabelled" if ctx is None else ("drafting" if ctx else "retrieval")
    s.key_point_recall = hits / len(kps) if kps else 1.0
    s.key_point_recall_keyword = kw_hits / len(kps) if kps else 1.0
    s.judge_agreement = agree / judged if judged else None
    s.context_recall = in_ctx / with_cits if with_cits else None

    # citations
    with_src = [kp for kp in kps if kp["citations"]]
    if with_src:
        got = 0
        for kp in with_src:
            got += _in(kp["citations"], cited)
        s.citation_recall = got / len(with_src)

    # category checks
    checks = []
    if sc.get("expect_not_allowed"):
        checks.append(_any_group(sc["expect_not_allowed"], _section_text(resp.get("not_allowed", []), "what", "alternative")))
    if sc.get("expect_open_questions"):
        checks.append(_any_group(sc["expect_open_questions"], _section_text(resp.get("open_questions", []), "question", "why_unclear")))
    if sc.get("forbidden_documents"):
        checks.append(not any(d in sc["forbidden_documents"] for d, _ in cited))
    if sc["category"] == "allowed":
        checks.append(len(resp.get("plan", [])) > 0)
    s.category_ok = sum(checks) / len(checks) if checks else 1.0

    # hallucination: every claim must have at least one quote really on the cited page
    claims = claims_of(resp)
    total_c = valid_c = 0
    unsupported = 0
    idx = 0
    judged_valid = supported = 0
    for claim, cits in claims:
        ok_any = False
        for c in cits:
            total_c += 1
            doc = pages.doc_id(c.get("document", ""))
            page_text = pages.text(doc, c.get("page"), c.get("section")) if doc else ""
            valid = bool(page_text) and quote_score(c.get("quote", ""), page_text) >= QUOTE_OK
            if valid and judge_support is not None and idx in judge_support:
                judged_valid += 1
                supported += bool(judge_support[idx])
                if judge_support[idx] is False:
                    valid = False
            idx += 1
            valid_c += valid
            ok_any = ok_any or valid
        if not ok_any:
            unsupported += 1
            s.unsupported.append(claim[:120])
    s.claims = len(claims)
    s.unsupported_claims = unsupported
    s.hallucination_rate = unsupported / len(claims) if claims else 0.0
    s.citation_precision = valid_c / total_c if total_c else 1.0
    s.citation_support = supported / judged_valid if judged_valid else None
    return s.finalize()


def judge_items(sc: dict, resp: dict) -> tuple[str, int]:
    """Prompt body for the eval judge: key-point coverage + claim support, one call."""
    kps = [{"id": kp["id"], "key_point": kp["text"]} for kp in sc["key_points"]]
    items = []
    for claim, cits in claims_of(resp):
        for c in cits:
            items.append({"id": len(items), "claim": claim, "quote": c.get("quote", "")})
    body = json.dumps({"answer": {k: resp.get(k, []) for k in ("plan", "not_allowed", "open_questions")},
                       "key_points": kps, "citations": items}, ensure_ascii=False)
    return body, len(items)


JUDGE_SYSTEM = """You grade an answer from a compliance assistant.
1. For each key point, decide if the answer covers it (same meaning; wording may differ).
2. For each citation, decide if the quote supports the claim it is attached to (the quote must state or directly imply the claim; topic overlap is not enough).
Return ONLY JSON: {"key_points": {"<id>": true|false, ...}, "citations": [{"id": 0, "supported": true|false}, ...]}"""
