"""Request/response schemas of POST /v1/plan, plus the internal shapes the LLM steps return."""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


# ---- public API ------------------------------------------------------------------
class PlanRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=4000)
    max_cost_usd: float | None = Field(default=None, gt=0)


class Citation(BaseModel):
    document: str
    page: int | None  # None for DOCX documents, which have no pages; see `section`
    quote: str
    section: str | None = None


class PlanStep(BaseModel):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str


class ModelUse(BaseModel):
    step: str
    model: str


class Usage(BaseModel):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[ModelUse]
    cached: bool = False  # served from the answer cache: no model calls, no cost


class Verification(BaseModel):
    citations_checked: int = 0
    citations_dropped: int = 0
    items_moved_to_open_questions: int = 0
    judge_model: str | None = None


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    relied_on: list[str] = Field(default_factory=list,
                                 description="Where documents conflict: which document was relied on and why")
    usage: Usage
    verification: Verification = Field(default_factory=Verification)
    disclaimer: str = "Engineering exercise, not legal advice."


# ---- LLM step outputs (validated; invalid output triggers a repair retry) ----------
def _strs(v, field_name: str, max_items: int = 12) -> list[str]:
    if not isinstance(v, list):
        raise ValueError(f"'{field_name}' must be a list of strings")
    out = [str(x).strip() for x in v if str(x).strip()]
    return out[:max_items]


class AnalyzeOut(BaseModel):
    actors: list[str] = Field(default_factory=list)
    activities: list[str] = Field(default_factory=list)
    sub_questions: list[str]
    search_queries: list[str]

    @field_validator("actors", "activities", "sub_questions", "search_queries", mode="before")
    @classmethod
    def _lists(cls, v, info):
        return _strs(v, info.field_name)

    @field_validator("search_queries")
    @classmethod
    def _need_queries(cls, v):
        if not v:
            raise ValueError("search_queries must not be empty")
        return v


class DraftCitation(BaseModel):
    chunk_id: str
    quote: str


class DraftStep(BaseModel):
    step: str
    why: str = ""
    citations: list[DraftCitation] = Field(default_factory=list)


class DraftNotAllowed(BaseModel):
    what: str
    alternative: str = ""
    citations: list[DraftCitation] = Field(default_factory=list)


class DraftOut(BaseModel):
    plan: list[DraftStep] = Field(default_factory=list)
    not_allowed: list[DraftNotAllowed] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    relied_on: list[str] = Field(default_factory=list)

    @field_validator("relied_on", mode="before")
    @classmethod
    def _relied(cls, v):
        return _strs(v or [], "relied_on", 10)


class JudgeItem(BaseModel):
    id: int
    supported: bool


class JudgeOut(BaseModel):
    results: list[JudgeItem]
