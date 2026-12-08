"""Typed request/response objects of the Compliance Planner API."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="allow")  # tolerate new server fields


class PlanRequest(_Model):
    scenario: str = Field(min_length=10, max_length=4000)
    max_cost_usd: Optional[float] = Field(default=None, gt=0)


class Citation(_Model):
    document: str
    page: Optional[int] = None  # None for Word documents; see `section`
    quote: str
    section: Optional[str] = None


class PlanStep(_Model):
    step: str
    why: str
    citations: List[Citation]


class NotAllowed(_Model):
    what: str
    alternative: str
    citations: List[Citation]


class OpenQuestion(_Model):
    question: str
    why_unclear: str


class ModelUse(_Model):
    step: str
    model: str


class Usage(_Model):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: List[ModelUse]


class PlanResponse(_Model):
    plan: List[PlanStep]
    not_allowed: List[NotAllowed]
    open_questions: List[OpenQuestion]
    usage: Usage
    relied_on: List[str] = Field(default_factory=list)
