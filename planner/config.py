"""Configuration: models (config/models.yaml), pipeline settings (config/pipeline.yaml)
and the optimizer's choice of model per step (config/selected.yaml).

Every model-dependent decision lives in these files so that swapping or adding a model
is a config change only.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from planner.registry import ROOT

CONFIG_DIR = ROOT / "config"


class Price(BaseModel):
    input: float = 0.0   # USD per million input tokens
    output: float = 0.0  # USD per million output tokens


class Limits(BaseModel):
    requests_per_minute: int = 60
    tokens_per_minute: int = 100_000


class FakeBehaviour(BaseModel):
    """Only for api: fake (tests and load tests without real providers)."""
    latency_ms: int = 50
    fail_mode: Literal["none", "rate_limit", "server_error", "timeout", "bad_json"] = "none"
    fail_rate: float = 0.0


class ModelConfig(BaseModel):
    id: str
    api: Literal["openai", "anthropic", "fake"]
    base_url: str = ""
    api_key_env: str = ""
    model: str
    price_per_million_tokens: Price = Field(default_factory=Price)
    limits: Limits = Field(default_factory=Limits)
    timeout_s: float = 60.0
    json_mode: bool = False          # send response_format=json_object (OpenAI-compatible only)
    max_output_tokens: int | None = None  # provider ceiling, if lower than the step's request
    reasoning_tokens: int = 0        # extra output tokens per call for models that think before answering
    extra_body: dict = Field(default_factory=dict)  # merged into the request body (provider-specific knobs)
    send_temperature: bool = True    # some newer models reject sampling parameters
    fake: FakeBehaviour | None = None

    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""

    def has_key(self) -> bool:
        """False when the model names a key variable that is unset or empty. A model with no
        api_key_env (a local server such as Ollama) or the fake adapter needs no key."""
        if self.api == "fake" or not self.api_key_env:
            return True
        return any(k.strip() for k in self.api_key().split(","))

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        p = self.price_per_million_tokens
        return (input_tokens * p.input + output_tokens * p.output) / 1_000_000


class StepChoice(BaseModel):
    model: str | None  # None = step disabled (only allowed for optional steps such as verify)
    fallbacks: list[str] = Field(default_factory=list)

    def chain(self) -> list[str]:
        return [m for m in [self.model, *self.fallbacks] if m]


def _path(env: str, default: str) -> Path:
    return Path(os.environ.get(env, CONFIG_DIR / default))


def load_models(path: Path | None = None) -> dict[str, ModelConfig]:
    path = path or _path("MODELS_CONFIG", "models.yaml")
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    models = [ModelConfig(**m) for m in raw.get("models", [])]
    if not models:
        raise ValueError(f"no models configured in {path}")
    ids = [m.id for m in models]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate model ids in models config")
    return {m.id: m for m in models}


def load_pipeline(path: Path | None = None) -> dict:
    path = path or _path("PIPELINE_CONFIG", "pipeline.yaml")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_selected(models: dict[str, ModelConfig], path: Path | None = None) -> dict[str, StepChoice]:
    """Model per step. Falls back to 'cheapest configured model for every step' if the
    optimizer has not been run yet, so the service always starts."""
    path = path or _path("SELECTED_CONFIG", "selected.yaml")
    pipeline = load_pipeline()
    steps = list(pipeline["llm_steps"].keys())
    # Only models whose API key is set can be called; if none has a key, keep them all so the
    # error names the missing variable.
    usable = {k: m for k, m in models.items() if m.has_key()} or models
    by_price = sorted(usable.values(), key=lambda m: (m.price_per_million_tokens.output,
                                                       m.price_per_million_tokens.input))
    default = StepChoice(model=by_price[0].id, fallbacks=[m.id for m in by_price[1:3]])
    chosen: dict[str, StepChoice] = {s: default for s in steps}
    if Path(path).exists():
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for step, choice in (raw.get("steps") or {}).items():
            c = StepChoice(**choice)
            known = [m for m in c.chain() if m in usable]
            if c.model is not None and len(known) < len(c.chain()):
                # selected.yaml names models that are no longer configured, or whose key isn't
                # set (someone running with only one provider's key): keep the usable ones,
                # else use the cheapest usable models.
                c = StepChoice(model=known[0], fallbacks=known[1:]) if known else default
            chosen[step] = c
    return chosen


def env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default
