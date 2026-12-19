"""Load and validate the YAML file that describes an evaluation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    # A typo such as "repeat: 5" should be an error, not silently ignored.
    model_config = ConfigDict(extra="forbid")


class ModelConfig(StrictModel):
    provider: Literal["openai", "mock"] = "openai"
    name: str = "llama3.2:3b"
    # Ollama's OpenAI-compatible endpoint. Any compatible API works here.
    base_url: str = "http://localhost:11434/v1"
    # Name of the environment variable holding the key. Never put the key here.
    api_key_env: str | None = None
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(120, gt=0)
    timeout_seconds: float = Field(120, gt=0)


class Settings(StrictModel):
    repeats: int = Field(3, ge=1, description="Samples per test case, per version")
    confirm_repeats: int = Field(6, ge=2, description="Fresh samples for suspicious cases")
    max_suspects: int = Field(10, ge=1)
    margin: float = Field(0.05, gt=0, lt=1, description="Largest acceptable drop")
    alpha: float = Field(0.05, gt=0, lt=0.5, description="Target false-alarm rate")
    min_cases: int = Field(20, ge=1, description="Fewest cases that can earn a pass")
    concurrency: int = Field(4, ge=1)


class Check(StrictModel):
    type: Literal["contains_any", "not_contains", "exact", "regex", "json_schema"]
    values: list[str] = Field(default_factory=list)
    value: str | None = None
    json_schema: dict[str, Any] | None = None

    @model_validator(mode="after")
    def has_required_fields(self) -> Check:
        if self.type in ("contains_any", "not_contains") and not self.values:
            raise ValueError(f"{self.type} needs a non-empty 'values' list")
        if self.type in ("exact", "regex") and self.value is None:
            raise ValueError(f"{self.type} needs 'value'")
        if self.type == "regex":
            try:
                re.compile(self.value or "")
            except re.error as exc:
                raise ValueError(f"invalid regex: {exc}") from exc
        if self.type == "json_schema":
            if self.json_schema is None:
                raise ValueError("json_schema needs 'json_schema'")
            Draft202012Validator.check_schema(self.json_schema)
        return self


class Case(StrictModel):
    id: str
    input: str
    checks: list[Check] = Field(min_length=1)


class EvalConfig(StrictModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    settings: Settings = Field(default_factory=Settings)
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> EvalConfig:
        ids = [case.id for case in self.cases]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate case ids: {', '.join(duplicates)}")
        return self


def load_config(path: Path) -> EvalConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return EvalConfig.model_validate(data)
