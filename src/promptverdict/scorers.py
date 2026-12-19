"""Deterministic pass/fail checks on a model's answer."""

from __future__ import annotations

import json
import re

from jsonschema import Draft202012Validator

from .config import Case, Check


def normalise(text: str) -> str:
    """Ignore case, curly quotes and spacing, which rarely matter."""
    text = text.replace("\u2019", "'").replace("\u202f", " ").replace("\u00a0", " ")
    return " ".join(text.lower().split())


def contains(text: str, value: str) -> bool:
    """Match whole words, so that '5 days' is not found inside '15 days'."""
    pattern = r"(?<!\w)" + re.escape(normalise(value)) + r"(?!\w)"
    return re.search(pattern, normalise(text)) is not None


def run_check(check: Check, output: str) -> bool:
    if check.type == "contains_any":
        return any(contains(output, value) for value in check.values)
    if check.type == "not_contains":
        return not any(contains(output, value) for value in check.values)
    if check.type == "exact":
        return normalise(output) == normalise(check.value or "")
    if check.type == "regex":
        return re.search(check.value or "", output, re.IGNORECASE) is not None
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return False
    return Draft202012Validator(check.json_schema).is_valid(parsed)


def passes(case: Case, output: str) -> bool:
    """A sample passes only if every check passes."""
    return all(run_check(check, output) for check in case.checks)
