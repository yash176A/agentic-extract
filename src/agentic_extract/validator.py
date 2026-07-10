"""Deterministic validation of extraction attempts.

The validator is the quality gate of the graph and is intentionally not
an LLM: an extraction pipeline where the model grades its own homework
converges on confident garbage. Every rule here is checkable, and every
error message is specific enough to serve as correction feedback for
the next extraction attempt. See ADR 0002.
"""

from __future__ import annotations

import datetime
import re

from .state import SCHEMAS

_SEVERITIES = {"low", "medium", "high", "critical"}
_CURRENCY = re.compile(r"^[A-Z]{3}$")
_AMOUNT = re.compile(r"^\d+(\.\d{1,2})?$")


def validate(doc_type: str, extraction: dict[str, str]) -> list[str]:
    """Return a list of human-readable errors; empty means valid."""
    errors = []
    expected = {name for name, _ in SCHEMAS[doc_type]}

    for missing in sorted(expected - extraction.keys()):
        errors.append(f"missing required field '{missing}'")
    for unexpected in sorted(extraction.keys() - expected):
        errors.append(f"unexpected field '{unexpected}' not in schema")

    checks = {
        "total_amount": _check_amount,
        "currency": _check_currency,
        "due_date": _check_date,
        "severity": _check_severity,
        "summary": _check_summary,
    }
    for field, value in extraction.items():
        if field in expected and field in checks:
            error = checks[field](value)
            if error:
                errors.append(f"field '{field}': {error}")
    return errors


def _check_amount(value: str) -> str | None:
    if not _AMOUNT.match(value):
        return f"'{value}' is not a plain decimal (no symbols or thousands separators)"
    if float(value) <= 0:
        return "amount must be positive"
    return None


def _check_currency(value: str) -> str | None:
    if not _CURRENCY.match(value):
        return f"'{value}' is not a three letter uppercase ISO code"
    return None


def _check_date(value: str) -> str | None:
    try:
        datetime.date.fromisoformat(value)
    except ValueError:
        return f"'{value}' is not a valid ISO date (YYYY-MM-DD)"
    return None


def _check_severity(value: str) -> str | None:
    if value not in _SEVERITIES:
        return f"'{value}' is not one of {sorted(_SEVERITIES)}"
    return None


def _check_summary(value: str) -> str | None:
    if len(value.split()) < 3:
        return "summary must be at least three words"
    return None
