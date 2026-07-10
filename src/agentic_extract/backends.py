"""Extraction backends.

The extractor agent delegates the actual field extraction to a backend
behind a two-method protocol. RuleBackend is deterministic and ships
with the project so the whole graph runs offline; LLMBackend wraps any
caller-supplied completion function, keeping credentials out of this
library entirely (same pattern for tests: a scripted fake backend).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Protocol


class ExtractionBackend(Protocol):
    name: str

    def extract(
        self,
        document: str,
        fields: list[tuple[str, str]],
        feedback: list[str],
    ) -> dict[str, str]: ...


class RuleBackend:
    """Regex extraction for the two built-in document types.

    Deliberately naive by design: it demonstrates the pipeline offline
    and gives the validator something real to reject when documents are
    malformed. It ignores feedback because rules cannot learn; the
    retry loop still exercises correctly because the validator either
    passes the same output or escalates after MAX_RETRIES.
    """

    name = "rules"

    _PATTERNS = {
        "invoice_number": re.compile(r"\b(INV-\d+)\b"),
        "total_amount": re.compile(r"(?:total|amount)[:\s]*\$?([\d,]+\.?\d*)", re.I),
        "currency": re.compile(r"\b(USD|EUR|GBP|INR|JPY)\b"),
        "due_date": re.compile(r"due(?:\s+date)?[:\s]*(\d{4}-\d{2}-\d{2})", re.I),
        "ticket_id": re.compile(r"\b(TCK-\d+)\b"),
        "severity": re.compile(r"severity[:\s]*(low|medium|high|critical)", re.I),
        "summary": re.compile(r"summary[:\s]*(.+?)(?:\n|$)", re.I),
    }

    def extract(
        self,
        document: str,
        fields: list[tuple[str, str]],
        feedback: list[str],
    ) -> dict[str, str]:
        del feedback  # rules cannot act on it; see docstring
        result = {}
        for name, _description in fields:
            match = self._PATTERNS[name].search(document)
            if match:
                value = match.group(1).strip()
                if name == "total_amount":
                    value = value.replace(",", "")
                if name == "severity":
                    value = value.lower()
                result[name] = value
        return result


_EXTRACT_PROMPT = """Extract the following fields from the document.

Fields:
{fields}

{feedback_block}Document:
{document}

Respond with ONLY a JSON object mapping field names to string values.
Omit fields you cannot find. Do not invent values."""


class LLMBackend:
    """Wraps a caller-supplied completion callable.

    On retry, validator feedback is injected into the prompt, which is
    what makes the correction loop meaningful with a real model.
    """

    name = "llm"

    def __init__(self, complete: Callable[[str], str]) -> None:
        self._complete = complete

    def extract(
        self,
        document: str,
        fields: list[tuple[str, str]],
        feedback: list[str],
    ) -> dict[str, str]:
        feedback_block = ""
        if feedback:
            feedback_block = (
                "Your previous attempt failed validation:\n- "
                + "\n- ".join(feedback)
                + "\nFix these issues.\n\n"
            )
        prompt = _EXTRACT_PROMPT.format(
            fields="\n".join(f"- {n}: {d}" for n, d in fields),
            feedback_block=feedback_block,
            document=document,
        )
        raw = self._complete(prompt)
        cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError(f"Backend returned non-object JSON: {parsed!r}")
        return {str(k): str(v) for k, v in parsed.items()}
