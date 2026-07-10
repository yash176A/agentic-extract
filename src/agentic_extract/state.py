"""Shared graph state and extraction schemas.

The state is the single channel of inter-agent communication: every
node reads what it needs and returns only the keys it changes. Keeping
it a typed dict (rather than loose kwargs) means routing bugs surface
as type errors, not silent misbehavior.
"""

from __future__ import annotations

from typing import Literal, TypedDict

MAX_RETRIES = 2

DocumentType = Literal["invoice", "support_ticket", "unknown"]

# Field specs per document type: (field_name, human description).
# The planner selects one of these; the extractor must fill it; the
# validator enforces it. One source of truth for all three agents.
SCHEMAS: dict[str, list[tuple[str, str]]] = {
    "invoice": [
        ("invoice_number", "alphanumeric identifier, e.g. INV-2041"),
        ("total_amount", "decimal number without currency symbol"),
        ("currency", "three letter ISO code, e.g. USD"),
        ("due_date", "ISO date YYYY-MM-DD"),
    ],
    "support_ticket": [
        ("ticket_id", "identifier, e.g. TCK-9917"),
        ("severity", "one of: low, medium, high, critical"),
        ("summary", "one sentence issue summary"),
    ],
}


class PipelineState(TypedDict, total=False):
    document: str
    doc_type: DocumentType
    extraction: dict[str, str]
    validation_errors: list[str]
    retries: int
    status: Literal["extracted", "escalated", "unsupported"]
    trace: list[str]
