import json

import pytest

from agentic_extract.backends import LLMBackend, RuleBackend
from agentic_extract.graph import run
from agentic_extract.state import MAX_RETRIES
from agentic_extract.validator import validate

GOOD_INVOICE = """Invoice INV-2041
Total: $1,250.50 USD
Due date: 2026-08-01"""

GOOD_TICKET = """Ticket TCK-9917
Severity: HIGH
Summary: checkout intermittently returns 502 under load"""

BROKEN_INVOICE = """Invoice INV-7
Total: $999.99
Due whenever"""


class ScriptedBackend:
    """Returns queued responses in order; records received feedback.

    Simulates an LLM that fails on the first attempt and corrects
    itself when given validator feedback, letting us test the retry
    cycle deterministically.
    """

    name = "scripted"

    def __init__(self, responses):
        self._responses = list(responses)
        self.feedback_seen = []

    def extract(self, document, fields, feedback):
        self.feedback_seen.append(list(feedback))
        return self._responses.pop(0)


class TestRouting:
    def test_valid_invoice_extracts_first_pass(self):
        result = run(GOOD_INVOICE, RuleBackend())
        assert result["status"] == "extracted"
        assert result["extraction"]["invoice_number"] == "INV-2041"
        assert result["extraction"]["total_amount"] == "1250.50"
        assert result["retries"] == 0

    def test_valid_ticket_extracts_first_pass(self):
        result = run(GOOD_TICKET, RuleBackend())
        assert result["status"] == "extracted"
        assert result["extraction"]["severity"] == "high"

    def test_unknown_document_routes_to_unsupported(self):
        result = run("A grocery list: eggs, milk, bread.", RuleBackend())
        assert result["status"] == "unsupported"
        assert "extraction" not in result

    def test_unfixable_document_escalates(self):
        result = run(BROKEN_INVOICE, RuleBackend())
        assert result["status"] == "escalated"
        assert result["retries"] == MAX_RETRIES
        assert any("missing required field" in e for e in result["validation_errors"])


class TestCorrectionLoop:
    def test_backend_receives_feedback_and_recovers(self):
        bad = {"invoice_number": "INV-2041", "total_amount": "$1,250.50"}
        good = {
            "invoice_number": "INV-2041",
            "total_amount": "1250.50",
            "currency": "USD",
            "due_date": "2026-08-01",
        }
        backend = ScriptedBackend([bad, good])
        result = run(GOOD_INVOICE, backend)
        assert result["status"] == "extracted"
        assert result["retries"] == 1
        # First call has no feedback; second call carries validator errors.
        assert backend.feedback_seen[0] == []
        assert any("total_amount" in e for e in backend.feedback_seen[1])
        assert any("missing required field" in e for e in backend.feedback_seen[1])

    def test_persistently_bad_backend_escalates_after_max_retries(self):
        bad = {"invoice_number": "INV-2041"}
        backend = ScriptedBackend([bad] * (MAX_RETRIES + 1))
        result = run(GOOD_INVOICE, backend)
        assert result["status"] == "escalated"
        assert len(backend.feedback_seen) == MAX_RETRIES + 1

    def test_trace_records_every_agent_step(self):
        result = run(GOOD_INVOICE, RuleBackend())
        assert result["trace"][0] == "classify: invoice"
        assert result["trace"][-1] == "validate: ok"


class TestValidator:
    def test_clean_extraction_passes(self):
        errors = validate(
            "invoice",
            {
                "invoice_number": "INV-1",
                "total_amount": "10.00",
                "currency": "USD",
                "due_date": "2026-01-01",
            },
        )
        assert errors == []

    @pytest.mark.parametrize(
        "field,value,fragment",
        [
            ("total_amount", "-5", "not a plain decimal"),
            ("total_amount", "1,000", "not a plain decimal"),
            ("currency", "usd", "ISO code"),
            ("due_date", "01/01/2026", "ISO date"),
        ],
    )
    def test_invoice_rules(self, field, value, fragment):
        extraction = {
            "invoice_number": "INV-1",
            "total_amount": "10.00",
            "currency": "USD",
            "due_date": "2026-01-01",
        }
        extraction[field] = value
        errors = validate("invoice", extraction)
        assert any(fragment in e for e in errors)

    def test_unexpected_field_is_flagged(self):
        errors = validate("support_ticket", {"ticket_id": "TCK-1", "mood": "grumpy"})
        assert any("unexpected field 'mood'" in e for e in errors)


class TestLLMBackend:
    def test_parses_json_and_stringifies(self):
        backend = LLMBackend(lambda p: '{"total_amount": 12.5}')
        result = backend.extract("doc", [("total_amount", "d")], [])
        assert result == {"total_amount": "12.5"}

    def test_feedback_is_injected_into_prompt(self):
        prompts = []

        def fake(prompt):
            prompts.append(prompt)
            return "{}"

        LLMBackend(fake).extract("doc", [("x", "d")], ["field 'x': bad"])
        assert "previous attempt failed validation" in prompts[0]
        assert "field 'x': bad" in prompts[0]

    def test_non_object_json_raises(self):
        backend = LLMBackend(lambda p: "[1, 2, 3]")
        with pytest.raises(ValueError, match="non-object"):
            backend.extract("doc", [("x", "d")], [])

    def test_markdown_fences_stripped(self):
        backend = LLMBackend(lambda p: '```json\n{"x": "1"}\n```')
        assert backend.extract("doc", [("x", "d")], []) == {"x": "1"}

    def test_invalid_json_raises(self):
        backend = LLMBackend(lambda p: "sure, here you go:")
        with pytest.raises(json.JSONDecodeError):
            backend.extract("doc", [("x", "d")], [])
