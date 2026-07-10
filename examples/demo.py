"""Run three documents through the pipeline with the offline rule
backend and print each agent trace.

    PYTHONPATH=src python examples/demo.py
"""

from agentic_extract.backends import RuleBackend
from agentic_extract.graph import run

DOCUMENTS = {
    "clean invoice": """Invoice INV-2041
Total: $1,250.50 USD
Due date: 2026-08-01""",
    "malformed invoice": """Invoice INV-7
Total: $999.99
Due whenever""",
    "support ticket": """Ticket TCK-9917
Severity: HIGH
Summary: checkout intermittently returns 502 under load""",
}


def main() -> None:
    backend = RuleBackend()
    for label, document in DOCUMENTS.items():
        result = run(document, backend)
        print(f"=== {label} -> {result['status']}")
        for step in result["trace"]:
            print(f"    {step}")
        if result["status"] == "extracted":
            for field, value in sorted(result["extraction"].items()):
                print(f"    {field} = {value}")
        elif result["status"] == "escalated":
            for error in result["validation_errors"]:
                print(f"    unresolved: {error}")
        print()


if __name__ == "__main__":
    main()
