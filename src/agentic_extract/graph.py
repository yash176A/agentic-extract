"""The extraction graph.

Four agents communicate through shared typed state:

  classify   determine document type, select the extraction schema
  extract    fill the schema via the configured backend
  validate   deterministic schema and business-rule checks
  escalate   terminal node for documents that exhaust retries

The interesting edge is validate's conditional routing: success ends
the run, failure loops back to extract with the validator's errors as
correction feedback, and exhausted retries escalate to a human queue.
The cycle is the reason this is a graph and not a function pipeline
(ADR 0001).
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from .backends import ExtractionBackend
from .state import MAX_RETRIES, SCHEMAS, PipelineState


def _classify(state: PipelineState) -> PipelineState:
    document = state["document"].lower()
    if "invoice" in document or "inv-" in document:
        doc_type = "invoice"
    elif "ticket" in document or "tck-" in document:
        doc_type = "support_ticket"
    else:
        doc_type = "unknown"
    trace = state.get("trace", []) + [f"classify: {doc_type}"]
    return {"doc_type": doc_type, "retries": 0, "trace": trace}


def _make_extract(backend: ExtractionBackend):
    def _extract(state: PipelineState) -> PipelineState:
        fields = SCHEMAS[state["doc_type"]]
        feedback = state.get("validation_errors", [])
        extraction = backend.extract(state["document"], fields, feedback)
        attempt = state.get("retries", 0) + (1 if feedback else 0)
        trace = state.get("trace", []) + [
            f"extract[{backend.name}] attempt {attempt + 1}: "
            f"{len(extraction)}/{len(fields)} fields"
        ]
        return {"extraction": extraction, "retries": attempt, "trace": trace}

    return _extract


def _validate(state: PipelineState) -> PipelineState:
    errors = validate_extraction(state)
    trace = state.get("trace", []) + [
        f"validate: {'ok' if not errors else f'{len(errors)} error(s)'}"
    ]
    result: PipelineState = {"validation_errors": errors, "trace": trace}
    if not errors:
        result["status"] = "extracted"
    return result


def validate_extraction(state: PipelineState) -> list[str]:
    from .validator import validate

    return validate(state["doc_type"], state.get("extraction", {}))


def _escalate(state: PipelineState) -> PipelineState:
    trace = state.get("trace", []) + [
        f"escalate: {len(state.get('validation_errors', []))} unresolved error(s) "
        f"after {state.get('retries', 0)} retry(ies)"
    ]
    return {"status": "escalated", "trace": trace}


def _unsupported(state: PipelineState) -> PipelineState:
    trace = state.get("trace", []) + ["unsupported document type"]
    return {"status": "unsupported", "trace": trace}


def _route_after_classify(state: PipelineState) -> str:
    return "extract" if state["doc_type"] in SCHEMAS else "unsupported"


def _route_after_validate(state: PipelineState) -> str:
    if not state["validation_errors"]:
        return "done"
    if state.get("retries", 0) >= MAX_RETRIES:
        return "escalate"
    return "retry"


def build_graph(backend: ExtractionBackend):
    graph = StateGraph(PipelineState)
    graph.add_node("classify", _classify)
    graph.add_node("extract", _make_extract(backend))
    graph.add_node("validate", _validate)
    graph.add_node("escalate", _escalate)
    graph.add_node("unsupported", _unsupported)

    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify",
        _route_after_classify,
        {"extract": "extract", "unsupported": "unsupported"},
    )
    graph.add_edge("extract", "validate")
    graph.add_conditional_edges(
        "validate",
        _route_after_validate,
        {"done": END, "retry": "extract", "escalate": "escalate"},
    )
    graph.add_edge("escalate", END)
    graph.add_edge("unsupported", END)
    return graph.compile()


def run(document: str, backend: ExtractionBackend) -> PipelineState:
    """Run a single document through the pipeline."""
    return build_graph(backend).invoke({"document": document})
