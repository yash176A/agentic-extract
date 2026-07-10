"""Graph orchestration overhead benchmark.

Measures documents per second through the full compiled graph with the
rule backend, plus the cost of the retry cycle on escalating documents.
Backend latency with a real LLM dominates in production; this isolates
what the orchestration itself costs. Rerun locally:

    PYTHONPATH=src python benchmark/run_benchmark.py
"""

from __future__ import annotations

import platform
import time

from agentic_extract.backends import RuleBackend
from agentic_extract.graph import build_graph

CLEAN = """Invoice INV-2041
Total: $1,250.50 USD
Due date: 2026-08-01"""

ESCALATING = """Invoice INV-7
Total: $999.99
Due whenever"""

N = 2_000


def timed(graph, document: str) -> float:
    start = time.perf_counter()
    for _ in range(N):
        graph.invoke({"document": document})
    return time.perf_counter() - start


def main() -> None:
    graph = build_graph(RuleBackend())
    graph.invoke({"document": CLEAN})  # warm up
    print(f"host: {platform.machine()}, python {platform.python_version()}")
    print(f"documents per case: {N}\n")
    print(f"{'path':>28} {'total s':>8} {'docs/s':>8} {'ms/doc':>8}")
    for label, doc in [
        ("clean (3 nodes, no retry)", CLEAN),
        ("escalating (full retry loop)", ESCALATING),
    ]:
        elapsed = timed(graph, doc)
        print(f"{label:>28} {elapsed:>8.2f} {N / elapsed:>8.0f} "
              f"{elapsed / N * 1000:>8.2f}")


if __name__ == "__main__":
    main()
