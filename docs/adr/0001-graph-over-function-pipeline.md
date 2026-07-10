# ADR 0001: LangGraph state machine over a plain function pipeline

Status: Accepted

## Context

Classify, extract, validate could be three function calls in a row. The
question is what the retry loop and the escalation path do to that
shape, and whether a graph library earns its dependency weight.

## Decision

Model the pipeline as a LangGraph StateGraph with conditional edges and
a cycle from validate back to extract.

## Rationale

1. The cycle is first-class. Retry-with-feedback as a while loop inside
   a function hides the control flow that matters most; as an edge, it
   is visible in the graph definition, in the trace, and in tests that
   assert on routing decisions directly.
2. Typed shared state is the agent contract. Every node declares what
   it reads and returns only what it changes, which is what keeps four
   agents from turning into one function with twelve arguments.
3. Room to grow without rework. Checkpointing, human-in-the-loop
   interrupts before escalation, and per-node streaming are LangGraph
   features this design can adopt without restructuring.

## Trade-offs accepted

LangGraph brings langchain-core with it, a nontrivial dependency for a
small pipeline, and orchestration costs roughly 1.7 ms per clean
document on the benchmark machine. Both are irrelevant next to LLM
backend latency in any real deployment, but a pure-stdlib pipeline
would beat this project on cold start.
