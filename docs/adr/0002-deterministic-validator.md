# ADR 0002: Deterministic validator as the quality gate, never an LLM

Status: Accepted

## Context

Self-correcting agent loops need something to decide whether an
attempt succeeded. Many designs use a second LLM as a critic. The
failure mode is familiar: the critic shares the generator's blind
spots, grades confidently, and the loop converges on well-formatted
garbage.

## Decision

The validate node is pure code: schema presence checks plus per-field
business rules (ISO dates, ISO currency codes, positive plain-decimal
amounts, severity enums). Its error strings double as the correction
feedback injected into the next extraction prompt.

## Rationale

1. Ground truth exists here. Whether "1,250.50" is a plain decimal is
   not a judgment call; spending model tokens on it adds cost and
   nondeterminism for negative value.
2. The loop needs trustworthy termination. A deterministic gate means
   an extraction marked valid is valid by construction, and MAX_RETRIES
   bounds the worst case.
3. Feedback quality. Specific, mechanical error messages ("field
   'due_date': '01/01/2026' is not a valid ISO date") are better
   correction signals than a critic's prose.

## Trade-offs accepted

Rules cannot judge semantics: a syntactically valid summary that
misdescribes the ticket passes. That check belongs in an evaluation
harness sampling production traffic, not in the hot path deciding
retries.
