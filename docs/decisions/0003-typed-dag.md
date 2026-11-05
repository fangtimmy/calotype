# ADR 0003: Free-Form Typed Image DAG

- Status: Accepted
- Date: 2026-11-05

## Context

A fixed pipeline is easy to implement but constrains grading order, local
adjustments, compositing, and future features. A node graph provides freedom but
can become an undefined scripting runtime if its types and invariants are weak.

## Decision

Use a typed directed acyclic graph.

- Nodes have typed image, mask, LUT, and scalar ports.
- Graph topology is user-defined.
- Operations are pure and deterministic.
- Outputs are explicit.
- The engine compiles and caches the graph but does not insert hidden grading
  stages.
- Serialization is deterministic and schema-versioned.

## Consequences

Positive:

- Arbitrary order, branching, local adjustments, and multiple outputs.
- Clear cache and dependency boundaries.
- Future operations can be added without changing a central pipeline.
- Presets become portable graphs rather than parameter blobs tied to a stage
  order.

Negative:

- Graph validation and compilation are more complex than a fixed pipeline.
- AI-authored scripts can create invalid or unnecessarily complex graphs.
- Color-space and resolution semantics require strict port metadata.

The engine mitigates these costs with typed constructors, precise errors, cache
diagnostics, and a small built-in node set.
