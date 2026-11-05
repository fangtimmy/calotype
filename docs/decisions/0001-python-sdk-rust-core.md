# ADR 0001: Python SDK with a Rust Core

- Status: Accepted
- Date: 2026-11-05

## Context

The primary user of the library is an AI-generated Python program. The engine must
also support a typed, free-form image graph, RAW processing, GPU execution, and
cross-platform distribution.

A pure Python core would make image transport, graph compilation, resource
lifetime, and GPU integration more complex and slower. A Rust-only public API
would make AI-authored scripts less ergonomic and reduce access to the Python
ecosystem.

## Decision

Use a Rust engine embedded into Python through PyO3.

- Python is the only public API.
- Rust owns image processing, graph evaluation, color management, decoding, and
  GPU resources.
- The native binding is thin and releases the GIL during long operations.
- Full pixel buffers are not transported through Python by default.

## Consequences

Positive:

- One public contract for scripts and future adapters.
- GPU and memory performance close to native Rust.
- Strong typing and resource safety in the core.
- Cross-platform wheel distribution is possible with `maturin` and PyO3.

Negative:

- Native build and wheel matrix add release work.
- Debugging crosses a language boundary.
- The Python package cannot be installed as a pure-Python wheel.

These costs are accepted because the alternative compromises the core
requirements.
