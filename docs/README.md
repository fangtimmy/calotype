# Documentation

This directory defines the project contracts. The code follows the documents, not
the other way around.

## Start here

1. [Installation](install.md)
2. [Public Python API](public-api.md)
3. [Typed image graph](node-graph.md)
4. [Color management](color.md)
5. [RAW and decoded image ingestion](raw.md)
6. [Inspection and scopes](inspection.md)
7. [Geometry and coordinate frames](geometry.md)
8. [Architecture](architecture.md)

## Why these boundaries exist

The engine must serve arbitrary users, cameras, image formats, and supported
platforms. A local test corpus is useful for finding real problems, but it is not
allowed to define the product's data model.

The following rules apply throughout the documentation:

- A camera model is never a public API dimension.
- A RAW file extension is never the only format detector.
- A platform name never selects a separate renderer implementation.
- A working color space is explicit metadata, not an implicit global default.
- An operation is never inserted into a hidden pipeline because "that is the
  usual order."
- An implementation detail is promoted to the public API only when it is
  useful across multiple formats, cameras, and users.

## Document map

| Document | Purpose |
| --- | --- |
| [install.md](install.md) | Installation, supported platforms, and the first SDK version |
| [formats.md](formats.md) | Supported input and output formats |
| [color-policy.md](color-policy.md) | Release-facing color policy summary |
| [troubleshooting.md](troubleshooting.md) | Common installation and decode failures |
| [architecture.md](architecture.md) | System layers, ownership, lifecycle, and dependency direction |
| [public-api.md](public-api.md) | Python SDK contract and error model |
| [node-graph.md](node-graph.md) | Free-form typed DAG model, evaluation, caches, and serialization |
| [color.md](color.md) | Color spaces, transforms, precision, and output policy |
| [inspection.md](inspection.md) | GPU scope and patch semantics, analysis spaces, and limits |
| [raw.md](raw.md) | Format-independent RAW metadata, decoding, demosaicing, and profiles |
| [geometry.md](geometry.md) | Crop, rotate, scale, node-local execution, and explicit mask frames |
| [gpu.md](gpu.md) | GPU resource model, portability rules, and performance targets |
| [testing.md](testing.md) | Correctness, portability, RAW coverage, and benchmark strategy |
| [roadmap.md](roadmap.md) | Product phases and capability-level exit criteria |
| [../PLAN.md](../PLAN.md) | The only authoritative execution queue and current batch |

## Decision records

- [ADR 0001: Python SDK with a Rust core](decisions/0001-python-sdk-rust-core.md)
- [ADR 0002: wgpu as the GPU boundary](decisions/0002-wgpu.md)
- [ADR 0003: Free-form typed image DAG](decisions/0003-typed-dag.md)
- [ADR 0004: No UI, CLI, or protocol in the engine](decisions/0004-no-ui-cli-or-protocol-core.md)
- [ADR 0005: Decoder boundary and profile data](decisions/0005-decoder-boundary.md)
- [ADR 0006: rawler as the initial RAW decoder](decisions/0006-rawler-decoder.md)
- [ADR 0007: Project license and wheel matrix](decisions/0007-licensing-and-wheel-matrix.md)

## Documentation status

The first SDK release is `0.1.0` (`calotype.__version__`). These documents
describe implemented behavior, not future APIs. Numeric performance targets are
engineering goals; the enforced benchmark budgets are listed in
[testing.md](testing.md#9-performance-benchmarks).
