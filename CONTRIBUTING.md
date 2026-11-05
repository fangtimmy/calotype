# Contributing

The project is currently in its documentation-first rewrite. Read
[docs/architecture.md](docs/architecture.md) before proposing structural changes.

## Non-negotiable project rules

- Python is the only public SDK.
- The core is implemented in Rust behind PyO3.
- The graph is a free-form typed DAG.
- Color spaces are explicit.
- Camera models, file extensions, and operating systems do not define core APIs.
- There is no bundled UI, CLI, REPL, or protocol implementation.
- MCP and other adapters are external consumers of the SDK.
- New formats enter through decoder/profile boundaries.
- New operations enter through typed graph nodes.

## Generality checks

A change is not ready if it:

- Adds a branch for one camera model to a generic node or renderer.
- Requires changing the public API for a new RAW format.
- Requires a second renderer for one operating system.
- Treats one sample image as representative of all inputs.
- Relies on a fixed grading order in the engine.
- Silently changes color spaces, profiles, or precision.
- Copies full images through Python or through multiple CPU/GPU boundaries.

## Design process

- Update or add documentation before large implementation changes.
- Record decisions that affect public API, graph semantics, color, GPU
  portability, or decoder boundaries as ADRs in `docs/decisions/`.
- Prefer extending an existing boundary over adding a new protocol or subsystem.
- Do not add a plugin ABI, remote service, or UI before the core contracts are
  stable.

## Testing

All behavior changes require tests at the lowest layer that proves the behavior.

- Core color and math: synthetic unit tests.
- Graph behavior: graph integration tests.
- Format support: decoder and profile fixtures.
- GPU behavior: reference comparison and cross-platform conformance.
- Public API: Python contract tests.

Large private camera collections may be used for verification but must not be
required for generic unit tests.

## Code and tooling

The implementation stack is:

- Rust for the engine.
- `wgpu` and WGSL for GPU work.
- PyO3 and `maturin` for the Python extension.
- `uv` for Python environments and packaging.

Expected checks once implementation begins:

- `cargo fmt --check`
- `cargo clippy`
- Rust tests
- Python tests
- Graph serialization and cross-platform conformance tests

Do not introduce a web toolchain, command-line parser, or agent protocol into the
core without an accepted ADR.

## License

No license has been selected. Do not assume that an external contribution may be
redistributed until the project license and contributor policy are defined.
