# Roadmap

This document defines product capabilities and phase-level exit criteria. The
authoritative implementation order and batch acceptance details live in
[`PLAN.md`](../PLAN.md).

## Guiding rule

Build one vertical slice through the final architecture. Do not begin with a
temporary fixed Python pipeline and plan to replace it later.

Every phase must preserve:

- Python SDK as the only public surface.
- Free-form typed graph as the editing model.
- Explicit color spaces.
- One cross-platform GPU path.
- No camera- or platform-specific public API.

## Phase 0: Contracts

Deliverables:

- Architecture and ADRs.
- Public SDK shape.
- Graph schema draft.
- Color and input boundaries.
- Test and performance policy.
- Empty Git history with the old implementation preserved on `main`.

Exit criteria:

- No unresolved contradiction between documents.
- No decision depends on one camera, file format, or operating system.

## Phase 1: Native foundation

Deliverables:

- Rust workspace and Python package.
- PyO3 extension built with `maturin`.
- `uv`-managed Python development environment.
- `Engine`, `Graph`, `Node`, and `RenderResult` skeleton.
- `wgpu` initialization and adapter diagnostics.
- Synthetic 16-bit source image with `RGBA32Float` GPU intermediates.
- Exposure and output-transform nodes.
- JPEG/PNG preview export.
- Python type stubs and one executable example.

Exit criteria:

- Same source runs on macOS and Linux.
- Pixels remain on the GPU between graph nodes.
- No CLI, REPL, web server, or hidden pipeline.
- A one-node graph and a branched two-node graph render correctly.

## Phase 2: Graph and color core

Deliverables:

- Typed ports and validation.
- Graph serialization and loading.
- Topological compilation and dead-branch pruning.
- Node cache and invalidation.
- Linear Rec.2020 working space.
- sRGB and Display P3 output transforms.
- 1D curves and 3D LUT nodes.
- Histogram, clipping, and sampled-patch analysis.
- CPU reference implementation for conformance tests.

Exit criteria:

- Arbitrary node order and branching work.
- Cache correctness tests pass.
- Preview and full-resolution spatial behavior are documented and tested.

## Phase 3: General input and RAW

Deliverables:

- Content-based format probing.
- Normalized input metadata.
- Encoded image support for JPEG, PNG, and TIFF with built-in profile handling.
- RAW decoder boundary.
- rawler pinned to an exact version as the only RAW decoder.
- Bayer CFA and LinearRaw paths.
- Dynamic black/white levels and active-area handling.
- Camera profile data lookup.
- Missing-profile and unsupported-format errors.
- Explicit failure for unsupported ICC profiles.
- Multi-manufacturer test fixtures.

Exit criteria:

- At least two camera families decode through the same graph.
- No camera model appears in node or renderer code.
- A new profile or decoder does not change graph serialization.

## Phase 4: Grading and masks

Deliverables:

- Exposure, tone curve, contrast, black/white point.
- White balance/chromatic adaptation.
- HSL or OKLCH selective color.
- Three-way grading.
- Mask generators and imported masks.
- Blend/composite nodes.
- Blur, clarity, texture, sharpen, and noise-reduction nodes.
- Geometry and crop nodes.
- Optional semantic-mask provider boundary.

Exit criteria:

- Branching and local adjustments work in one DAG.
- Mask and spatial operations are tile-safe.
- Preview and export use the same graph semantics.

## Phase 5: Performance and portability

Deliverables:

- Resource budgeting and eviction.
- Tiled execution for large images.
- Pass fusion where semantics permit.
- Cross-platform conformance suite.
- Performance benchmark suite.
- Device-loss and out-of-memory handling.
- Wheel builds for primary macOS and Linux targets.

Exit criteria:

- Performance targets are met on named hardware profiles.
- Cross-platform output is within tolerance.
- No platform-specific renderer branch exists.

## Phase 6: Optional adapters

Possible deliverables:

- MCP server built on the Python SDK.
- Higher-level Python convenience helpers.
- Batch orchestration helpers.
- Optional format/profile packs.

Adapters call the SDK. They do not change the engine.

## Explicitly deferred

- Web UI.
- Desktop GUI.
- CLI as a second public product.
- Long-running editing server.
- Arbitrary Python pixel callbacks.
- Camera-specific public parameters.
- Per-platform renderer implementations.
- A full plugin ABI before the node schema is stable.
