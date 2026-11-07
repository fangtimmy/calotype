# Execution Plan

Updated: 2026-11-07
Branch: `rewrite/rust-core`

This file is the only authoritative implementation queue for calotype. The
roadmap defines product capabilities and phase-level exit criteria; this plan
defines what is implemented next, in what order, and how each batch is accepted.
`WORKSTATE.md` records only the latest completed batch and its evidence. No other
document may maintain a competing "next steps" list.

## Operating rules

- Treat B01-B12 as milestones. Numbered slices such as `B09.2` are the
  implementation batches and always execute in order.
- Execute adjacent slices in waves. A normal coding wave contains two slices;
  only a slice explicitly marked as double-sized in this plan occupies a wave
  by itself. Do not add a third slice when a wave finishes early.
- The active slice is the first incomplete slice in the active wave. The
  milestone status remains `Next` until its final wave closes it.
- A wave is complete only after both slices' exit criteria pass, affected
  public docs and Python stubs are updated, the wave diff is reviewed once, and
  one full portable gate passes. A milestone is marked complete only in the
  commit that closes its final wave.
- One accepted wave produces one cohesive, independently revertible commit.
  Split it into two commits only when both halves are genuinely independent and
  both have passed the wave gate.
- Public behavior is specified before or with its implementation. Tests use
  synthetic fixtures first; private RAW files are supplementary acceptance
  evidence, never product definitions.
- Do not add a compatibility layer for an API that has not shipped. Change the
  design directly while the SDK remains pre-1.0.
- Do not add a platform-specific renderer, camera condition, or hidden fallback
  to make one batch pass.
- Every new graph node must freeze its type/version, units, parameter bounds,
  color space, identity behavior, alpha behavior, non-finite-input policy, and
  out-of-range behavior before implementation. New pointwise nodes must not
  clamp intermediate values or silently change alpha.

## Delivery status

| ID | Milestone | Depends on | Status |
| --- | --- | --- | --- |
| B01 | Preview resolution and capability errors | baseline | Complete |
| B02 | Linux conformance and wheel build | B01 | Complete |
| B03 | Graph schema and persistence | B02 | Complete |
| B04 | Inspection and scopes | B03 | Complete |
| B05 | Cross-render caches and memory budget | B03 | Complete |
| B06 | Large-image tiled execution | B01, B05 | Complete |
| B07 | Encoded input and ICC handling | B02, B06 | Complete |
| B08 | LUTs, color transforms, and compositing | B03, B04 | Complete |
| B09 | Tone and color grading breadth | B08 | Complete |
| B10 | Spatial detail, masks, and geometry | B06, B09 | Complete |
| B11 | Conformance and performance suite | B02, B07, B10 | Complete |
| B12 | Release readiness | B11 | Complete |
| O01 | Optional adapters and helper packages | B12 | Deferred |
| O02 | Verified lens-correction packs | B12 | Deferred |

Statuses are `Next`, `Pending`, `Complete`, or `Blocked`. Exactly one incomplete
milestone may be `Next`; later milestones are promoted only after the current
milestone is accepted.

Active execution slice: none. B01-B12 are complete; O01 and O02 remain deferred.

## Milestone A: general execution core

The goal of B01-B07 is a correct, inspectable, persistent, and scale-aware engine
that can serve arbitrary users and inputs before expanding the creative node set.

### B01: Preview resolution and capability errors

Why:

- The current `long_edge` path renders the complete graph at source resolution
  and shrinks only the final image. This wastes work, aliases high-frequency
  content, and does not establish correct preview semantics for future spatial
  nodes.
- The renderer currently assumes default `wgpu` limits. Images must fail
  explicitly when no full-frame or tiled execution plan fits the adapter.

Scope:

- Separate graph definition resolution from render execution resolution.
- Downsample the source before graph execution when a smaller render is
  requested, then execute per-pixel nodes at the target preview resolution.
- Use an explicit, documented GPU resampling policy rather than the current
  four-pixel output sample.
- Preserve normalized mask coordinates, EXIF-oriented geometry, and
  resolution-independent spatial parameters.
- Query real adapter limits for texture dimensions, storage formats, filtering,
  and workgroup sizes. Add stable Python exceptions for unsupported capability
  and image-too-large cases.
- Add render diagnostics that report execution dimensions and the chosen
  resampling policy.

Exit criteria:

- A preview does not allocate full-resolution intermediate textures for the
  reachable graph.
- Masks remain aligned with image content at preview and full resolution.
- No final-only bilinear shrink remains.
- An image beyond the current device limit raises a typed, actionable error.
- Synthetic high-frequency, impulse, mask-edge, and branched-graph tests pass.
- The paired 2K benchmark improves materially without a visual regression.

### B02: Linux conformance and wheel build

Why:

- macOS/Linux is a core product requirement, but Linux has never executed the
  renderer.
- Format support and adapter limits must be proven by capabilities, not inferred
  from successful Metal execution.

Scope:

- Add a reproducible Linux build and test environment with a Vulkan-capable
  adapter; a software Vulkan implementation is acceptable for correctness.
- Run Rust, Clippy, Python, and a synthetic GPU render on Linux.
- Build and install the abi3 Python wheel on Linux and macOS.
- Compare deterministic synthetic renders across platforms with documented
  tolerance.
- Document named hardware profiles used for correctness and performance.

Exit criteria:

- macOS and Linux both pass the SDK and GPU smoke suites from the same source.
- No platform-specific renderer branch was introduced.
- Linux and macOS wheel artifacts install and render successfully.
- Any cross-backend difference is either within tolerance or explained by a
  documented capability rejection.

### B03: Graph schema and persistence

Why:

- AI-authored editing needs a durable artifact that can be saved, reviewed,
  diffed, reloaded, and used as the basis for caches.
- The current graph exists only as Python-visible native objects.

Scope:

- Define stable node type identifiers, implementation versions, port kinds, and
  named outputs.
- Serialize graph definitions deterministically without Python pointers,
  callbacks, temporary paths, or GPU identities.
- Bind source nodes by content hash and decoder/profile identity, then rebind
  them explicitly to opened sources when loading.
- Add `Graph` save/load and round-trip APIs to the Python SDK.
- Reject unknown schemas, node types, ports, and parameter fields with typed
  errors.
- Keep Image and Mask as the implemented ports now, while putting a port-kind
  discriminator in the schema so future Lut and Scalar values do not require
  reinterpreting existing documents.

Exit criteria:

- Byte-stable serialization passes for graphs with branches, multiple outputs,
  masks, and every implemented node type.
- Save/load produces an equivalent graph and render.
- Missing source bindings and unknown node versions fail clearly.
- Cache-safe canonical graph and node hashes are available to B05.

### B04: Inspection and scopes

Why:

- An AI-driven grading loop cannot make reliable decisions from only mean
  luminance and clipping percentages.
- Scopes and patches must be calculated without moving full-resolution pixels
  into Python.

Scope:

- Add RGB and luminance histograms with configurable bins.
- Add low/high percentiles, per-channel clipping, and sampled-patch statistics.
- Add waveform and vectorscope data for the final node and selected upstream
  points.
- Generate reductions on the GPU and return only bounded analysis arrays.
- Expose image and mask coverage summaries through the same analysis boundary.
- Add deterministic NumPy diagnostic views only where full image access is
  explicitly requested.

Exit criteria:

- Analytic synthetic images produce known histograms, percentiles, waveform
  bins, vectorscope bins, and patch values.
- Analysis remains bounded by a declared sample or bin limit.
- No normal scope operation reads a full-resolution image into Python.
- A real RAW grading loop can compare shadows, midtones, highlights, skin, sky,
  and neutral patches before and after each adjustment.

### B05: Cross-render caches and memory budget

Why:

- The current source cache avoids repeated uploads, but every render recomputes
  all intermediates.
- Interactive AI editing and repeated previews require graph-node and mask
  caches with correct invalidation and bounded memory.

Scope:

- Implement canonical render and node cache keys from B03.
- Cache decoded sources, intermediate image textures, masks, and final encoded
  previews according to the documented key rules.
- Add a configurable engine memory budget, accounting, LRU eviction, and pinned
  resources for the active render.
- Invalidate only the changed node and downstream dependents.
- Cache brush-generated masks independently of downstream grading edits.
- Make cache bypass a test/diagnostic option, never a second precision path.

Exit criteria:

- Changing one leaf parameter reuses unaffected upstream and sibling branches.
- An unchanged repeated preview is effectively cached and does not rerender the
  full graph.
- Eviction never changes output and respects the configured budget.
- Decoder, profile, shader manifest, render scale, and node-version changes
  invalidate the appropriate entries.
- Cache correctness tests compare cached and uncached renders within tolerance.

### B06: Large-image tiled execution

Why:

- Common high-resolution cameras can exceed one texture dimension or the memory
  available for full-frame intermediates.
- Tiling must be part of graph scheduling, not a special case for individual
  nodes.

Scope:

- Add node resolution and halo declarations to the graph/render plan.
- Select full-frame or tiled execution from image dimensions, graph reachability,
  adapter limits, and the memory budget.
- Allocate tile-local image and mask resources; source data may be uploaded in
  tiles without requiring a full-resolution GPU texture.
- Propagate halos through spatial nodes and clamp sampling to global image
  bounds.
- Stitch results for output and keep tile-local data out of the public API.
- Apply the planning model to the existing mask blur path instead of keeping a
  second mask-only scheduler.

Exit criteria:

- Synthetic images beyond the adapter's texture limit render successfully.
- Full-frame and tiled execution are equivalent within documented tolerance for
  per-pixel chains, branched masks, blur halos, image boundaries, and multiple
  outputs.
- Memory accounting stays within budget for all tile configurations.
- A real high-resolution RAW export completes without full-frame intermediate
  textures.

### B07: Encoded input and ICC handling

Why:

- Calotype currently opens RAW only, despite the public input contract covering
  ordinary photographic formats.
- Profile behavior must be explicit for both camera RAW and encoded images.

Scope:

- Add content-based probing across RAW, JPEG, PNG, and TIFF.
- Decode 8-bit and supported 16-bit encoded images into the same normalized
  source metadata and GPU path.
- Resolve built-in sRGB and Display P3 profiles and preserve embedded ICC where
  supported.
- Add explicit typed failures for ambiguous formats, unsupported ICC profiles,
  and files exceeding configured decode limits.
- Preserve orientation without treating embedded thumbnails as full images.
- Keep source dimensions and content hashes stable across formats.

Exit criteria:

- Extension/content disagreement is handled by content probing.
- Synthetic JPEG, PNG, TIFF, sRGB, Display P3, grayscale, alpha, and orientation
  fixtures render correctly.
- Unsupported ICC input fails explicitly rather than being silently assumed to
  be sRGB.
- The same graph serialization works for RAW and encoded sources.
- HEIF remains an explicit unsupported capability until a decoder can be added
  without changing graph semantics.

## Milestone B: grading breadth

The goal of B08-B10 is to cover the creative operations users expect from a
professional grading engine while preserving one shared GPU path and the same
free-form graph.

### B08: LUTs, color transforms, and compositing

Scope:

- Add typed Lut and Scalar ports and registered LUT resources.
- Add 1D curve/LUT and GPU-accelerated 3D LUT nodes.
- Load a documented LUT interchange format through a bounded parser.
- Add explicit color-space conversion nodes and profile-version metadata.
- Add opacity, blend modes, and compositing nodes that preserve alpha semantics.
- Add gamut-mapping and output dither policy where clipping would otherwise
  create avoidable artifacts.

Exit criteria:

- 1D and 3D LUT interpolation match reference data within tolerance.
- LUT/profile versions participate in serialization and cache keys.
- Blend modes are tile-safe, scale-safe, and deterministic.
- Out-of-gamut and clipping policy is documented and tested.

### B09: Tone and color grading breadth

Why:

- The current graph has useful technical primitives, but it still lacks the
  familiar tone and color controls required for general photographic grading.
- Adding overlapping aliases or helpers before their semantics are proven would
  freeze accidental complexity into the graph schema.

Frozen node set for B09:

- `tone.shadows`, `tone.highlights`, `tone.whites`, and `tone.blacks`, each with
  an amount in `-1..=1` and an exact identity at `0`. They share one GPU kernel
  but remain independent, freely orderable graph nodes.
- `tone.rgb_curve`, with independent red, green, and blue anchor sets. Each
  channel accepts 2-32 finite anchors with `0 <= x <= 1` and strictly increasing
  x. The curve operates on linear Rec.2020 channel values, uses piecewise-linear
  interpolation, and extends the first/last segments outside `0..1`, so
  highlights and negative values are not silently clipped. Curve outputs are
  not clamped.
- `color.hue_bands`, an eight-band OKLCh hue mixer with hue rotation, chroma
  scale, and lightness offset per band.
- `color.oklch_adjust`, a global OKLab/OKLCh adjustment with hue rotation,
  chroma scale, and lightness offset.
- `color.black_white_mix`, with normalized nonnegative Rec.2020 channel weights,
  a Rec.2020-luminance default, and alpha preserved.
- The existing `tone.log_curve` remains the luminance/EV curve. B09 does not add
  a second luminance curve or duplicate HSV/HSL and OKLCh control families.
  Vibrance and reusable graph-building helpers are explicitly outside B09.

Implementation waves:

- `B09.1` (Wave 1, complete): Freeze node identifiers, parameter schemas, units,
  bounds, identity values, extrapolation, alpha, non-finite, and out-of-range
  behavior in the design docs. Extract a shared pure-function WGSL color-math
  snippet for RGB and OKLab conversion, include its version in the shader
  manifest, and add the executable `common-grading-v1` benchmark scenario
  described below.
- `B09.2` (Wave 1, complete): Implement the four tone-zone nodes over one shared
  kernel. Define smooth log-luminance zone weights, preserve chromaticity by
  scaling RGB, leave alpha unchanged, and do not clip whites or blacks.
- `B09.3` (Wave 2, complete): Implement `tone.rgb_curve` with bounded per-channel
  anchor counts and an independent CPU reference evaluator used only by tests
  and documentation.
- `B09.4` (Wave 2, complete): Implement the shared OKLab path,
  `color.oklch_adjust`, and `color.hue_bands`. Freeze all eight band centers and
  wrap/feather behavior.
- `B09.5` (Wave 3, complete): Implement `color.black_white_mix`. A zero-weight vector is
  invalid; output RGB channels are identical and alpha is preserved.
- `B09.6` (Wave 3, complete): Arbitrary-order and branch-reuse coverage, the
  `grading-mask-chain-v3` fixture, performance scenarios, public docs/examples/
  stubs, the portable gate, macOS/Metal performance acceptance, Linux/Vulkan
  acceptance, and real-RAW acceptance are complete.

Exit criteria:

- Every frozen node has identity, parameter-range, analytic, serialization, node
  version, cache-invalidation, alpha, neutral-pixel, negative-value, `>1`
  highlight, and full-frame/tiled equivalence tests.
- Nodes compose in arbitrary order and any image branch may feed multiple
  outputs without hidden sequencing.
- `common-grading-v1` renders at a 2048-pixel long edge with pipeline warmup
  excluded. Seven-run medians report a cache-miss graph render under `100 ms`
  and a single-leaf-change render with upstream cache hits under `50 ms` on the
  named performance profile.
- The v3 conformance fixture covers the new nodes, branches, transparent alpha,
  negative values, and highlights above one, and remains within the documented
  macOS/Linux tolerance.
- No helper hides an undeletable fixed pipeline.

### B10: Spatial detail, masks, and geometry

Why:

- Spatial operations introduce real halos, sampling policies, and coordinate
  transforms. Combining them with imported masks and geometry in one commit
  would make failures difficult to isolate.

Implementation waves:

- `B10.1` (Wave 1, Complete): Freeze and implement the spatial-filter set. Start with
  separable Gaussian blur as the halo foundation, then implement one
  parameterized local contrast/unsharp node rather than separate clarity and
  texture aliases. Implement noise reduction only with one documented
  edge-aware algorithm. Every filter declares a normalized radius, halo,
  border policy, and exact identity.
- `B10.2` (Wave 1, Complete): Add imported raster masks as content-addressed typed Mask
  resources with explicit bind-on-load behavior, grayscale/alpha
  interpretation, and orientation normalization. Benchmark the current
  1024-point brush before choosing bounded segment indexing or cached
  rasterization; optimize only if the agreed interactive budget is missed.
- `B10.3` (Wave 2, double-sized, Complete): Write the geometry contract first, including
  output dimensions, origin, crop coordinates, rotation bounds, resampling,
  border behavior, and preview/export scaling. Then implement crop, rotate, and
  scale on definition geometry while preserving the separate execution geometry
  used by tiling. Masks bind to an explicit image coordinate frame; a mask used
  across geometry must pass through an explicit transform node rather than being
  resampled implicitly.

Exit criteria:

- Every spatial node is tile-safe, declares its halo, and shares one
  preview/export semantic. Impulse, high-frequency, edge-preservation,
  boundary, and full-frame/tiled tests pass.
- Imported masks have deterministic content hashes, cache identity,
  serialization bindings, and explicit mismatch errors.
- A 1024-point brush meets the agreed interactive budget without regressing
  short strokes.
- Crop, rotate, scale, and explicit mask transforms compose without coordinate
  drift. EXIF orientation remains an ingestion normalization and is not applied
  twice by graph geometry.
- Synthetic high-frequency, edge, halo, alpha, and geometry fixtures pass.

Verified lens correction moves to `O02`; it is not part of B10 until a decoder
provides a real distortion model and calibration metadata.

## Milestone C: verification and release

### B11: Conformance and performance suite

Implementation waves:

- `B11.1` (Wave 1, Complete): Add independent per-node CPU reference evaluators for the
  grading, spatial, and geometry nodes already shipped, plus a small set of
  fixed composition oracles. These are test/documentation references only; they
  must not grow into a second general-purpose CPU DAG renderer with scheduling,
  masks, caches, or color management.
- `B11.2` (Wave 1, Complete): Add golden cross-platform conformance cases and documented
  tolerances, then add versioned benchmark scenarios covering decode, 2K
  preview, cache hit, parameter change, tiled export, readback, and encode.
- `B11.3` (Wave 2, Complete): Add fuzz targets for file probing, metadata, graph JSON,
  ICC, and LUT parsing. Untrusted input must not panic across the native
  boundary.
- `B11.4` (Wave 2, Complete): Add device-loss and out-of-memory behavior tests where the
  backend permits deterministic simulation.

Scope:

- Add independent per-node CPU reference evaluators and a small number of fixed
  composition oracles. Do not build a second general-purpose CPU DAG renderer
  that duplicates scheduling, masks, caching, or color management.
- Add golden cross-platform conformance cases and documented tolerances.
- Add versioned benchmark scenarios covering decode, 2K preview, cache hit,
  parameter change, tiled export, readback, and encode.
- Validate the 24 MP export target and the repeated-preview target on named
  hardware profiles.
- Add fuzz targets for file probing, metadata, graph JSON, ICC, and LUT parsing.
- Add device-loss and out-of-memory behavior tests where the backend permits
  deterministic simulation.

Exit criteria:

- CPU/GPU and macOS/Linux comparisons are within tolerance.
- Every performance target in `docs/gpu.md` has an executable benchmark or a
  documented hardware exception.
- Untrusted input cannot panic across the native boundary.
- CI runs the portable correctness suite without private camera files.

### B12: Release readiness

Implementation waves:

- `B12.1` (Wave 1, complete): Build the supported macOS and Linux wheel matrix,
  select the project license and third-party notices, and complete the rawler
  LGPL-2.1 distribution/relinking compliance review.
- `B12.2` (Wave 2, complete): Add installation, supported-format, color-policy, and
  troubleshooting docs, freeze the first SDK version, and validate
  clean-environment wheel and documented RAW/encoded examples.

Scope:

- Finalize typed Python exception hierarchy and API documentation.
- Build the supported macOS and Linux wheel matrix.
- Select a project license and complete third-party notices.
- Start the rawler LGPL-2.1 distribution and relinking compliance review when
  B09 closes, and complete it before the first release candidate. Do not defer a
  potentially decoder-replacing finding until after the API and wheel matrix are
  frozen.
- Add installation, supported-format, color-policy, and troubleshooting docs.
- Freeze the first SDK version and validate clean-environment examples.

Exit criteria:

- A clean environment can install a wheel and run the documented RAW and encoded
  image examples.
- License and third-party distribution obligations are satisfied.
- All roadmap Phase 0-5 release gates pass.
- Public docs describe implemented behavior without illustrative future APIs
  presented as current.

## Optional work

O01 and O02 start only after B12. They must call the Python SDK and must not
change the engine, graph semantics, or public package architecture:

- MCP server over the stable SDK.
- Higher-level AI-oriented Python helpers.
- Batch orchestration examples.
- Optional format or profile packs.
- Lens correction only when a decoder supplies an explicit distortion model and
  verified calibration metadata. Camera or lens names alone are never enough.

## Slice and milestone verification

Run the portable gate once for every wave, after both slices have completed
their focused implementation tests:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
uv run ruff check python tests examples
uv run ruff format --check python tests examples
uv run maturin develop --release
uv run pytest -q
```

Run slice-specific focused tests while implementing. Do not have a separate
review agent rerun the same full suite; review the wave diff directly and use
the single full gate as the acceptance run. If the gate fails, reproduce only
the failing and directly related tests, fix the root cause, then run the full
gate once more.

Each accepted wave must:

- Update the affected public API docs, type stubs, examples, `PLAN.md`, and
  `WORKSTATE.md`.
- Leave the worktree clean after committing.

The final wave of a milestone must additionally:

- Render one real RAW file and verify orientation, color metadata, and ICC.
- Run one Linux container acceptance for the current tree.
- Run the milestone's named performance scenarios with paired timing and
  image-difference metrics where a reference path changed.
- Update cross-platform conformance fixtures and the milestone status table in
  the same commit.

## Definition of project complete

The project is feature-complete for the original roadmap when:

- B01-B12 are complete and the roadmap Phase 0-5 exit criteria pass.
- RAW and encoded still-image workflows are supported through the Python SDK.
- The graph supports arbitrary order, branches, multiple outputs, persistence,
  caching, and tiled execution without camera- or platform-specific code.
- Professional tone, color, mask, compositing, detail, and geometry operations
  execute through one shared `wgpu` path.
- macOS and Linux produce conformant results and installable wheels.
- Performance, memory, error, licensing, and untrusted-input release gates pass.

Phase 6 adapters remain optional and are not required for project completion.
