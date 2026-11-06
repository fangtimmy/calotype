# Execution Plan

Updated: 2026-11-06
Branch: `rewrite/rust-core`

This file is the only authoritative implementation queue for calotype. The
roadmap defines product capabilities and phase-level exit criteria; this plan
defines what is implemented next, in what order, and how each batch is accepted.
`WORKSTATE.md` records only the latest completed batch and its evidence. No other
document may maintain a competing "next steps" list.

## Operating rules

- Work on exactly one batch at a time.
- The first incomplete, unblocked batch is the active batch.
- A batch is complete only after its exit criteria pass, its public docs and
  Python stubs are updated, `WORKSTATE.md` is refreshed, and this file is marked
  complete in the same commit.
- Every batch is an independently revertible commit. Do not mix unfinished work
  from the next batch into it.
- Public behavior is specified before or with its implementation. Tests use
  synthetic fixtures first; private RAW files are supplementary acceptance
  evidence, never product definitions.
- Do not add a compatibility layer for an API that has not shipped. Change the
  design directly while the SDK remains pre-1.0.
- Do not add a platform-specific renderer, camera condition, or hidden fallback
  to make one batch pass.

## Delivery status

| ID | Milestone | Depends on | Status |
| --- | --- | --- | --- |
| B01 | Preview resolution and capability errors | baseline | Complete |
| B02 | Linux conformance and wheel build | B01 | Complete |
| B03 | Graph schema and persistence | B02 | Complete |
| B04 | Inspection and scopes | B03 | Complete |
| B05 | Cross-render caches and memory budget | B03 | Complete |
| B06 | Large-image tiled execution | B01, B05 | Next |
| B07 | Encoded input and ICC handling | B02, B06 | Pending |
| B08 | LUTs, color transforms, and compositing | B03, B04 | Pending |
| B09 | Tone and color grading breadth | B08 | Pending |
| B10 | Spatial detail, masks, and geometry | B06, B09 | Pending |
| B11 | Conformance and performance suite | B02, B07, B10 | Pending |
| B12 | Release readiness | B11 | Pending |
| O01 | Optional adapters and helper packages | B12 | Deferred |

Statuses are `Next`, `Pending`, `Complete`, or `Blocked`. Exactly one incomplete
batch may be `Next`; later batches are promoted only after the current batch is
accepted.

## Milestone A: general execution core

The goal of B01-B07 is a correct, inspectable, persistent, and scale-aware engine
that can serve arbitrary users and inputs before expanding the creative node set.

### B01: Preview resolution and capability errors

Why:

- The current `long_edge` path renders the complete graph at source resolution
  and shrinks only the final image. This wastes work, aliases high-frequency
  content, and does not establish correct preview semantics for future spatial
  nodes.
- The renderer currently assumes default `wgpu` limits. Images above the
  adapter's texture limit must fail explicitly until tiled execution exists.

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

Scope:

- Add shadows, highlights, whites, and blacks controls as independent nodes.
- Add editable RGB and luminance curves with explicit interpolation semantics.
- Add HSL/color-mixer controls and black-and-white channel mixing.
- Add hue/saturation/value and OKLCh color controls that complement the existing
  selective-color node.
- Add reusable graph-building helpers only when they emit ordinary visible
  nodes.

Exit criteria:

- Each node has identity, parameter-range, analytic, and graph tests.
- Nodes compose in arbitrary order and any branch may be reused by multiple
  outputs.
- The common grading graph remains under the named 2K performance target with a
  warm cache.
- No helper hides an undeletable fixed pipeline.

### B10: Spatial detail, masks, and geometry

Scope:

- Add image blur, clarity, texture, sharpen, and noise-reduction nodes with
  explicit halo and resolution policies.
- Add imported raster masks and keep them on the typed Mask port.
- Add crop, rotate, scale, and orientation-aware geometry nodes.
- Add interpolation policy and explicit metadata for geometry changes.
- Improve brush evaluation with bounded segment indexing or cached rasterization
  so long strokes do not scale linearly with every point at every output pixel.
- Add lens-correction support only where source metadata provides verified
  parameters; a camera name alone must not trigger correction.

Exit criteria:

- Spatial nodes are tile-safe and share one preview/export semantic.
- Crop and geometry compose correctly with all existing mask coordinate systems.
- A 1024-point brush remains within the agreed interactive budget and does not
  regress short strokes.
- Image and mask imports have deterministic content hashes and cache behavior.
- Synthetic high-frequency, edge, halo, and geometry fixtures pass.

## Milestone C: verification and release

### B11: Conformance and performance suite

Scope:

- Add a CPU reference implementation for the color and graph subset needed to
  define semantics.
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

Scope:

- Finalize typed Python exception hierarchy and API documentation.
- Build the supported macOS and Linux wheel matrix.
- Select a project license and complete third-party notices.
- Complete the rawler LGPL-2.1 distribution and relinking compliance review.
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

O01 starts only after B12. It must call the Python SDK and must not change the
engine, graph semantics, or public package architecture:

- MCP server over the stable SDK.
- Higher-level AI-oriented Python helpers.
- Batch orchestration examples.
- Optional format or profile packs.

## Batch verification

Run the portable gate for every batch:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
uv run ruff check python tests examples
uv run ruff format --check python tests examples
uv run maturin develop --release
uv run pytest -q
```

Then run the batch-specific tests and benchmarks. Every accepted batch must also:

- Render one real RAW file and verify orientation, color metadata, and ICC.
- Compare a changed path against a pre-batch artifact using paired timing and
  image-difference metrics.
- Update public API docs, type stubs, examples, `WORKSTATE.md`, and the status
  table above.
- Leave the worktree clean after committing.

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
