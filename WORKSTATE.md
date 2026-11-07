# Work State

Updated: 2026-11-07
Branch: `rewrite/rust-core`
Latest code commit: `d91d6f8 feat: freeze SDK 0.1.0 and document release readiness`.
Milestone acceptance: GitHub Actions run `42330648818` (success).

## Objective

Iterate toward a general, cross-platform professional RAW grading engine:

- Rust core with one shared `wgpu`/WGSL rendering path.
- Python SDK as the only public interface.
- Scene-linear Rec.2020 working space with f32 GPU intermediates.
- Composable, free-form image DAG with no fixed grading pipeline.
- Every wave must pass focused tests and one portable gate before it is
  committed. The final wave of a milestone additionally runs Linux, real-RAW,
  performance, and conformance acceptance.

## Current State

- B09 Wave 1 freezes version-1 contracts for the complete B09 grading node set
  in `docs/color.md`: scene-linear Rec.2020 inputs, finite parameter bounds,
  exact identities, alpha preservation, non-finite input/arithmetic fallback,
  and unclamped negative/`>1` behavior.
- Shared pure WGSL color math now owns Rec.2020 luminance, Rec.2020/OKLab
  conversion, signed cube root, OKLCh conversion, hue wrapping/distance,
  neutral-chroma handling, and finite checks. Its `calotype-color-math-v2`
  marker is included in the
  shader manifest, so changes invalidate Image, Mask, Source, and Output cache
  entries.
- `tone.shadows`, `tone.highlights`, `tone.whites`, and `tone.blacks` are
  independent graph nodes over one GPU kernel. They use raised-cosine
  log-luminance weights centered at `-1`, `+1`, `+3`, and `-3 EV`, scale RGB by
  a luminance ratio, preserve alpha, pass through non-positive/non-finite
  luminance, and never clamp endpoints.
- B09 Wave 2 adds `tone.rgb_curve` with independent red, green, and blue
  piecewise-linear anchors over unclamped linear Rec.2020 channels. The first
  and last segment slopes extend outside `0..1`; the exact two-point identity
  reuses the upstream texture without a dispatch. A separate f64 test evaluator
  checks interpolation and extrapolation without becoming a second CPU renderer.
- B09 Wave 2 also adds global `color.oklch_adjust` and eight-band
  `color.hue_bands`. Both use the shared OKLab/OKLCh conversion path. Global
  adjustment applies hue rotation, chroma scale, and lightness offset; the band
  node uses raised-cosine circular weights centered every 45 degrees and
  normalizes overlapping influences. Exact neutral chroma uses a branch rather
  than `atan2(0, 0)`, and all-identity controls reuse the upstream texture.
- B09 Wave 3 adds `color.black_white_mix` with finite nonnegative weights,
  f64 accumulation before `f32` normalization, a Rec.2020-luminance default,
  explicit all-zero rejection, unclamped equal-channel output, and unchanged
  alpha. Already-normalized vectors are preserved within `f32` round-off so
  graph load/save remains byte-stable.
- The B09 wave covers arbitrary node order, shared branches with multiple
  outputs, non-finite and overflow fallback, negative values, highlights above
  one, transparent alpha, cache/hash invalidation, and full-frame/tiled equality.
  `grading-mask-chain-v3` exercises the complete B09 node set and compares
  extracted PNG alpha independently from RGB.
- The ignored internal `common-grading-v1` benchmark renders a 2048x1365
  synthetic graph, excludes one warmup, keeps the source cache warm while all
  grading/output keys miss, reports seven-run medians, separates graph execution
  from encoded-output cache hits, and includes adapter, backend, dimensions,
  graph shape, and cache diagnostics.
- B08 adds content-addressed 1D and 3D LUT resources through the typed `Lut`
  port, with Python loading through a bounded Adobe/Resolve `.cube` parser.
  LUT identity covers the parser format version, declared color space,
  dimensions, domain, and table content. The table payload is omitted from
  graph JSON and must be rebound explicitly on load.
- GPU LUT interpolation uses one shared read-only storage-buffer kernel for both
  dimensions: per-channel linear interpolation for 1D and red-fastest manual
  trilinear interpolation for 3D. Alpha is preserved. LUT buffers are cached by
  content identity for the engine lifetime and intentionally sit outside the
  Image/Mask/Output LRU budget.
- Explicit `color.convert` nodes support Rec.2020, sRGB, and Display P3
  primaries in linear and encoded forms. Built-in matrix/shaper profile name
  and version metadata participates in serialization and recursive node hashes.
- Typed Scalar ports support `opacity` and `composite` without putting payloads
  or Python callbacks into graph documents. Compositing uses straight-alpha
  source-over with `normal`, `multiply`, `screen`, `overlay`, `darken`,
  `lighten`, `add`, and `difference` modes.
- Output policy adds gamut `clip`/`compress` and deterministic global-coordinate
  `ordered-8x8` dither. Alpha is never dithered; compression scales
  out-of-gamut channels together instead of independently clipping them.
- `output.display` advances to node version 2 because its serialized parameters
  and rendered behavior changed. Schema version remains 1; all other existing
  node types remain version 1.
- Image analysis now reports the target image node's declared color space and
  uses that space's RGB luminance coefficients rather than assuming every image
  node is Rec.2020 linear.
- B07 adds content-based encoded-image ingestion for camera RAW, JPEG, PNG, and
  TIFF. Extension names are not authoritative. JPEG and PNG dispatch directly
  from their signatures; TIFF first goes through rawler and falls back to the
  encoded decoder only after rawler reports an unsupported format and structural
  scanning finds no CR2, DNG/CFA, SubIFD, or other camera-RAW markers.
- B07 decodes 8-bit and 16-bit grayscale, grayscale-alpha, RGB, and RGBA encoded
  layouts into normalized straight-alpha scene-linear Rec.2020 RGBA32Float.
  Embedded sRGB and Display P3 matrix-shaper ICC profiles are accepted when the
  transfer curve matches sRGB; other profiles raise
  `UnsupportedProfileError`. Untagged JPEG and PNG use their sRGB convention,
  while untagged TIFF is rejected instead of guessed.
- Encoded EXIF orientation is applied before graph execution while the original
  value remains in `Photo.orientation`. TIFF associated alpha is
  unpremultiplied before transfer decoding. PNG `gAMA`/`cHRM` metadata is
  validated when no ICC profile is present, and APNG is rejected explicitly.
- Encoded input limits are 1 GiB per compressed file, 2 GiB per normalized
  RGBA32Float image, and the `image` decoder's 512 MiB intermediate allocation
  limit. Violations raise `DecodeLimitError`. HEIF/AVIF and floating-point
  encoded containers raise `UnsupportedFormatError`.
- `Photo` now exposes `color_profile`, `camera_profile`, optional
  `camera_make`/`camera_model`, format, decoder, orientation, and content hash.
  Encoded sources participate in the same graph persistence and cache identity
  contract as RAW without claiming camera-profile metadata.
- B06 unifies preview and full-resolution work under one `RenderPlan` and
  `RenderSchedule`. Planning uses definition dimensions, reachable nodes,
  recursively accumulated pixel halos, adapter texture and dispatch limits, and
  the configured memory budget to choose full-frame or tiled execution.
- B06 allocates Image, Mask, Source, and encoded Output GPU resources at
  tile-local extents with a global origin and canvas. Decoded sources upload only
  the source rectangle contributing to a tile. No full-resolution GPU source or
  graph intermediate is required for tiled rendering.
- Spatial operations map tile-local coordinates to global image coordinates:
  normalized masks, EXIF-upright geometry, mask blur halo, area downsampling,
  output encoding, image and mask inspection, patch statistics, histograms, and
  scopes. Outputs are encoded per tile and stitched into the same CPU frame;
  analysis is reduced per tile without stitching pixels.
- B06 cache schema version 2 keys tiled Image, Mask, and Output resources by
  execution dimensions, full-frame/tiled mode, tile dimensions, canvas, tile
  region, shader manifest, and recursive node hash. Planning uses the maximum
  interior expanded tile and a conservative decoded-source window phase bound,
  rather than assuming the clipped origin tile is representative.
- `RenderResult.diagnostics` exposes `execution_mode`, `tile_width`, and
  `tile_height`. Inputs that cannot fit even a 1x1 expanded tile raise
  `ImageTooLargeError` before resource allocation.
- B05 adds a process-local, content-addressed GPU LRU cache for decoded sources,
  Image nodes, Mask nodes, and encoded Output textures. The default budget is
  1 GiB and is configurable through `Engine(memory_budget_mb=...)`.
- B05 keys Image, Mask, and Output resources by recursive node hash, typed
  resource kind, execution dimensions, render schedule, cache schema, and shader
  manifest. Decoded-source entries use source content/decoder/format/profile
  identity independently of preview scale. Tiled source rectangles are not
  double-counted as native-size Image entries.
- B05 uses logical texture-payload accounting, transactional LRU eviction of
  unpinned entries, and pins every resource used by the active render until its
  context is dropped. Oversized entries are not retained. `Engine.render(...,
  cache=False)` bypasses lookup and insertion through the same f32 rendering
  path. Identity-operations such as a zero-sigma mask blur reuse the upstream
  allocation rather than charging the same texture under two keys.
- `RenderResult.diagnostics` now exposes cache hits, misses, evictions, current
  usage, budget, and bypass state. `Engine.cache_used_bytes` reports live
  accounting.
- B04 adds `Engine.analyze(target, ...)` for any Image node, Output node, or
  typed Mask. Image nodes report their unclamped declared color space; Output
  nodes report quantized encoded sRGB or Display P3; masks report coverage.
  Results include RGB and luminance histograms, per-channel clipping,
  `0.01/0.50/0.99` histogram percentiles, waveform, vectorscope, normalized
  patch statistics, and mask coverage summaries.
- Inspection evaluates only the requested node's reachable subgraph and does
  not require or serialize an Output node. Image analysis writes one reusable
  typed analysis texture and bounded counter buffers; Output analysis runs the
  exact output pass into one transient `Rgba8Unorm` analysis texture and reduces
  its stored levels without a frame-sized CPU readback.
- Scope and mask histogram counters are exact `uint32` GPU atomics returned as
  NumPy `uint64`. Patch and mask means use workgroup-local `f32` sums followed
  by `f64` CPU aggregation, so cross-backend conformance allows `2e-5`
  absolute error only for those scalar summaries. No full-resolution analysis
  pixels cross to Python.
- Analysis bounds are 4-1024 histogram bins, 2-1024 waveform width/levels and
  vectorscope size, 32 patches, 1,048,576 total returned elements, and at most
  `u32::MAX` execution pixels. Invalid options raise `AnalysisError`, a
  `ValueError` subclass. Preview `long_edge` uses the B01 source-resampling and
  normalized spatial semantics.
- B02 adds a reproducible Debian/Linux container with Mesa lavapipe, a shared
  macOS/Linux verification script, deterministic cross-backend conformance
  fixture and comparison, abi3 wheel installation smoke tests, and a GitHub
  Actions macOS/Linux/compare matrix. The Linux source is copied into the image
  and the host repository is never mounted into the container.
- B03 adds the stable `calotype.graph` schema version 1. Every implemented node
  serializes a stable ID, type, implementation version, typed inputs/outputs,
  and explicit parameters. The schema discriminates Image, Mask, Lut, Scalar,
  and Output ports. Node implementation versions are registered per node type;
  all current types are version 1 except `output.display` version 2 and
  `resource.mask` version 2.
- Graph JSON is compact and byte-stable. Repeated serialization and
  `save -> load -> save` produce identical bytes. Unknown schema/version, node
  type/version, document or parameter fields, port kinds, and forward references
  fail explicitly.
- Python `Graph.from_json` and `Graph.load` gather explicit `Photo` bindings
  while holding the GIL, then parse and bind with the GIL released. `Graph.save`
  canonicalizes under the graph lock, releases the lock, then performs file I/O
  with the GIL released.
- White balance and saturation are now semantic runtime nodes carrying
  temperature/tint or amount. Their matrices are calculated during rendering
  rather than being persisted as irreversible lowering results.
- Named outputs are part of graph state. Existing unnamed `graph.output(...)`
  calls allocate the first unused name from `main`, `output-2`, `output-3`, and
  so on. Loaded graphs expose `output_handle(name)` and `output_names`.
- `Photo.source_hash` is lowercase SHA-256 over the exact bytes supplied to
  rawler. Source nodes persist that hash plus decoder name/version, detected
  format, and structured camera-profile identity, never a path or Image ID.
  Loading requires explicit `Photo` bindings and rejects missing, ambiguous, or
  decoder/profile-incompatible sources.
- Rust exposes canonical graph bytes, canonical graph hashes, and recursive
  node hashes. B05 consumes those hashes for cross-render cache keys.
- Implemented: RAW ingestion, white balance, exposure, saturation,
  scene-linear black/white point, log-luminance contrast, log-luminance tone
  curve, OKLCh selective color, three-way color grading, typed luminance,
  geometric, OKLCh color-range and freehand brush masks, typed mask blur,
  imported grayscale/alpha raster masks, inversion and combination, masked
  blending, separable image blur, local contrast, edge-aware denoise, crop,
  rotate, scale, explicit mask transforms, sRGB/Display P3 export, bounded
  node and mask inspection, a bounded
  diagnostic RGB view, and bounded process-local GPU caches, creative 1D/3D
  LUTs, explicit color conversion, straight-alpha blend-mode compositing, and
  output gamut/dither policy.
- B01 separates graph definition dimensions from render execution dimensions.
  A preview applies exact GPU area-average box filtering in scene-linear RGBA,
  and executes every reachable image and mask node at the requested execution
  size. Synthetic sources are generated directly at execution size; decoded
  sources upload the required full frame or tile-local source window. The output
  pass only applies color conversion and encoding; the former full-resolution
  graph plus final bilinear shrink path has been removed.
- Normalized masks, EXIF-upright geometry, shorter-edge-relative radii, feather
  widths, and blur sigma are evaluated against execution dimensions. Branching,
  multiple outputs, typed Image/Mask ports, and existing node semantics are
  unchanged.
- Engine creation now requests the selected adapter's reported limits and checks
  actual texture-format usages plus compute workgroup dimensions. The
  `engine.capabilities` object reports texture, storage-buffer, workgroup,
  storage-format, and `Rgba32Float` filtering support. The old hard-coded
  8192-pixel synthetic-image ceiling was removed.
- `RenderResult.diagnostics` reports definition dimensions, execution
  dimensions, execution mode and tile size, resampling method, and one of
  `none`, `area-average`, `procedural`, or `mixed`. Inputs with no feasible
  execution plan raise `ImageTooLargeError`, a subclass of `CapabilityError`;
  missing required adapter features raise `CapabilityError`.
- Black/white point maps Rec.2020 luminance through an explicit scene-linear
  interval. Values below the black point become zero, the white point maps to
  one, and highlights above it remain above one for later graph nodes. RGB is
  scaled by the luminance ratio, and `black_point=0, white_point=1` is an exact
  pass-through.
- Three-way grading uses smooth, normalized log-luminance weights for shadows,
  midtones, and highlights. Each wheel adds a bounded OKLab chroma vector at
  constant OKLab lightness, and overlapping wheels blend their tint directions.
  Zero-strength wheels are an exact pass-through.
- Selective color converts Rec.2020 linear input to OKLab on the GPU, selects a
  circular OKLCh hue band with feathering and near-neutral suppression, and
  applies weighted hue, chroma, and lightness changes. Pixels outside the
  selection and zero-shift renders are exact pass-throughs.
- Luminance range masks are typed graph outputs separate from image nodes. They
  evaluate scene-linear Rec.2020 luminance relative to middle gray, with
  configurable EV bounds and symmetric feathering, and are generated by WGSL in
  the same f32 GPU path.
- Linear and radial masks use upright-image coordinates with the origin at the
  top-left. Gradient weight is a smooth projection from zero at `start` to one at
  `end`. Radial masks have elliptical radii and symmetric edge feathering.
  Distances use the shorter image edge as one unit, so equal radii form a
  physically circular mask at every aspect ratio.
- `combine_masks` composes typed masks with clamped add, multiply, or subtract.
  All shape and combine nodes validate matching dimensions at graph construction
  time and remain on the same Rust/wgpu processing path.
- Color-range masks combine independent OKLCh hue, OKLCh chroma, and
  scene-linear Rec.2020 luminance qualifications on the GPU. Hue distance wraps
  across zero degrees, and near-neutral hue is smoothly suppressed to avoid
  unstable color selection. Hue, chroma, and tone ranges each have independent
  feathering.
- Brush masks store ordered polyline strokes with upright-image normalized
  coordinates and shorter-edge-relative radii. WGSL evaluates round-capped stroke
  distance and applies `hardness` and `flow`; paint composites source-over and
  erase composites destination-out in stroke order. Stroke metadata and points
  use read-only GPU storage buffers with per-stroke bounds for early rejection.
  A mask supports up to 256 strokes and 4096 total points, and an empty stroke
  list is a zero mask.
- `blur_mask` is a typed mask-to-mask Gaussian filter. Sigma is expressed in
  shorter-image-edge units and is limited to `0..=0.02`; zero sigma is an exact
  pass-through. The renderer uses a normalized radius of `ceil(3 * sigma)` and
  evaluates horizontal then vertical `R32Float` compute passes. Sampling clamps
  to the image edge, preserving constant full and empty masks at boundaries.
  Input inversion is fused into the final pass, so
  `blur(1 - coverage) = 1 - blur(coverage)` without an extra texture.
- Mask blur declares a pixel halo of `ceil(3 * sigma_pixels)` on every side.
  The unified scheduler evaluates the upstream mask over an expanded tile-local
  source region and allocates each Image or Mask intermediate only at its tile
  extent. Nested blur and mask combinations accumulate halo before planning;
  boundary tiles clamp to global image bounds. Full-frame execution remains the
  equivalence reference for tests.
- `invert_mask` is a typed one-input mask node computing `1 - coverage`. It can
  feed mask combination or blending. Renderer lowering folds inversion into the
  consuming operation, cancels consecutive inversions, and avoids materializing
  an inverted mask texture.
- Every typed mask is stored as scalar `R32Float` GPU data; color image branches
  remain `RGBA32Float`. Mask and image caches are separate, while matching-size
  and boundary validation remain at graph construction.
- Masked blending mixes two dimension-matched image branches using the typed
  scalar mask. A zero mask is exactly the base branch, a one mask is exactly the
  adjusted branch, and alpha is mixed independently of color. Shared graph
  branches are evaluated and cached once per render, avoiding repeated common
  base chains in local-adjustment DAGs. When the adjusted branch is an exposure
  of the blend base, both operations lower to one masked-exposure pass.
- `RenderResult.stats` lazily summarizes the existing encoded output readback:
  per-channel range, low/high RGB channel clipping percentages, and mean
  Rec.2020 luminance. Statistics describe output-referred pixels after clipping,
  do not trigger another GPU render/readback, and are cached after first access.
- `RenderResult.to_numpy(max_edge=...)` requests an area-averaged, aspect-preserving
  RGB8 copy from the Rust core. Python/NumPy only receives the finished buffer;
  image processing remains in the shared wgpu path.
- NumPy is an explicit Python dependency for the diagnostic array handoff. The
  Rust core does not link the NumPy C API, avoiding the macOS import failure from
  the abandoned direct `numpy` crate integration.

## Current Wave

- B12 Wave 2 (`B12.2`) is complete. It freezes the first SDK version `0.1.0`
  (`calotype.__version__`), adds installation, supported-format, color-policy,
  and troubleshooting docs, and validates clean-environment wheel plus
  documented synthetic and encoded examples. The final acceptance ran the Linux
  container, real RAW, enforced performance budgets, and conformance.

## Next Batch

The authoritative execution queue is [PLAN.md](PLAN.md). B01-B12 are complete.
O01 (optional adapters and helper packages) and O02 (verified lens-correction
packs) remain deferred and are not scheduled as waves.

## Verification

Run before every wave commit:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
uv run ruff check python tests examples
uv run ruff format --check python tests examples
uv run maturin develop --release
uv run pytest -q
```

Latest batch verification:

- B12 Wave 2 CI run
  [`42330648818`](https://github.com/fangtimmy/calotype/actions/runs/42330648818)
  passes on commit `d91d6f8`. macOS 26/Metal reports common-grading cache-miss
  `78.302 ms`, single-leaf `19.310 ms`, output-cache-hit `4.249 ms`, and
  brush-mask-1024 `20.991 ms`; Linux/Vulkan and cross-backend conformance all
  pass with `max_delta=0`.
- B12 Wave 2 local portable gate: 168 Rust tests passed with three ignored
  benchmarks, Clippy with `-D warnings`, `cargo fmt`, Ruff check/format,
  release extension rebuild, and 49 Python tests passed.
- B12 Wave 2 final Linux container acceptance passed on
  `llvmpipe (LLVM 15.0.6, 256 bits)` via Vulkan. Source-vs-wheel conformance is
  `max_delta=0` for sRGB, Display P3, geometry, monochrome-alpha, and
  quantization-boundary, and the `manylinux_2_35_x86_64` wheel runs the
  documented synthetic and encoded examples from a clean environment.
- B12 Wave 2 real-RAW acceptance opened three Sony ILCE-7CM2 ARW files with
  orientations `1`, `6`, and `8`, `linear-rec2020` profile, and
  `rawler-camera-matrix` camera profile; previews rendered through the shared
  path.
- B12 Wave 2 enforced local performance on Intel UHD 630/Vulkan:
  common-grading cache-miss `72.947 ms`, single-leaf `15.451 ms`,
  output-cache-hit `5.386 ms`; brush-mask-1024 `28.144 ms`. All within budget.
- B12 Wave 2 freezes SDK `0.1.0` and exposes `calotype.__version__`. New docs:
  `install.md`, `formats.md`, `color-policy.md`, `troubleshooting.md`.
  `scripts/test-installed-wheel.sh` now also runs the documented synthetic and
  encoded examples from the installed wheel.
- B12 Wave 1 local portable gate: Rust tests, Clippy with `-D warnings`,
  `cargo fmt`, Ruff check/format, release extension rebuild, and Python tests
  all pass. The change is documentation and packaging metadata; no render,
  graph, or benchmark code changed.
- B12 Wave 1 ships MIT licensing and rawler LGPL-2.1 compliance. The wheel
  matrix is `cp310-abi3` with `requires-python >=3.10`, one macOS Metal wheel
  and one Linux Vulkan wheel built from the shared source tree; no other
  platforms are claimed.
- B12 Wave 1 CI run
  [`42327715446`](https://github.com/fangtimmy/calotype/actions/runs/42327715446)
  passes on commit `a8f4b91`. The macOS common-grading cache-miss gate was
  briefly over budget on two noisy runner attempts (`123.3 ms`, `105.6 ms`)
  with no source change, then passed unchanged on retry at `93.5 ms`;
  single-leaf `22.0 ms`, output-cache-hit `5.4 ms`, and the 1024-point brush
  gate all passed. Linux/Vulkan and cross-backend conformance passed.
- B11 Wave 2 local portable gate: 168 Rust tests passed with three ignored
  benchmarks, Clippy with `-D warnings`, Ruff check/format, release extension
  rebuild, and 49 Python tests passed.
- B11 final Linux container acceptance passed on `llvmpipe (LLVM 15.0.6,
  256 bits)` via Vulkan; source-vs-wheel and conformance outputs all report
  `max_delta=0` for sRGB, Display P3, geometry, monochrome-alpha, and
  quantization-boundary.
- Real-RAW acceptance opened three Sony ILCE-7CM2 ARW files with orientations
  `1`, `6`, and `8`, `linear-rec2020` profile, and `rawler-camera-matrix`
  camera profile; scene-linear Rec.2020 analysis and Display P3 previews
  rendered successfully through the shared path.
- Local release performance on Intel UHD 630/Vulkan: common-grading cache-miss
  `86.735 ms`, single-leaf `14.969 ms`, output-cache-hit `3.556 ms`;
  brush-mask-1024 `31.693 ms`; performance-scenarios-v1 preview `23.220 ms`,
  repeated preview `4.018 ms`, parameter change `5.212 ms`, tiled export
  `291.607 ms`.
- GitHub Actions run
  [`42326239795`](https://github.com/fangtimmy/calotype/actions/runs/42326239795)
  passes on commit `5534767`: macOS 26/Metal, Linux/Vulkan, and cross-backend
  conformance. macOS common-grading cache-miss `56.259 ms`, single-leaf
  `12.672 ms`, output-cache-hit `3.167 ms`; brush-mask-1024 `14.391 ms`.
- B11 Wave 2 focused Rust tests: five deterministic fuzz harnesses pass, and
  the one-byte-budget `ImageTooLarge` test plus explicit error-kind checks
  pass. Clippy with `-D warnings` and `cargo fmt` pass for the changed core.
- B11 Wave 1 local portable gate: 161 Rust tests passed with three ignored
  benchmarks, Clippy with `-D warnings`, Ruff check/format, release extension
  rebuild, and 49 Python tests passed.
- `references` (3), `pointwise_nodes_match_cpu_references` (1), and the
  ignored `performance_scenarios_v1_benchmark` pass. On the local Intel UHD
  630/Vulkan debug profile the benchmark reports 2K preview `29.070 ms`,
  repeated preview `5.241 ms`, parameter change `5.376 ms`, and tiled export
  `761.260 ms` in `tiled` mode; these are debug-profile diagnostics, not CI
  budgets.
- `tests/conformance/render_fixture.py` generates the new geometry output and
  full manifest locally; the geometry output uses bounded (non-strict)
  cross-platform analysis because bilinear sampling and transparent rotation
  corners are backend-sensitive.
- B10 Wave 2 local portable gate: 157 Rust tests passed with two ignored
  benchmarks, Clippy with `-D warnings`, Ruff check/format, release extension
  rebuild, and 49 Python tests passed.
- B10 Wave 2 focused coverage includes crop pixel snapping and identity,
  expanded rotation bounds and transparent corners, exact scale dimensions,
  unclamped RGB and straight alpha, contiguous geometry composition,
  preview/export scaling, explicit mask transforms through nested
  crop/rotate/scale paths, frame-aware blend/mask validation, geometry cache
  invalidation, and full-frame/tiled equality including an upstream spatial
  halo feeding a crop.
- GitHub Actions run
  [`42320039467`](https://github.com/fangtimmy/calotype/actions/runs/42320039467)
  passes on commit `9c6ae96`: macOS 26/Metal, Linux/Vulkan, and cross-backend
  conformance all succeed.
- `common-grading-v1` on the macOS 26 Apple Paravirtual Metal runner reports a
  cache-miss graph median of `98.714 ms`, single-leaf change median of
  `23.763 ms`, and output-cache-hit median of `6.319 ms`. Output-cache hits
  are recorded separately and are not treated as graph execution.
- `brush-mask-1024-v1` on the same runner reports `26.913 ms` at `2048x1365`,
  below the enforced `50 ms` budget.
- B10 Wave 1 local portable gate: 147 Rust tests passed with two ignored
  benchmarks, Clippy with `-D warnings`, Ruff check/format, release extension
  rebuild, and 48 Python tests passed.
- B10 Wave 1 focused coverage includes spatial identity, impulse response,
  high-contrast edge preservation, unclamped negative and `>1` constants,
  straight-alpha preservation, halo boundaries, full-frame/tiled equality,
  imported-mask EXIF normalization, binding errors, preview resampling, and
  pre-allocation decoded-size rejection.
- GitHub Actions run
  [`42272582539`](https://github.com/fangtimmy/calotype/actions/runs/42272582539)
  passes on commit `9f9bb57`: macOS 26/Metal, Linux/Vulkan, and cross-backend
  conformance. Linux reports `llvmpipe (LLVM 15.0.6, 256 bits)` in the portable
  container.
- `common-grading-v1` on the macOS 26 Apple Paravirtual Metal runner reports a
  cache-miss graph median of `72.673 ms`, single-leaf change median of
  `17.736 ms`, and output-cache-hit median of `4.690 ms`. Output-cache hits are
  recorded separately and are not treated as graph execution.
- `brush-mask-1024-v1` on the same runner reports `25.275 ms` at `2048x1365`,
  below the enforced `50 ms` budget. The local Intel UHD 630/Vulkan result was
  `40.819 ms`.
- Cross-backend conformance reports `max_delta=1` for sRGB, Display P3, and
  quantization-boundary fixtures, `max_delta=0` for monochrome alpha, and
  byte-identical alpha.
- GitHub Actions run
  [`42266542975`](https://github.com/fangtimmy/calotype/actions/runs/42266542975)
  passes the complete Linux, macOS, and conformance workflow on commit
  `63b48f4`. Both platform jobs pass 137 Rust tests with one ignored benchmark,
  Clippy with `-D warnings`, Ruff check/format, release wheel builds, and 46
  Python tests.
- Both a 32-vector Rust serialization regression and 10,000 randomized Python
  weight round trips preserve `color.black_white_mix` graph bytes.
- `common-grading-v1` on the `github-macos-26-metal` profile
  (`Apple Paravirtual device`, Metal): cache-miss graph median `89.516 ms`,
  single-leaf-change median `22.271 ms`, and output-cache-hit median
  `5.397 ms`. Cache-miss diagnostics recorded one warm source hit, ten misses,
  and seven-run median timing below both enforced budgets. Output-cache hits are
  recorded separately and are not graph-execution performance.
- `grading-mask-chain-v3` passes source-vs-wheel on both platforms with
  `max_delta=0`, and macOS/Metal vs Linux/Vulkan passes with:
  sRGB `max_delta=1` / PSNR `94.94 dB`; Display P3 `max_delta=1` / PSNR
  `91.93 dB`; monochrome-alpha `max_delta=0`; quantization-boundary
  `max_delta=1` / PSNR `90.62 dB`. Alpha bytes match exactly. The Linux adapter
  is `llvmpipe (LLVM 15.0.6, 256 bits)`, Vulkan, Mesa 22.3.6.
- Real-RAW acceptance opened three Sony ARW files through `rawler 0.8.0`,
  verified scene-linear Rec.2020 and camera profile metadata, exercised
  orientations `1`, `6`, and `8`, and rendered 800-pixel sRGB and Display P3
  outputs through the B09 grading nodes with embedded ICC profiles.
- B11 and B12 are complete. O01 and O02 remain deferred.
- B09 Wave 2 passes the portable gate with 132 Rust tests passed and one
  ignored benchmark, Clippy with `-D warnings`, Ruff check/format, release
  `maturin develop`, and 45 Python tests on the current Linux/Vulkan host.
- B09 Wave 2 focused Rust verification passes 132 tests with the benchmark
  ignored. Coverage includes RGB-curve interpolation and
  extrapolation against an independent f64 evaluator, all parameter bounds,
  exact identity, alpha, negative and `>1` values, serialization, cache-key
  invalidation, and full-frame/tiled equality. OKLCh tests cover CPU-reference
  agreement for colored, neutral, negative-luminance, and HDR pixels, all eight
  band centers, midpoint blending, hue wrap, neutral chroma, and finite output.
  Focused Python SDK tests pass for the three new methods, validation,
  identity, altered rendering, serialization, and repeated-output cache reuse.
- B09 Wave 1 passes the portable gate with 126 Rust tests passed and one
  ignored benchmark, Ruff check/format, release `maturin develop`, and 44
  Python tests. The gate used the uv-managed Python 3.12 environment and Rust
  1.99.1; a crate-level allow keeps the newer
  `chunks_exact_to_as_chunks` lint out of the Rust 1.89-compatible gate.
- `common-grading-v1` on `Intel(R) UHD Graphics 630 (CFL GT2)`,
  Vulkan/IntegratedGpu, Mesa 26.1.6-1: cache-miss graph median `188.656 ms`,
  single-leaf-change median `16.356 ms`, and output-cache-hit median
  `5.078 ms`. The output-cache-hit result is not graph execution. The
  cache-miss result misses the named Apple M4 Pro/Metal `100 ms` profile budget,
  so `within_budget=false`; the leaf-change result is within `50 ms`.
- B09 Wave 1 focused coverage includes exact tone-zone identity, RGB luminance
  scaling and neutrality, alpha, negative values, unclamped highlights,
  parameter validation, deterministic serialization, node-hash cache
  invalidation, shared WGSL matrix consistency, and full-frame/tiled byte
  equality. Linux, real-RAW, and cross-backend conformance are deferred to the
  B09 milestone-closing wave.
- B08 passes `cargo fmt --all -- --check`, Clippy with `-D warnings`, 119 Rust
  tests, Ruff check/format, release `maturin develop`, and 43 Python tests on
  Apple M4 Pro/Metal.
- B08 tests cover 1D linear and 3D trilinear interpolation against CPU
  reference values, identity behavior, `.cube` bounds and axis order,
  serialization/cache invalidation by LUT content, color-conversion round
  trips and encoded-reference values, straight-alpha opacity/compositing, all
  eight blend modes, full-frame/tiled equivalence, gamut compression, and
  ordered dither. Output analysis is tested against the exact gamut mapping and
  dither policy used by export.
- Linux current-tree acceptance passes in the Debian/lavapipe container: 119
  Rust tests, 43 Python tests, wheel build and install, Vulkan smoke, and
  Linux-vs-wheel conformance with `max_delta=0` for normal sRGB, Display P3, and
  quantization-boundary outputs. The verified adapter is
  `llvmpipe (LLVM 15.0.6, 128 bits)` through Vulkan, Mesa 22.3.6.
- B07 passes `cargo fmt --all -- --check`, Clippy with `-D warnings`, 103 Rust
  tests, Ruff check/format, release `maturin develop`, and 39 Python tests on
  Apple M4 Pro/Metal.
- Linux current-tree acceptance passes in the Debian/lavapipe container: 103
  Rust tests, 39 Python tests, wheel build and install, Vulkan smoke, and
  Linux-vs-wheel conformance with `max_delta=0` for normal sRGB, Display P3, and
  quantization-boundary outputs. The verified adapter is
  `llvmpipe (LLVM 15.0.6, 128 bits)` through Vulkan, Mesa 22.3.6.
- B07 synthetic tests cover content/extension conflicts, 16-bit precision,
  grayscale replication, straight alpha, TIFF associated alpha, embedded sRGB
  and Display P3 ICC, unsupported ICC rejection, orientation, PNG
  `gAMA`/`cHRM` validation, APNG rejection, camera-RAW TIFF markers, and
  `Photo::open` TIFF fallback after rawler rejects a tagged ordinary TIFF.
- B07 real-file acceptance opened a 7008x4672 Sony JPEG as `JPEG` through
  `image 0.25.10` with sRGB color and rendered an 800x533 Display P3 preview. A
  3072x4608 Sony ARW opened through `rawler 0.8.0`, retained orientation 6 and
  camera identity, reported scene-linear Rec.2020, and rendered a 533x800
  Display P3 preview. A Sony HIF raised `UnsupportedFormatError`.
- Synthetic Display P3 PNG, JPEG, and TIFF fixtures were all recognized as
  `display-p3`, and a Display P3 TIFF carrying camera make/model tags was
  decoded as an ordinary tagged TIFF rather than a camera RAW.
- B06 passes `cargo fmt --all -- --check`, Clippy with `-D warnings`, 94 Rust
  tests, Ruff check/format, release `maturin develop`, an import smoke test, and
  37 Python tests on Apple M4 Pro/Metal.
- Linux current-tree acceptance passes in the Debian/lavapipe container: 94 Rust
  tests, 37 Python tests, wheel build and install, Vulkan smoke, and
  Linux-vs-wheel conformance. The verified adapter is
  `llvmpipe (LLVM 15.0.6, 128 bits)` through Vulkan.
- B06 synthetic tests exceed the adapter texture limit and cover full-frame
  versus tiled per-pixel chains, decoded previews, branched masks, accumulated
  blur halos, multiple outputs, mixed sources, and different aspect ratios.
  Interior-tile halo/source-window bounds, extreme downsample ratios across tile
  edges, tile-local cache pressure, and oversized 1x1-tile rejection are covered.
  During tiled preview tests, no graph intermediate allocation reaches the
  full-resolution extent.
- macOS Metal and Linux Vulkan conformance fixtures produce `max_delta=0` for
  their normal outputs.
- B06 real-RAW acceptance used a generic 24MP Sony ARW at `3072x4608` through
  rawler 0.8.0 on Apple M4 Pro/Metal. A 4096 MiB engine selected full-frame and
  used `1,302,331,392` bytes of cache; a 256 MiB engine selected `1024x1024`
  tiles and stayed at `266,969,560` bytes. Both exported a complete
  `3072x4608` Display P3 PNG and sRGB PNG. After PNG IDAT decompression, the
  full-frame and tiled pixel bytes were identical for both outputs
  (Display P3 SHA-256
  `e146fedb2b8a6fc26e70e43becdba1181b91504e89155c4543c4ecd1248b1640`;
  sRGB SHA-256
  `243ad0faf7d1642f919e658051c4732f666ac8a2f1993c2d064ec898e05e477e`).
  Two-run median render times were `182.093 ms` full-frame and `215.038 ms`
  tiled for Display P3, including a complex masked blur graph.
- The same real RAW at 256 MiB completed tiled Image and Mask analysis. Both
  covered all `14,155,776` pixels; the mask range was `0..0.9999994` with mean
  `0.1900035`.
- B05 passes `cargo fmt --all -- --check`, Clippy with `-D warnings`, 89 Rust
  tests, Ruff check/format, release `maturin develop`, an import smoke test, and
  37 Python tests on Apple M4 Pro. The current macOS 27 host uses Rust 1.95;
  that rustc's release strip step emits a Mach-O string table that dyld rejects
  as `mis-aligned LINKEDIT string pool`. The release profile now disables
  rustc stripping so a clean source build remains loadable.
- Linux current-tree acceptance passes in the Debian/lavapipe container: 89 Rust
  tests, 37 Python tests, wheel build and install, GPU smoke, and Linux-vs-wheel
  conformance. The verified adapter is `llvmpipe (LLVM 15.0.6, 128 bits)` through
  Vulkan.
- B05 synthetic tests prove sibling and upstream reuse, changed-leaf-only
  recomputation, zero graph allocations on repeated encoded-output hits,
  render-scale separation, decoded-source reuse across scales, pinned LRU
  recency, identity-allocation reuse, bounded accounting, and byte-identical
  output after eviction.
- B05 real-RAW check used a generic 3072x4608 ARW through rawler 0.8.0 on Apple
  M4 Pro/Metal at a 533x800 Display P3 preview. Cold render took `60.061 ms`;
  the unchanged encoded-output hit took `0.612 ms` median over seven runs.
  Reusing the cached upstream chain after changing exposure from `+0.25` to
  `+0.70 EV` took `3.180 ms` median over seven fresh-engine runs with one hit
  and four misses, versus `53.256 ms` bypassed. Cached, repeated, and bypassed
  RGB bytes were identical.
- B05 budget-pressure check used a 16 MiB budget with the same RAW at a 533x800
  preview. Cache usage stayed at `15,350,400` bytes, below budget; alternating
  rival outputs reported two LRU evictions on each subsequent render, and
  cached, repeated, and bypassed RGB bytes remained identical.
- B04 passes `cargo fmt --all -- --check`, Clippy with `-D warnings`, 73 Rust
  tests, Ruff check/format, release `maturin develop`, and 34 Python tests.
- The macOS and Linux conformance fixture now includes a selected upstream
  scene-linear Image analysis plus per-output histogram, waveform, vectorscope,
  clipping, percentile, and mask-histogram counts, plus patch and mask scalar
  summaries under the `2e-5` tolerance.
- Every output analysis is also compared with an oracle reconstructed from its
  own build's RGBA8 bytes, including complete waveform, vectorscope, and
  luminance-percentile fields for normal sRGB and Display P3 outputs. The 97x61
  exposure boundary case uses the documented bounded luma oracle: Metal
  analysis and bytes both store green 153 with histogram bins `20/17`;
  Vulkan/lavapipe both store 154. Cross-platform output tolerance is one level
  at that hardware-dependent boundary; full grading outputs and their scope
  arrays remain identical.
- The second review reran the current fixture against the `final3` Linux wheel:
  sRGB and Display P3 outputs were pixel-identical across Mac/Linux; the
  quantization-boundary fixture had maximum channel delta `1`, normalized RMSE
  `0.00002943`, and PSNR `90.62 dB`, with each analysis matching its same-build
  actual bytes.
- The Linux adapter is `llvmpipe (LLVM 15.0.6, 128 bits)` through Vulkan,
  Mesa 22.3.6, with all required f32/R32Float/RGBA8 storage capabilities.
- Built and installed wheels:
  `calotype-0.1.0-cp310-abi3-macosx_11_0_arm64.whl` and
  `calotype-0.1.0-cp310-abi3-manylinux_2_35_aarch64.whl`.
- Both wheels render the synthetic conformance graph from a clean environment
  and match their source build pixel-for-pixel.
- The Linux image contains its own source copy and never mounts the host
  repository. A full Linux run left the host
  `python/calotype/_native.abi3.so` hash unchanged and it remained a Mach-O
  arm64 binary; the host extension also imported successfully afterward.
- B04 real-RAW acceptance inspected a 3072x4608 ARW at a 533x800 preview and
  at full resolution. Source image-node luminance percentiles were
  `0.005859, 0.107422, 0.302734`; after white balance and `+0.35 EV`, the
  graded upstream point was `0.005859, 0.142578, 0.392578`. At 533x800, the sky
  patch moved from `(0.105382, 0.127316, 0.200119)` in scene-linear Rec.2020 to
  `(0.346304, 0.438291, 0.624122)` at the encoded Display P3 output. The
  neutral-wall patch moved from `(0.118688, 0.112115, 0.108073)` to
  `(0.368597, 0.364739, 0.407403)`. Analysis RGB/luminance histograms, clipping,
  patch byte extrema, and full-resolution bytes matched the same-build rendered
  frame exactly; worst preview patch-mean error was `2.49e-5` output levels.
- On Apple M4 Pro/Metal with 256 bins, 256x256 waveform, 256x256 vectorscope,
  and two patches, warmed 533x800 Output analysis took `7.158 ms` median over
  five runs. The same analysis without `long_edge` at 3072x4608 took `31.950 ms`
  median over three warmed runs. The exact output pass adds one transient
  `Rgba8Unorm` analysis texture but no frame-sized readback. Interactive loops
  should still bound work with `long_edge`; no analysis caching was added. The
  normal finite scope path issues up to 9 atomic increments per execution pixel:
  four histogram updates, one waveform, one vectorscope, and at most three
  clipping counters because a channel's low and high clipping conditions are
  mutually exclusive. Image non-finite detection adds one atomic on its error
  path.
- The selected private RAW contains architecture, sky, vegetation, and a neutral
  wall but no reliable skin-tone region. Skin and other semantic patch categories
  remain generic caller-chosen coordinates; no camera, scene, or crop is encoded
  in the API or tests.
- B03 real-RAW persistence acceptance saved and reloaded a grading graph for
  Sony ILCE-7CM2 `DSC00971.ARW` (3072x4608, source hash
  `sha256:ab97c50324e6fa61bec7e9ad203183aee500baf3eb3cb032031e0d390c14cf2f`)
  using white balance, saturation, exposure, contrast, and two named outputs;
  the document was 1720 bytes. Loaded and original 533x800 sRGB and Display P3
  pixels were identical. Normalized ICC hashes matched (sRGB
  `8997bb5350e850cea9430b1afea00d5aedd13362868132546103471397d23bf8`,
  Display P3
  `5a3c7943d2cde0e24acef75bf0c99d1649c51e0dec92370899a9b69323725a91`).
  Missing bindings and decoder-version, format, and profile-incompatible
  bindings all raised `GraphError` with explicit messages.
- CI is configured to run the macOS and Linux jobs plus a separate artifact
  comparison. GitHub-hosted execution was not observed in this local run and is
  not claimed as verified.

Performance validation remains assigned to named hardware profiles. Lavapipe is
not used for any latency or throughput conclusion.
