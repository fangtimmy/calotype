# Work State

Updated: 2026-11-06
Branch: `rewrite/rust-core`
Latest feature commit: `feat: persist graph definitions` (B03).

## Objective

Iterate toward a general, cross-platform professional RAW grading engine:

- Rust core with one shared `wgpu`/WGSL rendering path.
- Python SDK as the only public interface.
- Scene-linear Rec.2020 working space with f32 GPU intermediates.
- Composable, free-form image DAG with no fixed grading pipeline.
- Every batch must pass real-RAW, color, performance, and full-suite validation
  before it is committed.

## Current State

- B02 adds a reproducible Debian/Linux container with Mesa lavapipe, a shared
  macOS/Linux verification script, deterministic cross-backend conformance
  fixture and comparison, abi3 wheel installation smoke tests, and a GitHub
  Actions macOS/Linux/compare matrix. The Linux source is copied into the image
  and the host repository is never mounted into the container.
- B03 adds the stable `calotype.graph` schema version 1. Every implemented node
  serializes a stable ID, type, implementation version, typed inputs/outputs,
  and explicit parameters. The schema discriminates Image, Mask, and Output
  ports so future Lut/Scalar kinds do not reinterpret existing documents.
- Node implementation versions are registered per node type. All current types
  are version 1, but a future version 2 for one operation can evolve without
  changing the accepted version of unrelated node types.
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
  node hashes for B05. No cross-render cache or invalidation behavior was added
  in B03.
- Implemented: RAW ingestion, white balance, exposure, saturation,
  scene-linear black/white point, log-luminance contrast, log-luminance tone
  curve, OKLCh selective color, three-way color grading, typed luminance,
  geometric, OKLCh color-range and freehand brush masks, typed mask blur,
  inversion and combination, masked blending, sRGB/Display P3 export, render
  analysis, a bounded diagnostic RGB view, and a one-image decoded-source cache.
- B01 separates graph definition dimensions from render execution dimensions.
  A preview uploads the cached decoded source once, applies an exact GPU
  area-average box filter in scene-linear RGBA, and executes every reachable
  image and mask node at the requested execution size. Synthetic sources are
  generated directly at execution size. The output pass only applies color
  conversion and encoding; the former full-resolution graph plus final bilinear
  shrink path has been removed.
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
  dimensions, and one of `none`, `area-average`, `procedural`, or `mixed`.
  Images beyond the current adapter limit raise `ImageTooLargeError`, a subclass
  of `CapabilityError`; missing required adapter features raise `CapabilityError`.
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
- Mask blur passes execute as non-overlapping 1024-pixel output tiles by
  default. Each tile's source rectangle expands by the blur radius on every side
  and clamps to image bounds, so adjacent tiles fetch overlapping halo regions
  without double-writing output pixels. All tile dispatches for a pass are
  submitted in one command buffer. Full-frame scheduling remains available as
  the internal equivalence reference. This first step still allocates
  full-frame mask textures; tile-local storage is not implemented yet.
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

## Next Batch

The authoritative execution queue is [PLAN.md](PLAN.md). The next batch is
`B04: Inspection and scopes`.

## Verification

Run before every batch commit:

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

- `scripts/verify.sh` passes from the same source on macOS Metal and in the
  Debian 12 arm64 Linux container.
- B03 passes `cargo fmt`, Clippy with `-D warnings`, 54 Rust tests, Ruff
  check/format, release `maturin develop`, and 22 Python tests.
- The Linux adapter is `llvmpipe (LLVM 15.0.6, 128 bits)` through Vulkan,
  Mesa 22.3.6, with all required f32/R32Float/RGBA8 storage capabilities.
- Built and installed wheels:
  `calotype-0.1.0-cp310-abi3-macosx_11_0_arm64.whl` and
  `calotype-0.1.0-cp310-abi3-manylinux_2_35_aarch64.whl`.
- Both wheels render the synthetic conformance graph from a clean environment
  and match their source build pixel-for-pixel.
- macOS Metal and Linux Vulkan/lavapipe produce pixel-identical sRGB and Display
  P3 conformance outputs. Adapter, color space, dimensions, ICC semantics, and
  output statistics also match.
- The Linux image contains its own source copy and never mounts the host
  repository. A full Linux run left the host
  `python/calotype/_native.abi3.so` hash unchanged and it remained a Mach-O
  arm64 binary; the host extension also imported successfully afterward.
- macOS real-RAW acceptance rendered Sony ILCE-7CM2 `DSC00971.ARW` from
  3072x4608 to an 800x1200 Display P3 preview with `area-average` resampling.
  The PNG contains a 600-byte Display P3 ICC profile.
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
