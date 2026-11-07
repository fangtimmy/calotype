# Testing Strategy

## 1. Goals

Tests must protect behavior across cameras, formats, platforms, and graph shapes.
They must not encode one contributor's hardware or photo library as the product
definition.

The strategy has four layers:

1. Pure unit tests.
2. Graph and SDK integration tests.
3. Cross-platform and decoder/profile conformance tests.
4. Performance and memory benchmarks.

## 2. Synthetic-first fixtures

Prefer synthetic images for core behavior:

- Solid colors and neutral patches.
- Linear and nonlinear gradients.
- Checkerboards and high-frequency edges.
- Known alpha and mask patterns.
- Out-of-range and HDR values.
- Images larger than one tile.
- CFA mosaics generated from known RGB scenes.

Synthetic fixtures make failures reproducible and keep camera-specific test data
out of generic tests.

## 3. Test categories

### 3.1 Unit tests

Cover:

- Matrix and transfer functions.
- Color-space conversions.
- Curve interpolation.
- Piecewise-linear RGB curves against widening f64 test evaluation, including
  endpoint extrapolation, independent channels, identity, negative inputs, and
  values above one.
- Shared Rec.2020/OKLab conversion and OKLCh adjustment against CPU reference
  arithmetic for colored, neutral, negative-luminance, and HDR samples.
- Eight-band OKLCh center, midpoint blending, circular wrap, neutral-chroma, and
  zero-denominator behavior.
- Node parameter validation.
- Mask coordinate mapping.
- Brush stroke geometry, feathering, overlap, and erase order.
- Mask blur identity, impulse response, constant-field preservation, and edge
  behavior.
- Gaussian image blur, local contrast, and edge-aware denoise identity, alpha,
  halo, boundary, non-finite, negative, and above-one behavior.
- Imported raster-mask grayscale/alpha interpretation, EXIF orientation,
  content hashes, explicit load bindings, dimension mismatch, and preview
  resampling.
- Crop pixel-bound snapping and identity, expanded rotation bounds and
  transparent corners, exact scale dimensions, unclamped RGB, straight alpha,
  contiguous geometry composition, preview/export scaling, and geometry cache
  invalidation.
- Explicit mask transforms through nested crop/rotate/scale paths, rejection of
  reverse/unrelated/implicit frame changes, and frame-aware blend/mask
  validation.
- Non-overlapping mask tile coverage and source-region halo expansion.
- Full-frame versus tiled execution for per-pixel chains, decoded previews,
  branched masks, multiple outputs, mask blur constant fields, impulses, image
  boundaries, inversion, and mask composition.
- Synthetic and decoded tile-local uploads that stay below adapter texture and
  memory limits without allocating a full-frame source or intermediate.
- Planner bounds for interior tiles with non-zero halo and shifted source
  windows, independent of the clipped tile at the image origin.
- Extreme area-downsample ratios across tile edges, including source-window
  clamping and full-frame equivalence.
- Tiled image, Output, and mask analysis with global waveform and patch
  coordinates and exact histogram/scope equivalence.
- Per-tile cache keys, bounded usage, warm encoded-output reuse, and bypass
  equivalence.
- Tile halo calculations.
- Serialization and canonical hashing.
- Per-node CPU reference evaluators for pointwise grading nodes and the
  separable Gaussian blur oracle, kept independent of the GPU renderer and
  compared to GPU output within documented f32 tolerances.
- Fixed composition oracles for exposure-after-contrast and
  white-balance-after-saturation, plus a cross-platform geometry/mask-transform
  conformance output that runs alongside `grading-mask-chain-v3`.
- The versioned `performance-scenarios-v1` benchmark for 2K preview, repeated
  preview, single-parameter change, and bounded-memory tiled export.
- Deterministic malformed-input fuzz harnesses for file probing, graph JSON,
  ICC/encoded probing, LUT tables, and raster masks, asserting typed errors
  instead of panics.
- Device-loss and out-of-memory classification through one-byte-budget
  `ImageTooLarge` tests, capability and storage-limit tests, and explicit
  error-kind checks for device loss, decode limits, and adapter failures.
- Error classification.

### 3.2 SDK contract tests

Cover:

- Resource ownership and close behavior.
- Path-like input handling.
- Typed exceptions.
- GIL release during long operations.
- Deterministic render results.
- Graph save/load round trips.
- Bounded analysis NumPy export.
- Multiple engines and images in one process.

### 3.3 Graph tests

Cover:

- Cycle rejection.
- Port type mismatch.
- Shared branches.
- Dead node pruning.
- Multi-output graphs.
- Cache invalidation after a leaf change.
- Cache reuse across independent branches.
- Cache reuse across preview scales through the full decoded source.
- Cache hit/miss/eviction diagnostics and explicit cache bypass.
- Pinned-resource survival, LRU eviction, and bounded cache accounting.
- Byte-identical cached and bypassed output after budget pressure.
- Preview/full-resolution consistency.
- Preview source resampling for high-frequency and impulse patterns.
- Preview execution allocation bounds and render diagnostics.
- Deterministic graph and node document hashes.
- Source binding by content, decoder/version, format, and profile identity.
- Unknown schema, version, field, node type, parameter field, and port kind
  rejection.

### 3.4 Color tests

Cover:

- Known input/output matrices.
- Round trips where mathematically valid.
- Camera profile fixtures independent of one camera.
- RGB curve anchors reject non-finite values, out-of-range x, duplicate x, and
  channel counts outside `2..=32`; curve outputs remain unclamped.
- Global and banded OKLCh controls preserve alpha, preserve neutral pixels where
  specified, and fall back to the original RGB on non-finite arithmetic.
- New grading nodes serialize at version 1, produce distinct recursive hashes
  for changed parameters, and match full-frame output under tiled execution.
- Built-in sRGB and Display P3 profile input and output.
- Explicit failure for unsupported ICC profiles.
- LUT interpolation.
- Bounded `.cube` parsing, domains, exact table counts, and red-fastest 3D order.
- Identity 1D/3D LUT behavior and alpha preservation.
- Straight-alpha opacity and every blend mode.
- Full-frame versus tiled LUT, color-conversion, and compositing equivalence.
- LUT and profile version sensitivity in serialization, node hashes, and cache
  identity.
- Out-of-gamut and clipping behavior.
- Deterministic output dither and tile-safe global coordinates.
- Output dither and bit-depth policy.
- No intermediate clipping before output.

### 3.5 RAW and input tests

Cover:

- Content-based probing.
- Extension/content disagreement.
- Encoded PNG detection when the extension names a RAW format.
- JPEG, PNG, and TIFF decoding into the shared scene-linear path.
- 8-bit and 16-bit encoded precision, grayscale replication, and straight alpha.
- Embedded sRGB and Display P3 ICC recognition.
- PNG `cHRM` acceptance for sRGB and explicit rejection of non-sRGB
  chromaticities without ICC.
- TIFF associated-alpha metadata and unpremultiplication before transfer
  decoding.
- Untagged JPEG/PNG conventions, untagged TIFF rejection, and unsupported or
  malformed ICC rejection.
- Encoded EXIF orientation and preservation of the original orientation value.
- Animated PNG, HEIF/AVIF, and explicit decode-limit errors.
- TIFF structural markers prevent RAW or embedded-preview fallback to the
  encoded-image decoder.
- Dynamic black and white levels.
- Per-channel metadata.
- Multiple CFA layouts where supported.
- LinearRaw and demosaiced RGB.
- Orientation and crop metadata.
- Missing profiles.
- Corrupt and truncated files.
- Encoded image profiles.

The private validation corpus may be broad, but committed fixtures must be small
and legally distributable.

Synthetic encoded fixtures are generated in tests rather than committed as
camera-specific images. The TIFF ICC fixture is produced with the Rust encoder
and normalized to the ICC tag's required TIFF `UNDEFINED` field type before
decoding.

The first RAW implementation is manually checked against a private camera corpus
for metadata, orientation, visual sanity, and preview latency. Those local files
are not repository dependencies; automated tests cover decoder failure at the SDK
boundary until small redistributable RAW fixtures are added.

### 3.6 GPU tests

Cover:

- Required format support.
- Adapter texture, storage-format, filtering, and workgroup capability queries.
- Typed image-too-large rejection when even a 1x1 tile cannot fit.
- Full-frame and tiled equivalence.
- GPU 1D linear and 3D trilinear LUT reference values.
- LUT/color-conversion/composite full-frame versus tiled byte equality.
- Filter overlap at tile boundaries.
- Color transform tolerance.
- Mask/composite tolerance.
- Cache reuse and eviction.
- Full-resolution source and execution-sized Image cache separation without
  double-counting one texture.
- Device-loss error handling.
- Out-of-memory behavior.
- GPU scope, waveform, vectorscope, patch, and mask reduction correctness.
- Reachable-subgraph analysis without an Output node.
- Analysis readback bounds and absence of a frame-sized encoded-output readback
  in both full-frame and tiled execution.
- Invalid analysis bins, dimensions, patch counts, and returned element totals.

## 4. Cross-platform conformance

CI runs the same source checkout on macOS/Metal and Linux/Vulkan. The Linux job
uses Mesa lavapipe in a Debian container, so it proves shader and API
correctness but contributes no performance result.

### 4.1 Deterministic fixture

`tests/conformance/render_fixture.py` builds `grading-mask-chain-v3` entirely
from the SDK's procedural test pattern. The graph includes white balance,
exposure, contrast, all four tone zones, RGB curves, global and eight-band OKLCh
controls, three-way grading, selective color, black-and-white mixing, brush and
radial masks, mask combination, mask blur, masked exposure fusion, and
sRGB/Display P3 output. A separate high-exposure monochrome branch uses opacity
to carry alpha `115/255` through the black-and-white mixer. The fixture extracts
the alpha channel from the RGBA PNG and records its exact bytes separately from
RGB; cross-platform comparison requires those alpha bytes to match even when
the normal RGB tolerance path is used. The RGB curve produces negative shadow
values and the exposure branch carries highlights above one into the new nodes.
It renders at a presentation definition of 320x200 and an execution size of
160x100.

The script writes:

- PNG outputs and raw RGB8 bytes for each color space.
- Output dimensions, color space, definition/execution size, and resampling.
- Adapter, driver, backend, and capability limits.
- Channel range, luminance, and clipping statistics.
- A selected scene-linear upstream Image analysis and per-output RGB/luminance
  histograms, waveform, vectorscope, clipping counts, percentiles, and patch
  summaries.
- Typed mask coverage extrema, mean, and histogram.
- ICC profile size and semantic hash.

The ICC creation timestamp at header bytes 24 through 35 is excluded from the
semantic hash. That field is intentionally generated at profile creation time;
all other ICC bytes must match.

### 4.2 Acceptance tolerance

Cross-backend comparison is performed by `tests/conformance/compare.py`.
Dimensions, color space, execution diagnostics, output names, and ICC semantics
must match exactly. Pixel and statistic differences must satisfy all of:

| Measurement | Maximum difference |
| --- | --- |
| Per-channel encoded pixel value | 3 levels out of 255 |
| Normalized RGB RMSE | 0.003 |
| PSNR | At least 40 dB |
| Channel min/max statistic | 1 level |
| Mean luminance | 1/255 |
| Low/high clipping percentage | 0.1 percentage point |
| Patch/mask scalar summaries | `2e-5` absolute |

A same-platform comparison between a source build and an installed wheel must
be pixel-identical. For identical execution pixels, RGB/luminance histogram,
waveform, vectorscope, clipping, percentile, and mask-histogram counts are exact
integer reductions and must match exactly. When conforming backends legitimately
store adjacent 8-bit levels for a small number of pixels, cross-platform count
differences are accepted only up to an L1 bound of twice the number of differing
pixels, and percentile values may differ by at most one histogram bin. Each
build's analysis must still match its own actual RGBA8 bytes exactly, so this
bounded comparison cannot hide an analysis defect. Patch and mask scalar
extrema/means may differ by at most `2e-5` because workgroup-local `f32` sums can
be ordered differently by conforming backends. The scene-linear upstream Image
analysis has no encoded-byte oracle, so its cross-platform integer count L1
distance is additionally bounded by `2`. Cross-platform differences outside the
table and these count bounds are a release blocker.

Every conformance output manifest also contains an `analysis_oracle` derived
from that same build's actual RGBA8 output bytes. The fixture and comparator
require the analysis RGB and luminance histograms, clipping counts, all
percentiles, waveform, vectorscope, scope dimensions, and patch
count/min/max/means to agree with that oracle. This avoids accepting a buggy
analysis merely because two backends share the same bug. The fixture includes a
97x61 exposure case with a patch on the known 8-bit rounding boundary.

The quantization-boundary case is checked against each build's own RGBA8 bytes.
Its scene-linear input sits at a transfer-function rounding boundary, so
conforming Metal and Vulkan `f32` evaluation can store adjacent 8-bit levels
(the current acceptance builds produce 153 versus 154). Luma-dependent fields
use a bounded oracle check in this one fixture: dimensions and totals must be
exact, and the L1 distance from the NumPy reference is bounded by the number of
pixels near a luma or chroma bin boundary. The fixture uses a conservative
`4e-6` absolute luma error envelope and allows at most two changed vectorscope
cells per uncertain pixel. Luma percentiles are checked against the analysis's
own exact luminance histogram. RGB histograms, clipping, RGB percentiles,
selected patch pixels, and patch byte extrema remain exact; patch scalar means
retain the documented `2e-5` tolerance. Normal sRGB and Display P3 outputs do
not use this exception: every waveform, vectorscope, and luminance-percentile
value must exactly match their same-build RGBA8 oracle.

The B02 acceptance run between `macos-m4pro-metal` and
`linux-bookworm-arm64-lavapipe` produced identical RGB bytes for both outputs
(maximum channel delta 0, normalized RMSE 0). The quantization-boundary fixture
is the deliberate exception: its actual RGBA8 bytes can differ by one level
between backends, while each build's analysis must match its own frame.

### 4.3 Reproducing locally

macOS:

```bash
./scripts/verify.sh macos /tmp/calotype-macos-artifacts
```

Linux:

```bash
CALOTYPE_LINUX_ARTIFACTS=/tmp/calotype-linux-artifacts \
  ./scripts/test-linux-container.sh
```

Compare the artifacts:

```bash
uv run python tests/conformance/compare.py \
  --reference /tmp/calotype-macos-artifacts/conformance \
  --candidate /tmp/calotype-linux-artifacts/conformance
```

Both verification paths run the full Rust, Clippy, Ruff, Python SDK, synthetic
GPU render, abi3 wheel build, clean-environment wheel installation, and wheel
render smoke test. The GitHub Actions matrix uploads both conformance artifacts
and runs the final comparison in a third job.

The Linux container does not mount the host repository. Docker copies the source
into the image, excludes native libraries and existing build directories from
the build context, and mounts only the artifacts directory writable. In
particular, `maturin develop` inside the container cannot overwrite the host
`python/calotype/_native.abi3.so`.

### 4.4 Graph persistence acceptance

B03 uses two complementary validation layers:

- Rust tests construct a graph containing every implemented node type, multiple
  sources, masks, branches, and two named outputs. They assert repeated
  serialization is byte-identical, `save -> load -> save` is byte-identical,
  every parameter field is preserved, and canonical node hashes are independent
  of append-only node IDs but sensitive to parameters and upstream source
  content.
- Node registry tests verify that encoded versions come from each node type's
  registry entry and that an unknown version is rejected for that exact type.
- A loaded graph is extended with a new branch and named output, saved, and
  loaded again; the appended output renders identically after reload.
- Python SDK tests exercise `to_json`, `save`, `from_json`, `load`,
  `output_handle`, and `output_names`, then render the original and restored
  graph and compare RGB bytes for both sRGB and Display P3.

Negative tests cover malformed JSON, unknown schema/version, unknown node
type/version, unknown document and parameter fields, unknown port kinds,
forward references, missing source bindings, duplicate bindings with the same
identity, and incompatible decoder, format, or profile metadata.

`Graph.from_json` and `Graph.load` snapshot explicit `Photo` bindings while
holding the GIL, then parse and bind sources with the GIL released. `Graph.save`
serializes under the graph lock, releases the lock, and writes the canonical
bytes with the GIL released.

Private corpus acceptance saves a real Sony RAW graph, reloads it with the same
opened `Photo`, and compares both output color spaces pixel-for-pixel. The
normalized ICC-profile hashes must match. Test files and camera names are
evidence only; no source path or camera identity enters public defaults.

### 4.5 Analysis acceptance

B04 uses analytic procedural fixtures with values placed in known histogram,
waveform, and vectorscope bins. Rust tests verify:

- Exact RGB and luminance counts, clipping counts, and histogram percentile
  midpoints for Image and Output targets.
- The declared scene-linear Rec.2020 versus encoded target space.
- Output analysis quantization and clipping agreement with the actual
  same-build `Rgba8Unorm` output frame.
- Analysis agreement with an oracle reconstructed from the same-build RGBA8
  bytes, including exact RGB histogram counts and patch values at 8-bit
  rounding boundaries.
- Exact waveform and vectorscope placements and total counts.
- Patch pixel bounds and mean/min/max values, including negative and HDR
  scene-linear values.
- Non-finite rules: Image analysis rejects NaN and infinities; Output analysis
  matches the stored frame's NaN-to-zero and infinity saturation behavior.
- Workgroup-local scalar reduction precision at 4097x4097 and 12000x9000, with
  `f64` CPU aggregation and no finite sentinels.
- Constant, hard-edge, and soft-edge mask coverage.
- Selected upstream points on branched graphs without an Output node.
- Analysis limits, normalized patch validation, storage-buffer limits, and
  `uint32` pixel-count rejection.
- Right/bottom-edge patches still select one pixel after normalized float
  rectangle rounding.

The GPU test harness records each readback's label and byte count. A normal
inspection may read back bounded scope counters and patch summary buffers and
may allocate one `Rgba8Unorm` analysis texture, but it creates no frame-sized
encoded-output readback. Instrumentation is test-only; production code does not
expose a diagnostic flag.

Python tests exercise the same API with preview `long_edge`, selected upstream
Image nodes, Display P3 Output nodes, typed masks, NumPy shapes and dtypes, and
typed validation errors. Real-camera RAW files are manual acceptance evidence;
generic tests use synthetic fixtures.

## 5. Reference implementation

A CPU reference implementation may exist for testing complex color and graph
semantics.

Rules:

- It is not a public fallback.
- It is not part of the product performance path.
- It may support only the operations needed for conformance.
- Its output defines expected semantics, not necessarily exact GPU bit patterns.

Bidirectional tests compare GPU and reference output. Reference code must not
duplicate product logic blindly; where practical, shared parameter definitions
and color transforms reduce drift.

## 6. Determinism tests

For the same engine version, profile set, graph, and input:

- Graph serialization is byte-stable or canonicalized.
- Cache keys are stable.
- Repeated renders produce identical or tolerance-bounded results.
- Random dither and grain use explicit seeds.
- Node execution order for independent branches does not affect output.

## 7. Property testing

Use property tests for:

- Arbitrary DAG acyclicity.
- Port type safety.
- Curve monotonicity where required.
- Color matrix dimension checks.
- Tile coverage without gaps or overlaps.
- Cache-key sensitivity.
- Serialization round trips.

## 8. Fuzzing

Fuzz targets:

- File probing.
- RAW/TIFF metadata parsers.
- Profile and LUT loaders.
- Graph JSON deserialization.
- Shader parameter deserialization.

No panic from untrusted input may escape the native boundary.

## 9. Performance benchmarks

Benchmarks are versioned scenarios:

- Image dimensions.
- Graph template.
- Cache state.
- Output size.
- Hardware profile.

Record at least:

- Wall time.
- CPU time.
- GPU submission and completion time when available.
- Peak memory.
- Readback time.
- Encode time.

Performance regressions should be compared against the same hardware class.
Cross-hardware comparisons are informative, not release gates.

The internal `common-grading-v1` scenario builds a 2048x1365 synthetic source
through the blacks, shadows, highlights, whites, exposure, and display-output
nodes. It discards one pipeline-compilation warmup, takes seven-run medians, and
records adapter, backend, dimensions, graph shape, and cache diagnostics. The
three measurements are deliberately separate:

- Full cache-miss graph execution with a warm source entry, fresh grading/output
  keys, output encoding, and readback: budget under `100 ms`.
- A new single-leaf node sharing an already cached upstream branch: budget under
  `50 ms`.
- A repeated unchanged output served by the encoded-output cache: recorded for
  latency only and never reported as graph-execution performance.

Run it in release mode:

```bash
cargo test -p calotype-core --release common_grading_v1_benchmark -- --ignored --nocapture
```

The `brush-mask-1024-v1` scenario uses one 1024-point stroke at 2048x1365,
discards one warmup, and takes a seven-run median. It records adapter, backend,
dimensions, graph shape, and cache diagnostics and requires the median to be
under `50 ms` on the enforced profiling profile. The unindexed brush path is
the correctness fallback; bounded tile-segment indexing is used for large
strokes.

```bash
cargo test -p calotype-core --release brush_mask_1024_point_benchmark -- --ignored --nocapture
```

The performance gate profile is `github-macos-26-metal` on GitHub's macOS 26
Apple Paravirtual Metal runner. Unprofiled adapters still emit the complete
report and `within_budget` result but do not fail the test. Set
`CALOTYPE_ENFORCE_BENCHMARK_BUDGET=1` to enforce the same budgets on another
same-class profiling host.

## 10. Fixture policy

Committed test data must be:

- Small.
- Redistributable.
- Versioned.
- Described by provenance.
- Free of personal metadata.

Large camera corpora remain local or in an external artifact store. Tests that
require them must be marked and skipped cleanly when absent.

No core test names or assertions may imply that a particular camera is the only
valid input.

## 11. Release gates

A release requires:

- Unit and contract tests passing.
- macOS and Linux conformance passing.
- No unexplained visual regressions in golden cases.
- Decoder/profile failure paths tested.
- Performance scenarios within agreed budgets.
- No unresolved untrusted-input crash.
- Documentation matching the public API.
