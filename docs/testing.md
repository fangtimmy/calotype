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
- Node parameter validation.
- Mask coordinate mapping.
- Brush stroke geometry, feathering, overlap, and erase order.
- Mask blur identity, impulse response, constant-field preservation, and edge
  behavior.
- Non-overlapping mask tile coverage and source-region halo expansion.
- Full-frame versus tiled mask blur for constant fields, impulses, image
  boundaries, inversion, and mask composition.
- Tile halo calculations.
- Serialization and canonical hashing.
- Error classification.

### 3.2 SDK contract tests

Cover:

- Resource ownership and close behavior.
- Path-like input handling.
- Typed exceptions.
- GIL release during long operations.
- Deterministic render results.
- Graph save/load round trips.
- Diagnostic NumPy export.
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
- Built-in sRGB and Display P3 profile input and output.
- Explicit failure for unsupported ICC profiles.
- LUT interpolation.
- Out-of-gamut and clipping behavior.
- Output dither and bit-depth policy.
- No intermediate clipping before output.

### 3.5 RAW and input tests

Cover:

- Content-based probing.
- Extension/content disagreement.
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

The first RAW implementation is manually checked against a private camera corpus
for metadata, orientation, visual sanity, and preview latency. Those local files
are not repository dependencies; automated tests cover decoder failure at the SDK
boundary until small redistributable RAW fixtures are added.

### 3.6 GPU tests

Cover:

- Required format support.
- Adapter texture, storage-format, filtering, and workgroup capability queries.
- Typed image-too-large rejection before allocation.
- Full-frame and tiled equivalence.
- Filter overlap at tile boundaries.
- Color transform tolerance.
- Mask/composite tolerance.
- Cache reuse and eviction.
- Device-loss error handling.
- Out-of-memory behavior.

## 4. Cross-platform conformance

CI runs the same source checkout on macOS/Metal and Linux/Vulkan. The Linux job
uses Mesa lavapipe in a Debian container, so it proves shader and API
correctness but contributes no performance result.

### 4.1 Deterministic fixture

`tests/conformance/render_fixture.py` builds `grading-mask-chain-v1` entirely
from the SDK's procedural test pattern. The graph includes white balance,
exposure, contrast, three-way grading, selective color, brush and radial masks,
mask combination, mask blur, masked exposure fusion, and sRGB/Display P3 output.
It renders at a presentation definition of 320x200 and an execution size of
160x100.

The script writes:

- PNG outputs and raw RGB8 bytes for each color space.
- Output dimensions, color space, definition/execution size, and resampling.
- Adapter, driver, backend, and capability limits.
- Channel range, luminance, and clipping statistics.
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

A same-platform comparison between a source build and an installed wheel must
be pixel-identical. Cross-platform differences outside the table above are a
release blocker.

The B02 acceptance run between `macos-m4pro-metal` and
`linux-bookworm-arm64-lavapipe` produced identical RGB bytes for both outputs
(maximum channel delta 0, normalized RMSE 0). The tolerance remains as headroom
for other conforming floating-point implementations.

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
