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

CI should run on macOS and Linux when practical.

Headless Linux CI may use a software graphics adapter. That validates correctness,
not performance. GPU performance benchmarks run on named hardware profiles.

Conformance output compares:

- Output dimensions.
- Color space and metadata.
- Image difference metrics.
- Statistics.
- Graph serialization.
- Cache behavior.

Cross-backend floating-point differences are accepted only inside documented
tolerances. A difference outside tolerance is a release blocker.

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
