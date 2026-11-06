# Inspection and Scopes

## 1. Purpose

Inspection is the numerical feedback path for an AI or Python grading loop. It
answers questions about a selected graph point without exporting full-resolution
pixels to Python.

```python
analysis = engine.analyze(
    node,
    bins=256,
    waveform_width=256,
    waveform_levels=256,
    vectorscope_size=256,
    patches=[
        (0.30, 0.20, 0.12, 0.16),  # shadow detail
        (0.45, 0.42, 0.10, 0.12),  # skin
        (0.05, 0.05, 0.25, 0.20),  # sky
    ],
    long_edge=2048,
)
```

`Engine.analyze` accepts either an Image `Node`, an Output `Node`, or a typed
`Mask`:

| Target | Result | Declared analysis space |
| --- | --- | --- |
| Image node | `ImageAnalysis` | The node's declared space (`rec2020-linear`, another supported linear space, or an encoded space) |
| sRGB output node | `ImageAnalysis` | `srgb-encoded` |
| Display P3 output node | `ImageAnalysis` | `display-p3-encoded` |
| Mask node | `MaskAnalysis` | `mask-coverage` |

Inspection evaluates only the requested node and its reachable dependencies. It
does not require an Output node, serialize a graph, or render an unrelated final
output branch.

## 2. No full-frame Python transfer

The requested graph point is evaluated on the GPU into typed `RGBA32Float`.
Image-node scope and patch reductions run in WGSL over that texture. Output-node
analysis runs the same `output.wgsl` pass as export into one `Rgba8Unorm`
analysis texture, then reduces the normalized stored levels in WGSL. Only
bounded counter buffers and patch summaries are read back to Rust, which then
exposes bounded NumPy arrays.

The encoded analysis texture is never copied or read back as a full frame.
`Engine.render` uses a separate texture and readback buffer for its `Frame`;
inspection does not allocate or execute that readback path. Reusing the actual
output pipeline and storage format makes analysis agree with same-build
`Rgba8Unorm` conversion at every rounding boundary instead of duplicating the
hardware's storage rule in another shader expression.

All counts are `uint64` NumPy arrays, although GPU atomics use `uint32`; analysis
rejects images with more pixels than a `uint32` counter can represent.

## 3. Image and output spaces

### 3.1 Image nodes

Image analysis is performed in the image node's declared space and is not
clipped. Working-space nodes normally evaluate as scene-linear Rec.2020, while
an explicit `color.convert` may produce another supported linear or encoded
space.

Histogram binning clamps a channel to `[0, 1]`. Patch minimum, maximum, and mean
values are not clamped, so HDR highlights and negative values remain visible in
patch data.

Luminance uses the selected RGB primaries. For Rec.2020 it is:

```text
Y = 0.262700 R + 0.677998 G + 0.059302 B
```

Image analysis rejects an execution image when any RGB channel is NaN or
infinite. It raises `AnalysisError` instead of returning partially corrupted
histograms or patch extrema. This also applies to requested patches. Finite HDR
and negative typed image values remain valid patch data; histogram and clipping
rules below define how they are binned and counted.

### 3.2 Output nodes

Output analysis is performed in the node's encoded target space:

- `srgb-encoded` for an sRGB output.
- `display-p3-encoded` for a Display P3 output.

RGB values are the output-referred target primaries after the scene-linear
transform and sRGB transfer function. The value is written to an
`Rgba8Unorm` analysis texture through the exact output pipeline:

```text
encoded = output_encode(linear)
stored = Rgba8Unorm storage conversion of encoded
analyzed = stored / 255
```

`output.wgsl` and `output_encoding.wgsl` define the transfer and non-finite
normalization once. Analysis does not reimplement quantization: it consumes the
stored texture result. Rounding at exact 8-bit boundaries therefore cannot
diverge between analysis and a same-build stored frame.

Patch values, scopes, and clipping therefore describe the actual 8-bit output
path while analysis transfers no image-sized readback. The values are normalized
to `0..1`, not `0..255`. Output analysis costs one transient `Rgba8Unorm`
analysis texture at four bytes per execution pixel until reductions finish.

For Output nodes, non-finite scene-linear input follows the frame path: NaN is
normalized to zero and infinities saturate through the `[0, 1]` clamp (`-inf` to
`0`, `+inf` to `1`). Output analysis and the stored RGBA8 frame therefore agree
for these values. Image-node analysis remains strict and rejects them as
described in section 3.1.

Encoded "luminance" is target-space luma computed by applying the target's RGB
luminance coefficients directly to quantized encoded channels. It is not
linear-light output luminance and must not be compared numerically with
Image-node Rec.2020 linear luminance:

| Space | Weights |
| --- | --- |
| sRGB | `0.212673, 0.715152, 0.072175` |
| Display P3 | `0.228975, 0.691739, 0.079287` |

Image and output scopes are never mixed in one result. Selection is based on the
target handle; an Output node does not silently report its upstream linear
values.

## 4. Histograms and clipping

`rgb_histogram` has shape `(3, bins)`. `luminance_histogram` has shape `(bins,)`.

Histograms and waveform rows use the fixed normalized domain `0..1`.
Vectorscope uses fixed `-0.5..0.5` Cb and Cr axes. Out-of-range Image-node
scene-linear values do not expand or shift bins: values below zero enter the
first bin and values above one enter the last bin. Output-node values are
quantized and clamped to `0..1`. Mask coverage uses the same `0..1` domain as
the luminance histograms.

For a finite value `v`:

```text
index = min(floor(clamp(v, 0, 1) * bins), bins - 1)
```

Each bin is lower-inclusive. A value of exactly `1.0` belongs to the final bin.
All pixels contribute exactly once to every RGB channel histogram and once to
the luminance histogram.

Clipping counts and percentages are per channel:

- Low clipping: `value <= 0.0`.
- High clipping: `value >= 1.0`.

For Image nodes, these tests use the node's unclamped declared channels. For
Output nodes, they use encoded channels. Percentages divide channel clipping
counts by the image pixel count.

## 5. Percentiles

The result exposes levels `(0.01, 0.50, 0.99)` for each channel and luminance.
Percentiles are derived from the same bounded histograms:

1. Set the target rank to `percentile * pixel_count`.
2. Accumulate bins in ascending order.
3. Select the first bin whose cumulative count is at least the target rank.
4. Return that bin's midpoint, `(index + 0.5) / bins`.

This definition is deterministic and identical across backends for identical
histograms. It is a histogram approximation, not exact order-statistic
interpolation over every source sample. Increase `bins` when tighter percentile
precision matters.

## 6. Waveform

`waveform` has shape `(waveform_levels, waveform_width)`.

- Columns divide normalized image `x` into equal bins from left to right.
- Rows divide analyzed luminance into equal bins from low to high.
- Each cell is the number of pixels in that image-column and luminance bin.

The sum of all waveform cells equals the analysis pixel count. Waveform does not
report luminance maxima per column; it preserves the full distribution.

## 7. Vectorscope

`vectorscope` has shape `(vectorscope_size, vectorscope_size)`.

- Columns are Cb from `-0.5` at the left to `+0.5` at the right.
- Rows are Cr from `-0.5` at the top to `+0.5` at the bottom.
- Neutral colors land at the center.

Given analyzed channels and analyzed luminance `Y`:

```text
Cb = (B - Y) / (2 * (1 - Kb))
Cr = (R - Y) / (2 * (1 - Kr))
```

`Kb` and `Kr` are the target-space blue and red luminance weights. Cb and Cr are
clamped to `[-0.5, 0.5]` before binning. The sum of all vectorscope cells equals
the analysis pixel count.

## 8. Normalized patches

Each requested patch is `(x, y, width, height)` in normalized upright image
coordinates:

- Coordinates must be finite and nonnegative.
- Width and height must be positive.
- The rectangle must lie inside `[0, 1]` on both axes.

The analyzed pixel rectangle is:

```text
x0 = floor(x * image_width)
y0 = floor(y * image_height)
x1 = ceil((x + patch_width) * image_width)
y1 = ceil((y + patch_height) * image_height)
```

The lower bound is inclusive and the upper bound is exclusive, clamped to image
dimensions. After float rounding, the start is clamped to the final row/column
and the end is forced to at least one pixel beyond it. Every validated normalized
rectangle therefore selects at least one pixel, including rectangles that touch
the right or bottom edge.

Patch statistics report pixel count plus RGB and luminance minimum, maximum,
and mean. Extrema are initialized from the first valid sample; no finite
sentinel limits HDR or negative values. Values use the declared analysis space
and follow its clamping rules.

## 9. Mask coverage

Passing a `Mask` to `Engine.analyze` returns `MaskAnalysis`, not image color
statistics:

- Execution dimensions and resampling diagnostics.
- Coverage minimum, maximum, and mean in `[0, 1]`.
- A bounded coverage histogram using the same bin rule.

Mask inversion is included in the summary. Image patches are rejected for mask
targets because masks have no RGB color. Passing an empty patch sequence to a
mask is valid; any non-empty sequence raises `AnalysisError`.

## 10. Preview resolution

`long_edge` follows render semantics. Decoded sources are area-averaged in
scene-linear RGBA before graph execution, synthetic sources are generated at
execution size, and normalized spatial parameters use execution dimensions.

`analysis.diagnostics` reports:

- `definition_width`, `definition_height`
- `execution_width`, `execution_height`
- `resampling_policy`
- `analysis_space`

Pixel counts, histograms, waveform, vectorscope, patches, and mask coverage all
describe the execution image.

## 11. Limits and errors

| Item | Limit |
| --- | --- |
| Histogram bins | `4..=1024` |
| Waveform width | `2..=1024` |
| Waveform levels | `2..=1024` |
| Vectorscope size | `2..=1024` |
| Patches per image analysis | `32` |
| Total returned elements | `1,048,576` |
| Pixel count | At most `u32::MAX` |
| Storage buffer | At most the adapter's reported binding limit |

The storage-buffer check uses the live `Engine.capabilities` value. Invalid
bins, dimensions, normalized rectangles, patch counts, or total element counts
raise `AnalysisError`, which subclasses `ValueError`. An object that is neither a
Node nor a Mask raises `TypeError`. Missing GPU capabilities continue to raise
`CapabilityError`; oversized source textures raise `ImageTooLargeError`.

## 12. Determinism and cost

All scope counters are exact `uint32` GPU atomics, widened to `uint64` on
return. Histogram, waveform, vectorscope, clipping, and mask-histogram counts
are deterministic for identical execution pixels and must match exactly across
conforming backends. Percentiles are derived only from those integer counts.
Different execution pixels can follow from backend-specific upstream `f32`
evaluation, so cross-backend exactness is conditional on identical pixels.

Patch extrema are exact for identical execution pixels. Each patch or mask
workgroup reduces its 64x64 tile with local `f32` sums, then writes a small
partial buffer. Rust aggregates those partials in `f64` and applies the final
division there. Patches execute sequentially, so memory is bounded by one patch
rather than growing with patch count, and only bounded summaries are read back.
Partial-buffer size still grows linearly with the number of 64x64 workgroups,
and therefore with execution-image area.

The analytic symmetric-gradient acceptance checks require absolute mean error
below `2e-7` at both 4097x4097 (patch) and 12000x9000 (mask). Backends may still
order local `f32` additions differently, so cross-platform conformance allows
`2e-5` absolute error for patch and mask sums. Repeated analysis on one backend
is expected to remain within that cross-platform tolerance.

On the normal finite Image/Output path, the scope pass issues at most nine atomic
increments per execution pixel: four histograms, one waveform, one vectorscope,
and at most three clipping counters because low and high clipping are mutually
exclusive for a channel. Image analysis that detects a non-finite sample also
performs one detection-counter atomic before returning `AnalysisError`. Mask
histogram analysis issues one atomic per pixel; its coverage scalar summary uses
workgroup partials rather than global atomics. Cost still grows with execution
dimensions. Use `long_edge` to choose a bounded preview size for an interactive
AI grading loop. Omitting it analyzes the full graph definition and is
appropriate when full-resolution statistics are specifically required; there
is no implicit caching or resolution cap.

## 13. AI grading loop

A practical loop compares stable normalized patches and bounded global scope
data after each change:

```python
source_analysis = engine.analyze(source, bins=256)
shadow_before = source_analysis.rgb_percentiles[:, 0]

graded = graph.exposure(source, ev=0.4)
graded_analysis = engine.analyze(
    graded,
    patches=[(0.30, 0.20, 0.12, 0.16)],
)

print(shadow_before)
print(graded_analysis.rgb_histogram)
print(graded_analysis.patches[0].rgb_mean)
```

The arrays are diagnostics, not an alternate pixel-editing transport. Creative
work remains in the typed graph and executes through the same GPU renderer.
