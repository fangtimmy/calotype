# Public Python API

## 1. Contract

The Python SDK is the only public interface.

It must be:

- Usable from ordinary Python scripts and notebooks.
- Typed and documented for AI-assisted code generation.
- Explicit about resource ownership.
- Independent of camera model, RAW format, GPU vendor, and operating system.
- Synchronous by default.
- Deterministic for the same inputs and versions.

The API does not expose command strings, a REPL grammar, or a protocol parser.

## 2. Import shape

```python
import calotype as ct
```

The top-level package exposes stable concepts and constructors. Lower-level
implementations remain private except where explicitly documented.

Illustrative API:

```python
with ct.Engine() as engine:
    photo = engine.open("input.nef")

    graph = ct.Graph()
    source = graph.source(photo)
    balanced = graph.white_balance(source, temperature=5200, tint=5)
    base = graph.exposure(balanced, ev=0.3)
    saturated = graph.saturation(base, amount=1.1)
    contrasted = graph.contrast(saturated, amount=0.15)
    leveled = graph.black_white_point(contrasted, black_point=0.005, white_point=0.95)
    split = graph.three_way_grade(
        leveled,
        shadows_hue=240,
        shadows_strength=0.15,
        highlights_hue=45,
        highlights_strength=0.1,
    )
    selected = graph.selective_color(
        split,
        hue=153,
        hue_range=50,
        feather=12,
        saturation_shift=8,
        lightness_shift=-3,
    )
    curve = graph.log_tone_curve(
        selected,
        points=[(-8, -8), (-2, -2.4), (0, 0), (2, 2.5), (8, 7)],
    )
    darker_highlights = graph.exposure(curve, ev=-0.4)
    highlights = graph.luminance_range_mask(
        curve,
        low_ev=0.5,
        high_ev=6.0,
        feather_ev=0.4,
    )
    localized = graph.blend(curve, darker_highlights, highlights)
    output = graph.output(
        localized,
        color_space="display-p3",
        gamut_mapping="compress",
        dither="ordered-8x8",
    )

    result = engine.render(output, long_edge=2400)
    result.save("preview.jpg")
    print(result.stats.mean_luminance)
```

## 3. Engine

The engine owns GPU and decoder resources.

```python
with ct.Engine() as engine:
    ...
```

The default engine:

- Selects the highest-performance available adapter.
- Uses the platform backend chosen by `wgpu`.
- Loads the default profile set.
- Initializes a default memory budget.

Optional configuration should stay small and capability-oriented:

```python
engine = ct.Engine(memory_budget_mb=4096)
```

`memory_budget_mb` bounds the process-local GPU texture cache and defaults to
1024. It must be positive. The budget covers logical texture payloads, not total
process GPU memory. `engine.memory_budget_bytes` reports the configured budget
and `engine.cache_used_bytes` reports current cache accounting.

Do not expose backend-specific tuning knobs in the first public API. Backend
selection diagnostics may be available through an inspection object.

The initialized engine reports the selected adapter's actual execution limits:

```python
capabilities = engine.capabilities
print(capabilities.max_texture_dimension_2d)
print(capabilities.rgba32float_storage)
print(capabilities.rgba32float_filterable)
```

`Capabilities` includes maximum 2D texture size, storage-buffer and compute
workgroup limits, storage support for `Rgba32Float`, `R32Float`, and
`Rgba8Unorm`, and whether `Rgba32Float` supports hardware filtering. These are
adapter observations, not portable constants.

## 4. Opening images

```python
photo = engine.open(path)
```

Opening performs format detection and may decode the file eagerly or prepare a
lazy source. The distinction is private; callers see one `Photo` handle.

The current supported input set is camera RAW formats supplied by rawler `0.8.0`
plus 8-bit or 16-bit JPEG, PNG, and TIFF. Content determines the decoder; file
extensions are not authoritative. HEIF/AVIF and floating-point encoded images
raise `UnsupportedFormatError` until supported.

The API accepts path-like objects and returns a source object with metadata:

```python
photo.width
photo.height
photo.orientation
photo.color_profile
photo.camera_profile
photo.source_hash
photo.metadata
```

Metadata is read-only. Fields vary by input format; unsupported values are
explicitly `None`, not fabricated defaults.

| Field | Meaning |
| --- | --- |
| `format` | Content-detected format name such as `ARW`, `JPEG`, `PNG`, or `TIFF` |
| `decoder` | Decoder name and pinned version |
| `color_profile` | `srgb`, `display-p3`, or `linear-rec2020` after input normalization |
| `camera_profile` | Camera-profile identifier for RAW, otherwise `None` |
| `camera_make`, `camera_model` | Camera identity for RAW, otherwise `None` |
| `lens_model` | Lens metadata when provided by the source |
| `orientation` | Original EXIF orientation value before upright rendering |

Encoded images cannot use camera identity as a color profile. Their source
identity records the accepted embedded profile or the format's documented
untagged convention.

Decode failures use stable Python exception classes:

| Exception | Meaning |
| --- | --- |
| `DecodeError` | Input could not be read or decoded |
| `DecodeLimitError` | Decoder allocation limit was exceeded |
| `UnsupportedFormatError` | Container, layout, or feature is not supported |
| `UnsupportedProfileError` | ICC profile is invalid or outside the supported subset |

`photo.source_hash` is `sha256:<hex>` over the exact file bytes supplied to the
decoder. It is the persistent source identity used by graph documents, not a
temporary path or process-local Image ID.

## 5. Graph construction

The graph API creates nodes and returns typed handles. It does not execute work
immediately.

```python
graph = ct.Graph()
source = graph.source(photo)
adjusted = graph.exposure(source, ev=0.5)
```

Operations are added in any order. Node creation does not imply a global
pipeline. See [node-graph.md](node-graph.md).

Implemented numerical nodes currently include:

| Method | Parameters | Semantics |
| --- | --- | --- |
| `graph.exposure(image, ev=...)` | Finite EV | Linear-light exposure scale |
| `graph.white_balance(image, temperature=..., tint=...)` | Kelvin and tint | Creative D65-relative adaptation |
| `graph.saturation(image, amount=...)` | `0..4`, identity `1` | Rec.2020 luminance-axis mix |
| `graph.contrast(image, amount=...)` | `-1..1`, identity `0` | Log-luminance contrast around linear middle gray |
| `graph.log_tone_curve(image, points=...)` | 2–16 finite, strictly increasing EV points | Piecewise-linear luminance curve in stops around middle gray |
| `graph.black_white_point(image, black_point=..., white_point=...)` | `0 <= black < white <= 1`, identity `0/1` | Scene-linear luminance interval mapping |
| `graph.shadows(image, amount=...)` | `-1..1`, identity `0` | Smooth raised-cosine shadow-zone luminance scale |
| `graph.highlights(image, amount=...)` | `-1..1`, identity `0` | Smooth raised-cosine highlight-zone luminance scale |
| `graph.whites(image, amount=...)` | `-1..1`, identity `0` | Smooth raised-cosine white-zone luminance scale without endpoint clipping |
| `graph.blacks(image, amount=...)` | `-1..1`, identity `0` | Smooth raised-cosine black-zone luminance scale without endpoint clipping |
| `graph.rgb_curve(image, red=[...], green=[...], blue=[...])` | Per channel, 2–32 finite `(x, y)` anchors; `0 <= x <= 1`, strictly increasing x | Unclamped piecewise-linear linear-Rec.2020 channel curves with endpoint-slope extrapolation |
| `graph.oklch_adjust(image, hue_shift=..., chroma_scale=..., lightness_offset=...)` | Hue `-180..180` degrees, scale `0..4`, lightness `-1..1`; identity `0/1/0` | Global OKLCh hue, chroma, and lightness adjustment |
| `graph.hue_bands(image, bands=[...])` | Exactly eight `(hue_shift, chroma_scale, lightness_offset)` tuples in 45-degree band order; identity tuples `(0, 1, 0)` | Circular eight-band OKLCh hue mixer |
| `graph.black_white_mix(image, weights=...)` | Three finite nonnegative weights normalized to sum to one; default Rec.2020 luminance weights; all-zero invalid | Unclamped equal-channel mix with alpha preserved |
| `graph.three_way_grade(image, shadows_hue=..., midtones_hue=..., highlights_hue=...)` | OKLab hue in degrees, per-range strength `0..1`, identity `0` | Smooth shadow/midtone/highlight color wheels |
| `graph.selective_color(image, hue=..., ...)` | OKLCh angle in degrees, selectable width/feather, hue/saturation/lightness shifts | Circular hue-band grading in OKLab |
| `graph.luminance_range_mask(image, low_ev=..., high_ev=..., feather_ev=...)` | Scene-linear EV relative to middle gray | Typed scalar luminance-range mask |
| `graph.linear_gradient_mask(image, start_x=..., start_y=..., end_x=..., end_y=...)` | Normalized start and end coordinates | Smooth projected gradient from zero to one |
| `graph.radial_mask(image, center_x=..., center_y=..., radius_x=..., radius_y=..., feather=...)` | Normalized center, short-edge-relative radii, feather `0..1` | Typed elliptical radial mask |
| `graph.color_range_mask(image, hue=..., ...)` | OKLCh hue band, chroma interval, scene-linear EV interval, independent feathers | Typed color qualifier mask |
| `graph.brush_mask(image, strokes=[...])` | Ordered `BrushStroke` values with normalized polyline points, short-edge-relative radius, hardness, flow, and erase | Typed freehand coverage mask |
| `graph.gaussian_blur(image, sigma=...)` | Gaussian sigma in `0..0.02` shorter-edge units, identity `0` | Halo-safe separable RGB blur with unchanged alpha |
| `graph.local_contrast(image, amount=..., sigma=...)` | Amount `-1..1`, sigma `0..0.02` shorter-edge units, identity amount `0` | One unsharp/local-contrast luminance-ratio node |
| `graph.edge_aware_denoise(image, amount=..., sigma=...)` | Amount `0..1`, sigma `0..0.001` shorter-edge units, identity amount `0` | Bounded edge-aware bilateral denoise |
| `graph.crop(image, x=..., y=..., width=..., height=...)` | Positive normalized rectangle inside the input frame; full rectangle identity | Pixel-snapped upright crop with a new coordinate frame |
| `graph.rotate(image, degrees=...)` | Clockwise degrees in `-180..180`; zero identity | Expanded bounding-box rotation with transparent outside pixels |
| `graph.scale(image, width=..., height=...)` | Positive integer dimensions; equal dimensions identity | Bilinear image scale with a new coordinate frame |
| `graph.blur_mask(mask, sigma=...)` | Gaussian sigma in `0..0.02` shorter-edge units, identity `0` | Typed separable mask blur |
| `graph.import_mask(image, mask)` | Matching raster-mask dimensions and an explicit `RasterMask` | Typed imported grayscale or alpha coverage bound to the image frame |
| `graph.transform_mask(mask, target_image)` | Mask frame and a destination Image in a descendant geometry frame | Explicit affine mask-coordinate transform |
| `graph.invert_mask(mask)` | One mask | Scalar coverage inversion |
| `graph.combine_masks(left, right, operation=...)` | Matching masks; `add`, `multiply`, or `subtract` | Clamped coverage composition |
| `graph.blend(base, adjusted, mask)` | Two matching image branches and one matching mask | Normal blend from base to adjusted |
| `graph.lut1d(image, lut)` | Matching image color space and 1D `Lut` | GPU linear-interpolated per-channel curve |
| `graph.lut3d(image, lut)` | Matching image color space and 3D `Lut` | GPU trilinearly interpolated color transform |
| `graph.convert_color_space(image, color_space)` | Explicit destination space | Matrix and transfer-function conversion, including encoded sRGB/P3 |
| `graph.opacity(image, opacity)` | Finite `0..1` | Multiplies straight alpha without changing RGB |
| `graph.composite(base, top, mode=..., opacity=...)` | Matching branches; eight documented modes | Straight-alpha source-over compositing |
| `graph.output(image, color_space=..., gamut_mapping=..., dither=..., name=...)` | `srgb` or `display-p3`; `clip` or `compress`; `none` or `ordered-8x8`; optional unique name | Display encoding, gamut policy, dither, ICC metadata, and named endpoint |

For example:

```python
curve = graph.rgb_curve(
    image,
    red=[(0.0, 0.0), (0.5, 0.53), (1.0, 1.04)],
    green=[(0.0, 0.0), (1.0, 1.0)],
    blue=[(0.0, 0.0), (1.0, 0.98)],
)
graded = graph.oklch_adjust(
    curve, hue_shift=6.0, chroma_scale=1.05, lightness_offset=-0.01
)
bands = [(0.0, 1.0, 0.0)] * 8
bands[0] = (8.0, 1.15, 0.01)
graded = graph.hue_bands(graded, bands=bands)
monochrome = graph.black_white_mix(graded)
```

The SDK should offer concise helpers for common sequences, but helpers must be
ordinary graph builders. There must be no hidden undeletable nodes.

### 5.1 LUT resources

```python
look = ct.Lut.from_cube("look.cube", color_space="srgb")
identity = ct.Lut.identity_3d(33, color_space="rec2020-linear")

print(look.id)              # sha256:...
print(look.format_version)  # 1
print(look.dimension, look.size)
```

`Lut.from_cube` accepts the documented `.cube` subset: one `LUT_1D_SIZE` or
`LUT_3D_SIZE`, optional `DOMAIN_MIN`/`DOMAIN_MAX` triplets, optional `TITLE`,
and exactly the declared number of RGB rows. Files are limited to 32 MiB, 1D
tables to 2-65,536 entries, and 3D tables to 2-64 entries per axis. Three-
dimensional rows use the `.cube` convention with red varying fastest.
Non-finite values, malformed domains, missing or extra rows, and invalid UTF-8
raise `LutError`.

`Lut.id` is content-addressed over format version, declared color space, domain,
dimensions, and table values; it contains no path. LUT data is uploaded once per
engine identity and sampled from a read-only GPU storage buffer. The image
branch must already be in the LUT's declared color space, so use
`convert_color_space` instead of relying on a hidden conversion.

Named outputs are handles into the same graph:

```python
graph.output(graded, color_space="srgb", name="main")
graph.output(graded, color_space="display-p3", name="proof-p3")

main = graph.output_handle("main")
print(graph.output_names)
```

If `name` is omitted, the first available name is chosen from `main`,
`output-2`, `output-3`, and so on. Existing unnamed `graph.output(...)` calls
therefore continue to work. Names are unique within a graph and are preserved
by serialization.

### 5.2 Alpha and compositing

Image samples are straight-alpha RGBA. LUT, color-conversion, grading, and
opacity nodes preserve that convention. `opacity` changes only alpha.
`composite` computes a blend color from straight RGB, applies top opacity to the
source alpha, and then performs source-over compositing:

```text
source_alpha = top.alpha * opacity
output_alpha = source_alpha + base.alpha * (1 - source_alpha)
```

When `base.alpha == 1`, this reduces to
`mix(base.rgb, blended.rgb, source_alpha)`. All blend modes are per-pixel and
deterministic, so full-frame and tiled evaluation are identical.

## 6. Masks and branching

Masks are typed node outputs with explicit dimensions and scalar semantics. They
are not image nodes and are not special global state.

```python
source = graph.source(photo)
highlights = graph.luminance_range_mask(
    source,
    low_ev=0.5,
    high_ev=6.0,
    feather_ev=0.4,
)
upper_frame = graph.linear_gradient_mask(
    source,
    start_x=0.5,
    start_y=0.65,
    end_x=0.5,
    end_y=0.15,
)
selected_highlights = graph.combine_masks(
    highlights,
    upper_frame,
    operation="multiply",
)
blue_sky = graph.color_range_mask(
    source,
    hue=245,
    hue_range=45,
    hue_feather=12,
    chroma_min=0.02,
    chroma_max=0.3,
    chroma_feather=0.03,
    low_ev=-2.0,
    high_ev=3.0,
    feather_ev=0.5,
)
not_sky = graph.invert_mask(blue_sky)
non_sky_highlights = graph.combine_masks(
    selected_highlights,
    not_sky,
    operation="multiply",
)
darker = graph.exposure(source, ev=-0.5)
mixed = graph.blend(source, darker, non_sky_highlights)
```

`luminance_range_mask` uses Rec.2020 luminance relative to linear middle gray.
Geometric coordinates follow the upright image, with the origin at the top-left
and `y` increasing downward. Radial distances use the shorter image edge as one
unit, so equal radii form a physically circular mask on any aspect ratio. The
`color_range_mask` evaluates OKLCh hue and chroma plus Rec.2020 luminance in
stops relative to linear middle gray. `hue_range` is the full selected width and
`hue_feather` extends each side with a smooth transition. Hue distance wraps
across zero degrees. `chroma_min..chroma_max` and `low_ev..high_ev` are independent
intervals with their own symmetric feathers. Hue matching fades to zero for
near-neutral colors where hue is visually unstable; choose separate luminance or
shape masks when neutrals must be selected.

`invert_mask` computes `1 - coverage` as another typed mask node. Mask inversion
and combination preserve dimensions and can be chained before `blend`. The
`Mask` handle can only be used by mask-producing or mask-consuming nodes such as
`invert_mask`, `combine_masks`, and `blend`; passing it as an image is rejected.
Every mask also carries a coordinate frame. Blends and mask combinations require
that frame to match the image or other mask; equal pixel dimensions alone are
not enough. Imported and semantic mask generators fit the same typed-port
contract.

Freehand painting uses the same typed mask port:

```python
paint = ct.BrushStroke(
    points=[(0.25, 0.7), (0.4, 0.55), (0.62, 0.6)],
    radius=0.08,
    hardness=0.4,
    flow=0.8,
)
erase = ct.BrushStroke(points=[(0.5, 0.6)], radius=0.04, erase=True)
brush = graph.brush_mask(source, strokes=[paint, erase])
```

Stroke coordinates follow the upright image, with the origin at the top-left.
Points form a round-capped polyline; `radius` is measured in shorter-image-edge
units and must be greater than zero and at most four. `hardness=1` gives a hard
edge, while lower values smooth the transition from `hardness * radius` to
`radius`. `flow` scales each stroke's coverage.
Strokes are applied in list order: paint uses source-over coverage and erase
removes coverage, so overlapping paint strokes accumulate and later erase strokes
can carve into earlier coverage. Empty stroke lists produce a zero mask. A brush
mask accepts at most 256 strokes and 4096 total points.

`blur_mask` applies a Gaussian blur to scalar coverage without changing its
typed mask port or dimensions:

```python
soft_brush = graph.blur_mask(brush, sigma=0.008)
soft_selection = graph.combine_masks(soft_brush, upper_frame, operation="multiply")
```

`sigma` is measured in shorter-image-edge units and must be finite in
`0..=0.02`. `sigma=0` is an exact identity. The Gaussian uses a radius of
`ceil(3 * sigma)` pixels and clamps sampling at image edges, so a constant mask
remains constant through the boundary. Blurred masks can feed inversion,
combination, and blending like any other typed mask.

### 5.3 Spatial detail and imported masks

```python
detail = graph.gaussian_blur(source, sigma=0.008)
detail = graph.local_contrast(detail, amount=0.25, sigma=0.006)
detail = graph.edge_aware_denoise(detail, amount=0.3, sigma=0.0005)

mask = ct.RasterMask.from_file("selection.png")
selected = graph.import_mask(source, mask)
localized = graph.blend(source, detail, selected)
```

`gaussian_blur` is the shared separable halo primitive. Its sigma is in
shorter-edge units, `sigma=0` is an exact identity, and the radius is
`ceil(3 * sigma * shorter_edge)`. RGB is filtered independently, alpha is
copied from the center pixel, sampling clamps at the execution-image edge, and
negative or greater-than-one RGB is not clipped.

`local_contrast` is the single parameterized unsharp/detail node; there are no
separate clarity or texture aliases. It computes a blurred Rec.2020 luminance
and scales RGB by `(L + amount * (L - blur_L)) / L`. `amount=0` is identity,
nonpositive luminance passes through, and the result is not implicitly clipped.

`edge_aware_denoise` is a bounded bilateral filter using spatial distance and
Rec.2020 luminance difference. Its fixed range sigma is `0.1`; non-finite
samples are ignored, while non-finite centers pass through. All three nodes
preserve straight alpha and declare their halos to the existing full-frame/tile
scheduler.

`RasterMask.from_file` and `RasterMask.from_bytes` accept grayscale or images
with an alpha channel. When an alpha channel is present, alpha is the coverage;
otherwise grayscale intensity is used. RGB-only input raises `MaskError`. EXIF
orientation is applied once at ingestion. The mask is not
color-managed and has no ICC transform. Its id is a content-addressed SHA-256
identifier over the source bytes, decoder/format version, dimensions,
orientation, and interpretation. `graph.import_mask` requires dimensions equal
to the image node; an imported mask is a typed Mask node and can be combined,
inverted, blurred, or used in `blend`. Encoded mask data is limited to 256 MiB,
and decoder dimensions are checked against a 2 GiB estimated working-set limit
before the full image allocation.

### 5.4 Geometry and coordinate frames

```python
cropped = graph.crop(source, x=0.1, y=0.08, width=0.8, height=0.84)
rotated = graph.rotate(cropped, degrees=-2.5)
scaled = graph.scale(rotated, width=2400, height=1600)

source_mask = graph.radial_mask(source, center_x=0.5, center_y=0.45)
aligned_mask = graph.transform_mask(source_mask, scaled)
local = graph.blend(
    scaled,
    graph.exposure(scaled, ev=0.4),
    aligned_mask,
)
```

Geometry uses upright image coordinates with a top-left origin and positive y
downward. EXIF orientation was already normalized when the source was opened,
so geometry never applies it again.

`crop` accepts a finite normalized rectangle inside the source frame. Bounds snap
to the nearest definition pixel using round-half-up. The full `0, 0, 1, 1`
rectangle returns the upstream image unchanged.

`rotate` accepts clockwise degrees in `-180..180`. The output frame expands to
the rotated bounding box. Pixel centers outside the original image are
transparent black, while in-image RGB remains unclamped. Zero degrees returns
the upstream image unchanged.

`scale` accepts exact positive output dimensions. It maps the full input frame
to the full output frame. Equal dimensions return the upstream image unchanged.

Image geometry samples scene-linear straight RGBA bilinearly. Crop and scale
clamp at the source edge; rotation is transparent outside. Alpha is interpolated
without premultiplication. Contiguous geometry nodes are composed into one
affine sample, avoiding cumulative interpolation drift. A grading node between
geometry nodes ends that composition.

A mask is bound to the frame of the image that generated or imported it. Blend,
composite, and mask-combination nodes reject masks from another frame even when
their dimensions happen to match. `transform_mask(mask, target_image)` is the
only cross-geometry mask path: it composes the crop/rotate/scale affine path and
samples coverage once in the destination frame. Transforming back to an
ancestor or to an unrelated frame is an error rather than a guessed resample.

## 7. Rendering

```python
result = engine.render(
    node,
    long_edge=2048,
    output_format="jpeg",
)
```

Common render controls:

| Argument | Meaning |
| --- | --- |
| `long_edge` | Choose the preview execution size by limiting the longest side |
| `region` | Render a crop or inspection region |
| `output_format` | Encoding request; not graph color semantics |
| `quality` | Encoder quality where applicable |
| `metadata` | Preserve, replace, or omit supported metadata |

The graph keeps its definition resolution. When `long_edge` is smaller than the
source, the engine resamples the source once on the GPU with a scene-linear
area-average box filter, then executes the reachable graph at the requested
dimensions. Synthetic sources are generated directly at execution size. The
final output pass applies only the color transform and encoding; it does not
shrink a full-resolution graph result.

Output `gamut_mapping="clip"` is the default and preserves direct channel
clipping. `gamut_mapping="compress"` clamps negative target RGB to zero and, if
the peak channel exceeds one, scales all nonnegative channels together into the
target gamut. `dither="ordered-8x8"` adds a deterministic ordered offset at the
8-bit quantization stage; the default is `none`. The dither pattern uses global
execution coordinates, so tiled and full-frame renders match exactly. Alpha is
not dithered. PNG preserves it; JPEG export drops it.

Normalized mask coordinates, EXIF-upright geometry, shorter-edge-relative radii,
blur sigma, and feather widths use the execution dimensions, so their placement
stays aligned between preview and full-resolution rendering. Render options do
not change the graph's color interpretation.

Use `result.diagnostics` to inspect the chosen plan:

```python
diagnostics = result.diagnostics
print(diagnostics.definition_width, diagnostics.definition_height)
print(diagnostics.execution_width, diagnostics.execution_height)
print(diagnostics.resampling_policy)
```

`resampling_policy` is `none` when no resize is needed, `area-average` for a
downsampled decoded source, `procedural` for a synthetic source generated at
preview size, or `mixed` when both source kinds are reachable.

GPU resources are reused across render calls. The cache stores decoded sources,
intermediate Image and Mask textures, and encoded Output textures under
content-addressed keys. Repeated unchanged renders reuse the encoded output;
changing one branch reuses unaffected upstream nodes. Cache accounting and
eviction stay inside the configured engine memory budget.

`engine.render(output, cache=False)` executes the same rendering path without
reading or populating the cross-render cache. It is a diagnostic and test
option, not a precision mode:

```python
result = engine.render(output, long_edge=1200)
print(result.diagnostics.cache_hits)
print(result.diagnostics.cache_misses)
print(result.diagnostics.cache_evictions)
print(result.diagnostics.cache_used_bytes)
print(result.diagnostics.cache_budget_bytes)

uncached = engine.render(output, long_edge=1200, cache=False)
assert uncached.diagnostics.cache_bypassed
```

## 8. Render results

A result contains:

- A preview/export handle.
- Output dimensions and color space.
- Definition and execution dimensions plus the chosen resampling policy.
- Statistics such as clipping, luminance percentiles, and channel ranges.
- Diagnostics such as cache hits, misses, evictions, usage, budget, and render
  duration.

Saving is explicit:

```python
result.save("/tmp/preview.jpg", quality=90)
```

Initial output-referred statistics are available without another render:

```python
stats = result.stats
print(stats.color_space)
print(stats.channel_min, stats.channel_max)
print(stats.mean_luminance)
print(stats.low_clipping_percent, stats.high_clipping_percent)
```

| Field | Meaning |
| --- | --- |
| `width`, `height`, `color_space` | Dimensions and output color space described by the statistics |
| `channel_min`, `channel_max` | Per-channel encoded output range in `0..255` |
| `mean_luminance` | Mean Rec.2020 luminance after decoding the output transfer function to linear light |
| `low_clipping_percent`, `high_clipping_percent` | Percentage of RGB channel samples at encoded `0` or `255` |

Statistics are computed lazily from the existing output readback. They do not
trigger another GPU render or readback, and the result caches them after the
first access.

For diagnostic analysis, a result exposes a downsampled NumPy view with an
explicit copy contract:

```python
small = result.to_numpy(max_edge=512)
print(small.shape, small.dtype)  # (height, width, 3), uint8
```

The array is a writable RGB copy in the result's output color space. `max_edge`
defaults to `1024` and bounds the diagnostic transfer. This is not the default
rendering path: NumPy receives the completed Rust-processed pixels and does not
participate in image processing.

## 9. Inspection and scopes

`engine.analyze` inspects any selected Image `Node`, Output `Node`, or typed
`Mask` without requiring a final output:

```python
analysis = engine.analyze(
    graded,
    bins=256,
    waveform_width=256,
    waveform_levels=256,
    vectorscope_size=256,
    patches=[(0.35, 0.25, 0.15, 0.20)],
    long_edge=2048,
)

print(analysis.diagnostics.analysis_space)
print(analysis.rgb_histogram.shape, analysis.rgb_histogram.dtype)
print(analysis.rgb_percentiles)
print(analysis.patches[0].rgb_mean)
```

The target determines the declared space:

| Target | Result | `analysis_space` |
| --- | --- | --- |
| Image node | `ImageAnalysis` | The node's typed space, such as `rec2020-linear`, `display-p3-linear`, or `srgb-encoded` |
| sRGB output | `ImageAnalysis` | `srgb-encoded` |
| Display P3 output | `ImageAnalysis` | `display-p3-encoded` |
| Mask | `MaskAnalysis` | `mask-coverage` |

Output analysis runs the exact output pipeline into a transient `Rgba8Unorm`
analysis texture and reads those normalized stored levels, so quantization
matches the same-build exported frame. Integer scope counts are exact across
backends for identical execution pixels. Normal conformance outputs are
byte-identical across the tested backends, but a quantization-boundary input can
store adjacent 8-bit levels because upstream `f32` evaluation differs; analysis
is guaranteed against its own build's actual output. Cross-backend scope
equality is required only when the execution pixels themselves are identical.
Patch and mask means use workgroup-local `f32` sums followed by `f64` CPU
aggregation, avoiding global float atomics; cross-backend scalar differences
retain the documented `2e-5` tolerance.

An `ImageAnalysis` exposes:

| Field | Shape / type | Meaning |
| --- | --- | --- |
| `rgb_histogram` | `(3, bins)`, `uint64` | Per-channel histogram |
| `luminance_histogram` | `(bins,)`, `uint64` | Analysis-space luminance histogram |
| `low_clipping_counts`, `high_clipping_counts` | `(3,)`, `uint64` | Exact per-channel sample counts |
| `low_clipping_percent`, `high_clipping_percent` | `(3,)`, `float64` | Clipping as percentages |
| `rgb_percentiles` | `(3, 3)`, `float64` | Percentiles at `0.01`, `0.50`, `0.99` |
| `luminance_percentiles` | `(3,)`, `float64` | Percentiles at the same levels |
| `waveform` | `(waveform_levels, waveform_width)`, `uint64` | Luminance distribution by image column |
| `vectorscope` | `(vectorscope_size, vectorscope_size)`, `uint64` | Cb/Cr distribution |
| `patches` | `list[PatchStatistics]` | Normalized-patch RGB/luminance summaries |

A `MaskAnalysis` exposes `coverage_min`, `coverage_max`, `coverage_mean`, and a
bounded `coverage_histogram`. Image patches are rejected for a mask target. An
empty patch sequence is valid for a mask; a non-empty sequence raises
`AnalysisError`.

Analysis uses only the requested node's reachable subgraph and performs GPU
reductions. It returns bounded arrays and summaries, never full image pixels.
Output analysis allocates one `Rgba8Unorm` analysis texture but does not create
or read back a frame-sized RGBA buffer. `long_edge` follows the same preview
source-resampling and spatial semantics as `render`.

Image-node analysis rejects NaN or infinite RGB samples with `AnalysisError`.
Output-node analysis follows the real output path: NaN becomes zero and
infinities saturate at the encoded endpoint.

The implementation limits are:

| Item | Limit |
| --- | --- |
| Histogram bins | `4..=1024` |
| Waveform width and levels | `2..=1024` each |
| Vectorscope size | `2..=1024` |
| Patches | At most `32` |
| Total returned analysis elements | `1,048,576` |

Patches use `(x, y, width, height)` normalized to upright image coordinates.
Invalid dimensions, patches, or limits raise `AnalysisError`, a
`ValueError` subclass. An analysis target that is neither a Node nor a Mask
raises `TypeError`. Histogram, clipping, percentile, waveform, vectorscope, and
patch semantics are normative in
[inspection.md](inspection.md).

## 10. Graph persistence

Graphs serialize independently of Python objects:

```python
graph.save("grade.calotype.json")
payload = graph.to_json()

restored = ct.Graph.load(
    "grade.calotype.json",
    sources=[photo],
    luts=[look],
    masks=[selection],
)
main = restored.output_handle("main")
result = engine.render(main, long_edge=2048)
```

`ct.Graph.from_json(payload, sources=[photo], luts=[look], masks=[selection])`
performs the same operation from memory. Loading returns a normal mutable graph;
new nodes and outputs may be appended without changing previously saved bytes.

Serialized graphs use stable node IDs, node type/version identifiers, explicit
Image/Mask/Lut/Scalar/Output port kinds, named outputs, explicit parameter
values, LUT and raster-mask descriptors, and built-in color-profile
name/version metadata. The JSON is canonical and byte-stable. It never contains
Python object pointers, callbacks, module paths, LUT or mask payloads,
temporary GPU identities, or source file paths.

Raster-mask nodes also serialize their Image frame input. Rebinding the same
mask payload into a different geometry frame must go through an explicit
`transform_mask` node rather than silently changing the resource node's frame.

RAW source nodes contain the SHA-256 content hash, decoder name/version, detected
format, and structured camera-profile identity. `sources` is an explicit
`Photo` binding list. Loading fails when a required content hash is missing, more
than one supplied Photo has the same complete identity, or decoder/profile
metadata is incompatible. The loader never selects a source by path or by an
in-memory Image ID.

Unknown schemas, versions, node types, fields, parameter fields, ports, and
invalid source bindings raise `GraphError`. It subclasses `ValueError`.
See [node-graph.md](node-graph.md#11-serialization) for the current
`calotype.graph` schema.

## 11. Errors

Errors are Python exceptions with stable, user-actionable categories:

```python
try:
    photo = engine.open(path)
except ct.UnsupportedFormatError as error:
    print(error.format_hint)
```

Error categories are defined in [architecture.md](architecture.md#10-error-model).
Messages should identify the node, port, profile, or decoder involved.

GPU capability failures use stable typed exceptions:

```python
try:
    result = engine.render(output, long_edge=2048)
except ct.ImageTooLargeError as error:
    print(error)
except ct.CapabilityError as error:
    print(error)
```

`CapabilityError` means the selected adapter lacks a required execution feature,
such as a storage texture format or minimum compute workgroup capability.
`ImageTooLargeError` subclasses it and reports dimensions that cannot be
represented on the host or cannot fit even a 1x1 tile plus its required halo
under the adapter and memory limits. Oversized images and previews use tile-local
sources and intermediates when their expanded tiles fit. Error messages include
the requested dimensions and the queried adapter limit where applicable.

Graph document parsing, schema validation, parameter reconstruction, and
source/LUT/raster-mask binding failures raise `GraphError`. Invalid LUT files
raised during `Lut.from_cube` use `LutError`; invalid raster mask files or RGB-
only mask inputs use `MaskError`. Invalid arguments to graph construction
methods continue to raise `ValueError` directly.

Analysis option and patch validation failures raise `AnalysisError`, which also
subclasses `ValueError`. Invalid analysis target types raise `TypeError`.

## 12. No implicit fallback

If a profile is missing, a required color transform is unsupported, or a GPU
capability is absent, the SDK fails clearly. It must not silently change color
spaces, choose a different camera interpretation, or switch to a second product
renderer.

Tests may use a CPU reference implementation. That reference is not a public
fallback.

## 13. MCP and other adapters

An MCP server may later expose selected SDK operations as tools. It should:

- Import `calotype`.
- Hold an `Engine` in process.
- Translate protocol requests into SDK calls.
- Return SDK-produced preview files or image content.

The engine and Python SDK must not depend on MCP types or transport behavior.
Adding a new adapter should require no change to the Rust core.

## 14. API stability

The first released SDK version is `0.1.0`, exposed as `calotype.__version__`
and matching the wheel filename. Before 1.0, concrete names and signatures may
change across releases. The following concepts are contractual:

- The Python package is the public surface.
- Resource ownership is explicit.
- Graphs are free-form typed DAGs.
- Pixel data is not transported through Python by default.
- Analysis returns bounded reductions and summaries, not full image pixels.
- Platform and camera details do not appear in generic operations.
- Color spaces and transforms are explicit.
- There is no hidden fixed pipeline.
