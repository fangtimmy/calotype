# Color Management

## 1. Principles

Color is explicit data, never an assumption.

The engine follows these rules:

- No grading stage assumes input is display-referred sRGB unless the source says
  so.
- Intermediate scene-linear values are not clipped to `[0, 1]` merely because an
  output device cannot display them.
- Every input, node output, and output target carries color-space metadata.
- Transform decisions are visible in the graph.
- Alpha and masks are not color-managed.
- Camera characterization is separate from creative grading.

## 2. Default working space

The default working space is **scene-linear Rec.2020**.

Why this default:

- It is wide enough for common camera and display workflows.
- It has a stable, documented matrix relationship to sRGB and Display P3.
- It avoids forcing an ACES workflow on users who only need photographic output.
- It is straightforward to map to future HDR outputs.

The graph may explicitly transform to other spaces, including ACEScg, CIELAB,
OKLab, or display-encoded spaces when a node requires them. The working-space
default must not become an implicit global that bypasses port metadata.

The initial built-in color spaces are:

- Scene-linear Rec.2020.
- Scene-linear sRGB primaries.
- Scene-linear Display P3 primaries.
- Linear camera RGB before the camera-profile transform.
- Encoded sRGB.
- Encoded Display P3.

Display P3 means the photographic D65 white point with the sRGB transfer
function. DCI-P3 is a different cinema projection target and is not the initial
"P3" output.

`color.convert` makes primaries and transfer changes explicit. Matrix selection
uses the source and destination primaries; sRGB and Display P3 encoding use the
piecewise sRGB transfer function. Alpha is never passed through the matrix or
transfer curve. The built-in profile identity is
`calotype-builtin-matrix-shaper` version `1`, and that version is serialized and
included in recursive node/cache hashes.

## 3. Input transforms

### 3.1 Camera RAW

The RAW pipeline produces camera-referred linear values plus a camera profile.
The profile maps those values into the working space.

Camera white balance, camera-to-working-space matrix, and creative look are
distinct concepts:

```text
sensor values
  -> normalize black/white levels
  -> demosaic when required
  -> apply as-shot or requested white balance
  -> camera profile transform
  -> working space
```

An as-shot white balance is metadata. A user-requested creative white balance is
a graph operation. Neither may silently overwrite the other.

The initial `white_balance` node has `6500 K` and tint `0` as its identity point.
It follows the photographic convention: lower temperatures make the result
cooler, higher temperatures make it warmer, and positive tint moves toward
magenta. The node builds a daylight-locus white point, applies a Bradford
adaptation back to D65, and converts that transform into the linear Rec.2020
working space. Temperature is limited to `2000..25000 K` and tint to `-100..100`.

The initial `saturation` node mixes each pixel toward Rec.2020 luminance. An
amount of `1` is identity and `0` produces a neutral image. Values above `1`
increase distance from the luminance axis without clipping intermediate values.

The initial `contrast` node works on Rec.2020 luminance in log2 space around
linear middle gray `0.18`. An amount of `0` is identity, negative values reduce
contrast, and positive values expand it. Hue is preserved by scaling RGB with
the luminance ratio. The operation does not clamp scene-linear highlights.

The `log_tone_curve` node applies a piecewise-linear curve to Rec.2020 luminance
in EV relative to linear middle gray `0.18`. A point `(0, 0)` is therefore middle
gray; negative coordinates describe shadows and positive coordinates describe
highlights. Input and output values are stops, so the identity curve is
`[(-x, -x), (x, x)]`. The node holds the endpoint output outside the configured
input range and preserves hue by scaling RGB with the resulting luminance ratio.

The `black_white_point` node maps Rec.2020 luminance through a scene-linear
interval: luminance at or below `black_point` becomes zero, `white_point` becomes
one, and values between them are mapped linearly. The default
`black_point=0, white_point=1` is an exact identity. RGB is scaled by the
luminance ratio to preserve chromaticity. Values above the white point remain
above one until a later node or the output transform, so this node does not
foreclose highlight recovery. `black_point` must be in `0..1`; `white_point` must
be greater than it and at most one.

The `three_way_grade` node applies independent color wheels to shadows, midtones,
and highlights. Tonal position is `log2(luminance / 0.18)`. Shadows and midtones
overlap smoothly below middle gray, midtones and highlights overlap smoothly
above it, and the three nonnegative weights sum to one. Each wheel has an OKLab
hue angle and a `0..1` strength; the weighted combination adds a bounded chroma
offset in OKLab, so neutral pixels can be tinted and colored pixels shift toward
the selected wheel without changing OKLab lightness. Overlapping wheels blend
their tint directions. All strengths at zero are an exact identity. The node
does not apply output gamut mapping.

The `selective_color` node converts each pixel to OKLab internally and selects an
OKLCh hue band. `hue` is the band center in degrees. `hue_range` is the full width
of the fully selected band, while `feather` extends the transition on each side
with a smoothstep falloff; `hue_range + 2 * feather` may not exceed 360 degrees.
Selection also fades to zero for near-neutral colors using OKLCh chroma, so gray
and white pixels have stable hue behavior. `hue_shift` rotates selected hues in
degrees. `saturation_shift` is a percentage multiplier delta where `-100`
neutralizes chroma and `100` doubles it. `lightness_shift` adds a percentage of
OKLab lightness. All three adjustments scale continuously with the hue-selection
weight. Pixels outside the selection pass through unchanged, and all shifts at
zero are an exact identity.

#### B09 grading node contracts

The following eight node types are version `1`. They all accept and produce
scene-linear Rec.2020 `Image` ports. Their parameters must be finite. They never
clamp intermediate RGB values and never modify alpha. If an RGB input is
non-finite, the pixel passes through unchanged unless a type-specific rule below
says otherwise; this is a deterministic error-preservation policy, not a clamp.
If finite RGB and finite parameters produce a non-finite intermediate result,
the original RGB and alpha also pass through unchanged. This fallback prevents
overflows from turning later negative-value or `>1` processing into NaN input.
Node parameters, node version, and operation type participate in recursive node
hashes and render-cache keys.

`tone.shadows`, `tone.highlights`, `tone.whites`, and `tone.blacks` each have one
`amount` parameter in `-1..=1`. Amount `0` is a bit-identical pass-through. The
kernel computes Rec.2020 luminance `Y` and tonal position
`t = log2(Y / 0.18)`. A positive finite `Y` is required for an adjustment; zero,
negative, and non-finite luminance pass the pixel through unchanged. Each node
uses a compact raised-cosine zone weight over `t`:

```text
center(blacks)     = -3 EV
center(shadows)    = -1 EV
center(highlights) = +1 EV
center(whites)     = +3 EV
distance           = abs(t - center)
weight             = 0                                      when distance >= 2
weight             = 0.5 + 0.5 * cos(pi * distance / 2)     otherwise
```

The luminance ratio is
`Y' / Y = exp2(2 * amount * weight)`, and RGB is scaled by that ratio. The weight
is smooth across each zone and reaches zero with zero slope at its 2-EV
boundaries. No zone clips to zero or one: blacks and whites multiply existing
positive luminance even at amount extremes, so values below zero and above one
remain representable for later nodes. A finite-result check passes the original
pixel through if an extreme arithmetic result becomes non-finite.

`tone.rgb_curve` has three independent channel curves named `red`, `green`, and
`blue`. Each curve contains 2-32 finite anchors `[x, y]`. Every `x` is in
`0..=1`; x values within a channel are strictly increasing. Interpolation is
piecewise linear inside the anchor range. The first and last segment slopes are
extended outside `0..1`, so negative values and highlights above one are
evaluated rather than clamped. `y` is any finite value and curve output is not
clamped. The exact identity curve for each channel is `[[0, 0], [1, 1]]`; an
identity channel copies the input channel. A non-finite input channel passes
through unchanged while the other finite channels are evaluated. Alpha is
unchanged. A separate CPU evaluator used only by tests applies the same
piecewise-linear rule in wider accumulation; it is not a general CPU renderer.

`color.oklch_adjust` has `hue_shift` in `-180..=180` degrees,
`chroma_scale` in `0..=4`, and `lightness_offset` in `-1..=1`. Identity is
`0/1/0`. The node converts Rec.2020 to OKLab and then to OKLCh. It applies
`h' = wrap(h + hue_shift)`, `C' = C * chroma_scale`, and
`L' = L + lightness_offset`, then converts back without clamping. Hue wraps
across `0/360`. At chroma `<= 1e-7`, hue is treated as zero so no zero-denominator
or unstable-hue path exists; chroma scaling and lightness offset still apply.
The shared WGSL conversion branches before `atan2` and never evaluates
`atan2(0, 0)`. Negative and non-finite intermediate values follow the common
pass-through fallback above.

`color.hue_bands` has exactly eight bands centered at
`0, 45, 90, 135, 180, 225, 270, 315` degrees. Each band has `hue_shift` in
`-180..=180`, `chroma_scale` in `0..=4`, and `lightness_offset` in `-1..=1`.
Identity is all bands at `0/1/0`. The feather is fixed in version 1: each band
uses a raised-cosine influence over a circular distance of less than 45 degrees,
which is one half the center spacing. Weights reach zero at adjacent centers and
sum to one for a finite hue. For each adjusted pixel:

```text
h' = wrap(h + sum(weight_i * hue_shift_i))
C' = C * sum(weight_i * chroma_scale_i)
L' = L + sum(weight_i * lightness_offset_i)
```

Hue distance wraps across zero. Pixels with OKLCh chroma `<= 1e-7` pass through
unchanged so neutral hue has no unstable selection. Output RGB is unclamped.

`color.black_white_mix` has one `weights` parameter containing three values.
Weights must be finite and nonnegative, and an all-zero vector is invalid. The
default is the Rec.2020 luminance weights
`[0.2627, 0.677998, 0.059302]`. The core normalizes the weights to sum to one
before serialization; normalization uses wider accumulation so large finite
weights do not create an intermediate `f32` sum overflow. The stored `f32`
components sum to one within normal IEEE-754 rounding, and re-normalizing an
already normalized vector preserves it exactly across load/save. For finite RGB input,
the result is `(dot(weights, RGB), dot(weights, RGB), dot(weights, RGB))` with
alpha unchanged. Negative values and values above one are mixed without
clipping. If any input RGB channel is non-finite, or the weighted result
overflows to a non-finite value, the original pixel and alpha pass through
unchanged. A pixel whose RGB channels are already equal is preserved by the
normalized mix apart from floating-point evaluation order.

### 3.2 Encoded images

JPEG, PNG, TIFF, HEIF, and other encoded inputs are converted to working color
before creative grading.

- Embedded ICC profiles are recognized when they identify a built-in supported
  color space.
- An unsupported ICC profile fails explicitly. It is never approximated with a
  nearby built-in space.
- Untagged sRGB data is treated as sRGB only when format conventions justify it.
- Embedded previews are never mistaken for full image data.
- 8-bit, 16-bit, and floating-point inputs retain their declared precision and
  range metadata.

The initial encoded-input implementation accepts matrix-shaper RGB and grayscale
profiles whose transfer curve matches sRGB and whose primaries match either sRGB
or Display P3. TIFF profile bytes are read directly from the `IccProfile` tag so
support does not depend on a decoder's metadata convenience method. JPEG and PNG
are treated as sRGB when they are untagged; untagged TIFF is rejected. Invalid
or unsupported profiles raise `UnsupportedProfileError`.

An untagged PNG that declares `cHRM` chromaticities is accepted only if they
match sRGB. A non-sRGB `cHRM` requires an ICC profile rather than being silently
misclassified.

For Display P3 input, encoded channel values are decoded with the sRGB transfer
function and converted by the Display P3 to Rec.2020 matrix. Grayscale input is
replicated into RGB before the same transform. Straight alpha is retained and
does not pass through a color matrix.

Animated PNG, non-sRGB untagged `gAMA` or `cHRM` PNG, HEIF/AVIF, and encoded
floating-point pixels are outside the current supported subset and fail
explicitly. TIFF associated alpha is unpremultiplied before the transfer
function; all graph inputs then use straight alpha.

### 3.3 Already-linear images

Linear TIFF, LinearRaw DNG, and generated buffers may enter the graph directly if
their color metadata is complete. A missing color space is an error, not a reason
to guess.

## 4. Intermediate representation

GPU color image resources use `RGBA32Float`, with `f32` shader arithmetic.
Typed masks use the scalar `R32Float` format because they carry coverage rather
than color.

Reasons:

- One f32 color path avoids promotion rules, mixed-precision shader variants,
  and a second color cache format.
- Thirty-two-bit storage preserves scene-linear highlights and repeated
  intermediate operations without visible half-precision quantization.
- Tiled execution keeps memory bounded without changing image storage precision.
- Precision is not exposed as a public tuning knob.

Half-precision storage may be evaluated later as an internal, behavior-preserving
optimization. It is adopted only if benchmarks show a material benefit and
cross-platform conformance remains within tolerance. It does not create a
second public precision mode.

Clamping is an explicit output transform, not an intermediate default.

## 5. Transform types

Supported transform categories should include:

- Primaries matrix.
- Chromatic adaptation matrix.
- Transfer function: linear, sRGB, gamma, PQ, HLG, and registered custom curves.
- Camera profile: matrix, matrix plus LUT, or other documented characterization.
- ICC profile transforms at input/output boundaries when a supported profile is
  available.
- One-dimensional curve LUT.
- Three-dimensional color LUT.
- Display rendering or tone mapping.

Each transform reports its source space, destination space, reference white,
version, and whether it is invertible.

## 6. Creative grading spaces

Different controls are easier to reason about in different spaces:

- Exposure and scene-light operations belong in linear RGB.
- White balance and chromatic adaptation belong in a characterized linear space.
- Perceptual color targeting may use OKLCH or CIELAB.
- Curve editing may use a display-referred intermediate.
- Texture and edge controls commonly operate on a luminance-like signal.

The graph should make those conversions explicit when they matter. A node may
perform an internal, documented transform for its own implementation, but its
input and output ports remain typed and honest about their color space.

## 7. Masks and alpha

Masks and alpha are scalar data:

- They are not encoded with a display transfer function.
- They are not converted through RGB matrices.
- They may be stored at lower resolution with explicit resampling metadata.
- Their coordinate space and orientation must follow the image they modify.
- Premultiplication rules are explicit at composite nodes.

Masks never inherit a color space merely because they share an array layout with
image channels.

`luminance_range_mask` evaluates Rec.2020 luminance in stops relative
to linear middle gray `0.18`. Values inside the `low_ev..high_ev` interval receive
weight one. `feather_ev` creates smooth transitions below the low bound and above
the high bound; zero feather produces hard boundaries. The mask is stored as
scalar GPU data and is never passed through an image transfer function.

Geometric masks use normalized image coordinates with the origin at the top-left
and `y` increasing downward. `linear_gradient_mask` projects each pixel onto the
`start -> end` axis and applies a smooth transition from weight zero at `start`
to weight one at `end`. `radial_mask` has weight one at its center and falls to
zero at its elliptical boundary. Its `feather` transitions symmetrically across
both sides of that boundary. Geometric distances are normalized by the shorter
image edge, so equal radial radii stay visually circular regardless of image
aspect ratio.

`color_range_mask` combines three independent selections in one typed mask. The
source is converted from scene-linear Rec.2020 to OKLab on the GPU. Hue distance
wraps around the OKLCh circle, `hue_range` is the fully selected width, and
`hue_feather` creates smooth transitions on both sides. Hue selection fades to
zero between OKLab chroma `0.002` and `0.01`, preventing near-neutral pixels from
being assigned an unstable hue. The `chroma_min..chroma_max` interval uses
`chroma_feather`, while Rec.2020 luminance is selected in stops relative to
middle gray by `low_ev..high_ev` and `feather_ev`. The three weights multiply, so
failing any one qualifier excludes the pixel.

`brush_mask` stores an ordered list of polyline strokes. Each stroke uses
upright-image normalized coordinates, a radius relative to the shorter image
edge, a hardness transition, a flow multiplier, and an erase flag. Coverage is
constant along the centerline and falls smoothly to zero at the radius. Strokes
compose in order with source-over paint and destination-out erase, so overlap and
erasure are deterministic. An empty stroke list produces zero coverage.

`blur_mask` applies an isotropic Gaussian filter to scalar coverage. `sigma` is
expressed in shorter-image-edge units, so the visual feather width is stable
across aspect ratios and preview scales. The renderer converts sigma to pixels,
uses a normalized radius of `ceil(3 * sigma_pixels)`, and evaluates separate
horizontal and vertical passes. Sampling clamps to the nearest image edge rather
than treating outside pixels as zero, preserving constant full and empty masks
at boundaries. `sigma=0` is an exact pass-through. Because the normalized
Gaussian is linear, blurring an inverted mask is equivalent to inverting the
blurred mask: `blur(1 - m) = 1 - blur(m)`.

The image-space spatial filters keep scene-linear RGB unclamped. Gaussian blur
filters each RGB channel and copies the central alpha, so straight-alpha data
is not silently premultiplied. Local contrast uses the blurred Rec.2020
luminance only as a detail signal and applies a luminance ratio to the original
RGB; it therefore preserves neutrality and hue ratios while allowing negative
values and highlights above one. Edge-aware denoise compares Rec.2020 luminance
and preserves high-contrast edges instead of averaging across them. Non-finite
centers pass through, and these filters do not modify alpha. Their halos are
declared in shorter-edge-relative sigma units and evaluated by the shared
render planner.

Geometry sampling also stays in the input image space. Crop, rotate, scale, and
explicit mask transforms use scene-linear bilinear interpolation for images;
mask transforms interpolate scalar coverage. Geometry does not apply a color
profile, clamp negative RGB, clip highlights, or change the image's declared
color space. Straight alpha is interpolated directly.

`invert_mask` converts typed coverage `m` to `1 - m`. It remains a typed graph
node, but its renderer lowering folds inversion into the consuming mask
combination or blend instead of storing a separate inverted mask texture.
Consecutive inversions cancel while the graph is evaluated.

`combine_masks` keeps mask data typed. Add clamps the sum to one, multiply
intersects coverage, and subtract clamps the left-minus-right result to zero.
Every combined mask requires matching dimensions.

`blend` mixes two image branches using that scalar weight. A zero mask returns
the base branch exactly, a one mask returns the adjusted branch exactly, and
intermediate weights mix both RGBA values. Mask and image dimensions must match.
When the adjusted branch is an exposure of the blend base, both operations lower
to one masked-exposure pass with the same clamped and optionally inverted mask.
Shared image branches are cached for one render evaluation so a local adjustment
does not recompute its common base.

`opacity` and `composite` operate on straight-alpha image data. Opacity only
multiplies the alpha channel. `composite` evaluates a blend mode on straight
RGB, multiplies top alpha by its opacity input, then applies source-over:

```text
a_s = top.a * opacity
a_o = a_s + base.a * (1 - a_s)
C_o = ((1 - a_s) * base.a * C_b + a_s * ((1 - base.a) * C_s + base.a * B(C_b, C_s))) / a_o
```

`normal`, `multiply`, `screen`, `overlay`, `darken`, `lighten`, `add`, and
`difference` are deterministic per-pixel modes. LUTs, color conversion,
opacity, and compositing preserve alpha; only final encoded storage quantizes
it. PNG preserves alpha and JPEG does not.

## 8. Output

Output nodes choose:

- Display or archival color space.
- Transfer function.
- Bit depth.
- Gamut-mapping policy.
- Metadata policy.
- Optional dithering.

Initial output-oriented targets should include:

- sRGB display output.
- Display P3.
- Linear or encoded 16-bit TIFF/PNG for archival workflows.
- JPEG for previews and distribution.

Output conversion is where display clipping and gamut mapping occur. If a graph
requests an output transform that cannot represent the image, the result must
report clipping rather than hiding it.

The implemented output policies are:

- `gamut_mapping="clip"` retains direct channel clipping and is the default,
  preserving existing output behavior.
- `gamut_mapping="compress"` maps target RGB negatives to zero, finds the peak
  nonnegative channel, and scales all nonnegative channels together when that
  peak exceeds one. This keeps highlight relationships instead of independently
  clipping channels.
- `dither="none"` is the default exact path.
- `dither="ordered-8x8"` applies a deterministic Bayer offset before
  `Rgba8Unorm` quantization. It uses global execution coordinates, so tile and
  full-frame results are identical for the same execution size.

These policies act only at output. They do not clamp scene-linear
intermediates.

## 9. LUTs and profiles

LUT and profile files are versioned data resources, not node code.

- A LUT declares its expected input space, domain, dimensionality, and precision.
- A camera profile declares the camera reference and transform method.
- Profile identifiers are stable and content-addressed where practical.
- Missing profiles fail explicitly or use a documented generic profile, never a
  silent arbitrary matrix.

Creative LUTs are not a substitute for input color management. Their placement is
defined by the graph.

The initial implementation resolves built-in sRGB and Display P3 profiles
directly. Arbitrary ICC profile support may later add LittleCMS behind the same
transform boundary if real inputs require it; it is not part of the initial
dependency stack.

The implemented creative LUT interchange is Adobe/Resolve `.cube` version 1:

- Exactly one `LUT_1D_SIZE` or `LUT_3D_SIZE` declaration.
- Optional `TITLE`, `DOMAIN_MIN`, and `DOMAIN_MAX`.
- Three finite RGB values per table row, with exactly the declared count.
- 3D row order with red varying fastest, then green, then blue.
- 32 MiB maximum file, 1D size `2..=65536`, and 3D size `2..=64`.

One-dimensional lookup is linear per channel between table rows. Three-
dimensional lookup is trilinear across the eight surrounding entries on the
GPU. Inputs outside the declared domain clamp to its edge. LUT identity includes
the format version, declared color space, domain, dimensions, and table content.
It is registered as a graph resource, referenced by a typed Lut input, and never
embedded in graph JSON. The LUT's declared color space must match the image
branch; insert explicit `color.convert` nodes rather than assuming an encoded
or linear interpretation.

## 10. Scopes and analysis

Scopes and patch statistics are GPU reductions over one selected graph point.
The analysis space is explicit in every result:

- Working image nodes: unclamped scene-linear Rec.2020.
- Explicitly converted image nodes: the node's declared linear or encoded space.
- sRGB output nodes: encoded sRGB.
- Display P3 output nodes: encoded Display P3.
- Mask nodes: coverage in `[0, 1]`.

Image and output values are never mixed in a single scope. Output analysis runs
the same output transform and `Rgba8Unorm` storage conversion as export into a
transient analysis texture, then reduces its normalized stored levels. It does
not create or read back the frame-sized RGBA buffer used by `Engine.render`.
Image analysis rejects non-finite RGB rather than returning corrupted
reductions. Only bounded histograms, waveform/vectorscope grids, patch
summaries, and mask summaries cross back to Python.

Histogram binning, clipping, percentile midpoint, waveform orientation,
vectorscope axes, patch coordinate, and preview-resampling semantics are
normative in [Inspection and Scopes](./inspection.md). The preview shown to a
user or AI is display-referred, while numerical analysis retains the declared
working or encoded space described above.

## 11. Determinism

Color transforms and lookup interpolation must be deterministic for a fixed
engine version and profile set.

GPU floating-point differences across backends are acceptable only within the
documented rendering tolerance. A transform that relies on unordered reductions
must use a documented, stable reduction method if its result affects color.

## 12. Color tests

Tests should use:

- Synthetic gradients and color patches.
- Known matrix round trips.
- Synthetic camera profiles.
- LUT interpolation fixtures.
- Gamut and clipping cases.
- HDR and out-of-range values.
- Adversarial transfer-function combinations.

At least one end-to-end fixture should exercise a real camera profile, but no test
suite may require one specific camera model to validate generic color behavior.
