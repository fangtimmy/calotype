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

### 3.2 Encoded images

JPEG, PNG, TIFF, HEIF, and other encoded inputs are converted to working color
before creative grading.

- ICC profiles are honored when present.
- Untagged sRGB data is treated as sRGB only when format conventions justify it.
- Embedded previews are never mistaken for full image data.
- 8-bit, 16-bit, and floating-point inputs retain their declared precision and
  range metadata.

### 3.3 Already-linear images

Linear TIFF, LinearRaw DNG, and generated buffers may enter the graph directly if
their color metadata is complete. A missing color space is an error, not a reason
to guess.

## 4. Intermediate representation

GPU image resources use a wide linear representation, initially `RGBA16Float`
with `f32` shader arithmetic.

Reasons:

- Sufficient dynamic range for RAW highlights and aggressive grading.
- Half-size storage compared with `RGBA32Float`.
- Broad support across graphics backends.
- No need to expose backend-specific texture formats in the public API.

The engine may promote specific intermediates to higher precision when a node
requires it. Precision requirements are part of node metadata and cache keys.

Clamping is an explicit output transform, not an intermediate default.

## 5. Transform types

Supported transform categories should include:

- Primaries matrix.
- Chromatic adaptation matrix.
- Transfer function: linear, sRGB, gamma, PQ, HLG, and registered custom curves.
- Camera profile: matrix, matrix plus LUT, or other documented characterization.
- ICC profile transform at input/output boundaries.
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

## 9. LUTs and profiles

LUT and profile files are versioned data resources, not node code.

- A LUT declares its expected input space, domain, dimensionality, and precision.
- A camera profile declares the camera reference and transform method.
- Profile identifiers are stable and content-addressed where practical.
- Missing profiles fail explicitly or use a documented generic profile, never a
  silent arbitrary matrix.

Creative LUTs are not a substitute for input color management. Their placement is
defined by the graph.

## 10. Scopes and analysis

Analysis values are computed from a clearly declared space.

Required analysis outputs:

- Channel histograms.
- Luminance histogram.
- Clipping percentages at low and high ends.
- Per-channel black and white points.
- Saturation distribution.
- Waveform and parade data.
- Vectorscope data.
- Sampled patch values in working, Lab/OKLab, and output spaces.

The preview shown to a user or AI should be display-referred. Numerical scope data
must state whether it refers to the working image or the output image.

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
