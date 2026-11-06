# RAW and Decoded Image Ingestion

## 1. Scope

This document describes input ingestion in general. A RAW decoder, camera model,
or file extension is never the definition of the engine.

The ingestion layer must eventually support:

- RAW files from multiple manufacturers and sensor layouts.
- DNG files, including LinearRaw and CFA variants.
- Encoded images such as JPEG, PNG, TIFF, and HEIF.
- Synthetic and generated images.
- Inputs with or without embedded profiles.

The current development corpus is only a validation set. It must not shape public
APIs or core branches.

## 2. Format detection

Detection is based on file content and decoder probes, not extension alone. The
current implementation reads the leading bytes, dispatches JPEG and PNG through
the encoded decoder, probes all other candidates with rawler, and falls back to
the encoded TIFF path only after inspecting the TIFF structure for camera-RAW
markers. DNG/CFA/SubIFD metadata and the CR2 header make fallback
non-destructive: a recognized or structurally raw TIFF never exposes an
embedded preview as the full decoded image.

The order is:

1. Read a small header.
2. Ask registered decoders whether they recognize the content.
3. Resolve ambiguity using confidence and explicit user intent.
4. Fail clearly when no decoder is available.

Renaming a TIFF to `.ARW` or a JPEG to `.DNG` must not automatically select a
camera-specific interpretation.

The initial format set is:

- Camera RAW formats supported by rawler `0.8.0`.
- 8-bit and 16-bit JPEG, PNG, and TIFF without floating-point samples.
- Grayscale, grayscale-alpha, RGB, and RGBA encoded layouts.

HEIF/AVIF is detected and rejected with `UnsupportedFormatError` until a decoder
is added. Animated PNG and floating-point encoded images are also rejected
explicitly.

## 3. Normalized input description

Every decoder produces a normalized description independent of its native file
structure.

Required fields:

- Decoder name and version.
- Detected format and file content hash.
- Native width and height.
- Active image area.
- Default crop.
- Orientation.
- Bits per sample and sample layout.
- Black and white levels per channel.
- Color filter array pattern, channel layout, or RGB/gray interpretation.
- As-shot white balance metadata when available.
- Camera identity and profile identifier when available.
- Lens and correction metadata when available.
- Embedded preview and thumbnail capabilities.
- Color profile and transfer metadata.

Optional fields are represented as absent. They are never filled with plausible
but invented values.

`Photo.source_hash` uses lowercase `sha256:<hex>` over the exact bytes passed to
the decoder. Graph persistence also stores the decoder version, detected format,
and structured profile identity; all must match an explicitly supplied source
when loading.

## 4. Pixel representations

The normalized input may be one of several representations:

- Bayer CFA mosaic.
- Other CFA layouts such as X-Trans.
- Already-demosaiced RGB.
- Grayscale.
- Multi-frame or pixel-shift data when supported by a decoder.

The graph begins after the decoder has produced an image representation with
complete color metadata. The first implementation may support a subset of these
layouts, but the data model must not equate "RAW" with "Bayer."

## 5. RAW processing pipeline

The generic pipeline is:

```text
probe file
  -> extract metadata
  -> decompress sensor data
  -> normalize per-channel levels
  -> apply active-area/crop/orientation metadata
  -> demosaic when the source is mosaic
  -> apply camera white balance
  -> apply camera profile
  -> enter working color space
  -> upload to image graph
```

Not every decoder follows every step internally. A decoder that returns
already-demosaiced RGB declares that in its capabilities.

## 6. Dynamic metadata

No sensor assumption may be hard-coded unless it is a documented fallback for a
specific decoder and version.

Examples of values that must be read per file:

- Black level, which may differ by ISO, channel, or region.
- White level.
- Active area and crop.
- CFA pattern and orientation.
- Image dimensions.
- As-shot white balance.
- Camera profile identifier.
- Lens correction metadata.

The pipeline handles arrays and ranges, not only scalar defaults.

## 7. Decoder boundary

A decoder implementation provides, conceptually:

```text
probe(bytes) -> match result
inspect(path) -> normalized metadata
decode(path, options) -> pixel representation + metadata
```

It may also expose:

- Embedded preview extraction.
- Full-size or reduced-size decode modes.
- Demosaic support.
- Lens correction metadata.
- Profiles associated with the file or camera.

The decoder boundary is intentionally narrow:

- It does not create creative graph nodes.
- It does not choose a display look.
- It does not silently alter the graph.
- It reports capabilities rather than lying about unsupported output.

Supporting a new camera family should add decoder/profile data, not modify the
graph compiler or Python API.

The initial RAW implementation uses rawler pinned to one exact release. See
[ADR 0006](decisions/0006-rawler-decoder.md). Rawler supplies RAW pixels,
metadata, and demosaicing. calotype applies the as-shot white balance, adapts the
camera matrix to D65 when necessary, and maps camera RGB into linear Rec.2020.
Rawler's built-in sRGB rendering is not used, so its display look cannot leak
into the graph.

## 8. Demosaicing

Demosaicing is a quality-critical operation and must be selectable by policy:

- Fast preview.
- High-quality final render.
- Decoder-provided demosaic.
- Future GPU demosaic.

The image graph may consume a demosaiced result, but demosaic quality must remain
visible in metadata and benchmark reports. Preview and final results should use a
documented quality mode so previews do not hide artifacts.

## 9. Camera profiles

Camera characterization is data, not code.

A profile may be:

- A matrix pair.
- A matrix plus tone/curve data.
- A DNG-style profile.
- An ICC profile.
- A LUT-based profile.
- A generic input profile with explicit limitations.

Profile lookup uses an identifier derived from camera identity and metadata. If
the profile is missing, the engine must:

1. Report the missing profile.
2. Offer a documented generic behavior only if the caller explicitly allows it.
3. Never silently borrow a profile from a different camera model.

Creative looks are separate from camera profiles. A "cinematic" preset must not
change the meaning of the sensor characterization.

## 10. Encoded inputs

JPEG, PNG, TIFF, and HEIF use the same normalized-input concept:

- Decode to an appropriate representation.
- Resolve embedded ICC or color metadata.
- Convert to working color when required.
- Preserve orientation and metadata policy.
- Never process the embedded thumbnail as if it were the full image.

Input capabilities vary. The SDK exposes availability rather than pretending all
formats support all metadata.

Current encoded-image behavior:

- The main image is decoded. Embedded thumbnails and previews are never used as
  substitutes.
- JPEG and PNG without an ICC profile use the format's sRGB convention.
- TIFF without an ICC profile is rejected instead of guessing sRGB.
- Embedded sRGB and Display P3 ICC profiles are accepted for RGB and grayscale
  images with the sRGB transfer curve. Other ICC profiles raise
  `UnsupportedProfileError`.
- PNG `cHRM` without an ICC profile is accepted only when it matches sRGB.
  Display P3 PNG input therefore requires an embedded Display P3 ICC profile.
- Pixels enter the graph as normalized straight-alpha scene-linear Rec.2020.
  TIFF associated-alpha samples are unpremultiplied before transfer decoding.
  Preview downsampling weights RGB by alpha so transparent pixels do not bleed
  color into visible edges.
- EXIF orientation is applied before graph execution while the original
  orientation value remains available through `Photo.orientation`.
- Encoded files are capped at 1 GiB compressed input and 2 GiB normalized
  RGBA32Float working data. The `image` decoder also enforces its 512 MiB
  intermediate allocation limit. Exceeding any limit raises
  `DecodeLimitError`; there is no separate public decode-size configuration.

## 11. Lens correction

Lens correction is optional and metadata-driven:

- Distortion.
- Vignetting.
- Chromatic aberration correction.
- Crop and scale changes caused by correction.

Corrections should be graph operations or input transforms with explicit geometry
metadata. A camera model name alone must not trigger an unverified correction.

## 12. Cache and reproducibility

Decoded inputs are cacheable by:

- File content hash.
- Decoder name and version.
- Decode options.
- Camera profile version.
- Demosaic mode.

The cache stores normalized data, not assumptions about the public graph. A
decoder update invalidates affected entries.

The current implementation has no persistent decode cache. Within one
`Engine`, the decoded full-resolution `RGBA32Float` source texture is cached by
source identity independently of preview scale. If it fits the configured GPU
memory budget, changing preview size reuses that upload; preview-sized source
resamples are cached separately.

Reproducing an exported image requires the source content, decoder version,
profile versions, graph, render settings, and output transform.

## 13. Security

RAW decoders parse complex, often untrusted binary data. They must:

- Be isolated behind a narrow API.
- Have explicit size and allocation limits.
- Avoid panics crossing the native boundary.
- Report malformed data as typed errors.
- Run decoder fuzz tests when practical.

The engine must not treat "local file" as automatically trusted.

## 14. Test coverage

RAW testing should cover a matrix, not one camera:

- At least two manufacturers initially.
- Different sensor layouts where supported.
- Compressed and uncompressed variants.
- Low and high ISO.
- Full-size and reduced-size RAW.
- Multiple orientations.
- Different black/white levels.
- Missing and present embedded profiles.
- LinearRaw DNG.
- Corrupt and truncated files.

Fixtures should be small, legally distributable, or generated where possible.
Large local camera corpora can be used for private verification without becoming
repository dependencies.

## 15. Initial implementation scope

The first deliverable may support a narrow set of formats, but it must satisfy
the generic model:

- Content-based probing.
- Dynamic metadata.
- At least one common CFA layout.
- LinearRaw and demosaiced RGB paths.
- Explicit profile lookup.
- Typed failure for unsupported files.
- rawler as the only linked RAW decoder.
- Built-in sRGB and Display P3 profile resolution.
- Explicit failure for unsupported ICC profiles.
- Encoded JPEG, PNG, and TIFF ingestion through the same scene-linear graph path.

Adding a new decoder or profile pack must not require a graph schema change.
