# Supported formats

Input format is detected from file content, not from the file extension.

## Input

| Class | Formats | Notes |
| --- | --- | --- |
| Camera RAW | formats supplied by rawler `0.8.0` | Scene-linear Rec.2020 after decoding |
| Encoded raster | 8-bit or 16-bit JPEG, PNG, TIFF | Embedded ICC or the documented untagged convention |

- HEIF, AVIF, and floating-point encoded images raise
  `UnsupportedFormatError` until they are supported.
- Decode failures raise `DecodeError`, `DecodeLimitError`,
  `UnsupportedFormatError`, or `UnsupportedProfileError`. The exact mapping is
  in [Public API](public-api.md#4-opening-images).
- RAW decoding, camera profiles, and demosaicing are described in
  [RAW and decoded image ingestion](raw.md).

## Output

`RenderResult.save(path)` writes PNG or JPEG based on the output extension.
Output color spaces are selected with `graph.output(..., color_space=...)`:
`srgb`, `display-p3`, and their linear variants, plus `rec2020-linear`.

## Synthetic sources

`graph.synthetic_pattern(width, height)` creates a deterministic test pattern
without touching the file system. It exists for examples and diagnostics; it is
not a general image decoder.
