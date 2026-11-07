# Color policy

calotype has one numeric path and no hidden pipeline. The canonical description
is [Color management](color.md); this page is the release-facing summary.

- The working space is scene-linear Rec.2020 with `RGBA32Float` intermediates.
  There is no half-precision path.
- Every input is normalized to an explicit profile. RAW uses the decoder's
  camera profile; encoded images use an embedded ICC or the format's documented
  untagged convention.
- Color spaces and transforms are explicit metadata. The engine never picks a
  different space or a different camera interpretation when a profile is
  missing; it raises instead.
- Grading nodes operate on linear Rec.2020. Pointwise nodes do not implicitly
  clamp intermediate values and do not modify alpha.
- Output space is chosen per `graph.output`. sRGB and Display P3 are
  output-referred, gamma-encoded spaces; output clipping and gamut behavior are
  documented in [Color management](color.md#8-output).
- LUTs, profiles, and graph documents carry version and identity fields that
  participate in cache keys and serialization.

The supported color-space strings are `rec2020-linear`, `srgb-linear`,
`display-p3-linear`, `srgb`, and `display-p3`.
