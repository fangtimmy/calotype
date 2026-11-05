# ADR 0006: rawler as the Initial RAW Decoder

- Status: Accepted
- Date: 2026-11-05

## Context

calotype needs one RAW decoder that fits a Rust core, produces linear image data
for the GPU graph, and does not add a second native toolchain to the initial
build.

The practical candidates were rawler and LibRaw.

- rawler is a pure Rust library from the DNGLab project. It parses RAW pixels,
  metadata, CFA data, and DNG opcodes, and can produce demosaiced `f32` output.
  Its public API is still pre-1.0 and does not follow semantic versioning.
- LibRaw is a mature C/C++ decoder with broader historical camera coverage and
  dual LGPL-2.1/CDDL-1.0 licensing. It requires an FFI and native build layer.

## Decision

Use rawler as the only RAW decoder in the initial implementation.

- Pin rawler to exactly `0.8.0` in `Cargo.toml` and commit `Cargo.lock`.
- Treat rawler upgrades as explicit decoder changes with conformance and
  regression runs.
- Use rawler for format probing, RAW metadata, pixel decoding, and demosaicing.
- Consume linear image data from rawler. Do not expose rawler's display rendering
  or processing-plan structure as calotype's public pipeline.
- Keep all rawler-specific types behind the decoder boundary.
- Guard decoder calls at the native boundary and translate failures into typed
  calotype errors.
- Validate the decoder against a cross-manufacturer corpus before a stable
  release.

Do not link LibRaw alongside rawler. If rawler fails a required coverage or
quality case, evaluate replacing it as a whole. Maintaining two RAW decoders is
not justified for the initial architecture.

## Consequences

Positive:

- No C++ build dependency or FFI layer in the initial stack.
- Native Rust metadata and pixel types integrate directly with the engine.
- Linear `f32` output matches the GPU intermediate representation.
- Decoder choice remains replaceable without changing graph or Python contracts.

Negative:

- rawler is less mature than LibRaw and its API can change between releases.
- Some rare cameras or malformed files may not decode.
- rawler is LGPL-2.1. Binary distribution requires a license-compliance review.
- A decoder vulnerability or panic remains a security boundary even with Rust.

## Rejected alternative

LibRaw is not selected initially because it adds a C/C++ build and binding layer
for capabilities calotype does not yet need. Its wider coverage remains a reason
to replace rawler if real conformance evidence demands it.
