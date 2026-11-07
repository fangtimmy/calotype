# ADR 0007: Project license and wheel matrix

- Status: Accepted
- Date: 2026-11-07

## Context

The first SDK release needs a project license, a documented and reproducible
wheel matrix, and a complete answer for the rawler LGPL-2.1 distribution and
relinking obligations that ADR 0006 flagged as open work.

## Decision

License the calotype Python SDK and Rust workspace under the MIT License.

- MIT is compatible with rawler's LGPL-2.1 and does not introduce the
  patent-clause interaction that Apache-2.0 has with GPLv2-family code.
- The project is a library consumed from Python, so a permissive license fits
  the same role MIT plays across the Rust ecosystem.
- `LICENSE` carries the project license; `THIRD_PARTY_NOTICES.md` records
  dependency licenses and the LGPL-2.1 compliance posture.

The supported wheel matrix is:

- One `pyo3` abi3 wheel per platform, built by `maturin` from the single Rust
  + `wgpu` + WGSL source tree.
- Tag `cp310-abi3` with `requires-python >= 3.10`: one wheel serves Python
  3.10 and later.
- `macos_*_arm64` and `macos_*_x86_64` wheels on macOS 26 via Metal, and
  `manylinux_2_35_x86_64` wheels on Linux via Vulkan, matching the two CI
  platforms. No other platforms are claimed.
- Both platform wheels are built, installed into a clean `uv` environment, and
  compared against the source-tree render in CI
  (`scripts/verify.sh` and `scripts/test-installed-wheel.sh`).

## Consequences

- The native extension is MIT, but the rawler portion remains LGPL-2.1 with the
  relinking obligations documented in `THIRD_PARTY_NOTICES.md`.
- Wheel tags are produced by maturin and pyo3 abi3 rather than hand-authored
  platform metadata, so the matrix cannot drift from what CI actually builds.
- Adding another supported platform is a CI and wheel-tag decision, not a
  source-tree fork.
