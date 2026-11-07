# Third-party notices

calotype links against the following third-party libraries. Their licenses are
reproduced or referenced below. This file covers direct runtime dependencies;
the complete transitive dependency set and its resolved versions are pinned in
`Cargo.lock` (Rust) and `uv.lock` (Python).

## Rust runtime dependencies

| Crate | Version | License (SPDX) |
| --- | --- | --- |
| `bytemuck` | 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| `image` | 0.25.10 | MIT OR Apache-2.0 |
| `moxcms` | 0.8.1 | BSD-3-Clause OR Apache-2.0 |
| `pollster` | 0.4.0 | Apache-2.0 OR MIT |
| `rawler` | 0.8.0 | LGPL-2.1-only |
| `serde` | 1.0.229 | MIT OR Apache-2.0 |
| `serde_json` | 1.0.154 | MIT OR Apache-2.0 |
| `sha2` | 0.10.9 | MIT OR Apache-2.0 |
| `thiserror` | 2.0.21 | MIT OR Apache-2.0 |
| `tiff` | 0.11.3 | MIT |
| `wgpu` | 30.0.1 | MIT OR Apache-2.0 |
| `pyo3` | 0.30.1 | MIT OR Apache-2.0 |

Where a crate is dual-licensed, calotype consumes it under the more permissive
option. `moxcms` is pulled in transitively through `image` and `rawler` and is
used under BSD-3-Clause.

## Python runtime and tooling dependencies

| Package | License (SPDX) |
| --- | --- |
| `numpy` | BSD-3-Clause |
| `pytest` (dev) | MIT |
| `ruff` (dev) | MIT |
| `maturin` (build) | MIT OR Apache-2.0 |

## rawler LGPL-2.1 compliance

`rawler` 0.8.0 is the RAW decoder. It is licensed under the GNU Lesser General
Public License, version 2.1 only (`LGPL-2.1`). The full license text is vendored
at `licenses/rawler-LGPL-2.1.txt`.

Distribution obligations for the current builds:

- The wheel statically links rawler into the native extension. Because LGPL-2.1
  applies to the rawler portion of the combined work, calotype keeps that
  portion redistributable and relinkable.
- The rawler source for the exact pinned version is available from crates.io as
  `rawler 0.8.0` and is also fetched into the local Cargo registry during a
  normal build. The license text is reproduced in full in this repository.
- calotype's own Rust source is MIT-licensed and published in this repository,
  so a recipient can rebuild the combined native extension against a modified
  rawler. No proprietary calotype code is mixed into rawler.
- The rawler boundary is isolated in the decoder layer (see
  `docs/decisions/0005-decoder-boundary.md` and
  `docs/decisions/0006-rawler-decoder.md`). No rawler type or display-processing
  pipeline leaks into the public Python API.
- To replace rawler, rebuild the wheel from source with the modified crate
  pinned in `Cargo.toml`. Nothing in calotype depends on rawler internals beyond
  its documented decode API.

No other LGPL or GPL code is distributed in the wheel.
