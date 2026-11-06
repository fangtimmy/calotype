# Work State

Updated: 2026-11-06
Branch: `rewrite/rust-core`
Latest feature commit: `1ea387f feat: expose render statistics and diagnostic RGB view`

## Objective

Iterate toward a general, cross-platform professional RAW grading engine:

- Rust core with one shared `wgpu`/WGSL rendering path.
- Python SDK as the only public interface.
- Scene-linear Rec.2020 working space with f32 GPU intermediates.
- Composable, free-form image DAG with no fixed grading pipeline.
- Every batch must pass real-RAW, color, performance, and full-suite validation
  before it is committed.

## Current State

- The worktree is clean.
- No code batch is in progress.
- Implemented: RAW ingestion, white balance, exposure, saturation,
  log-luminance contrast, log-luminance tone curve, OKLCh selective color,
  sRGB/Display P3 export, render analysis, a bounded diagnostic RGB view, and a
  one-image decoded-source cache.
- Selective color converts Rec.2020 linear input to OKLab on the GPU, selects a
  circular OKLCh hue band with feathering and near-neutral suppression, and
  applies weighted hue, chroma, and lightness changes. Pixels outside the
  selection and zero-shift renders are exact pass-throughs.
- `RenderResult.stats` lazily summarizes the existing encoded output readback:
  per-channel range, low/high RGB channel clipping percentages, and mean
  Rec.2020 luminance. Statistics describe output-referred pixels after clipping,
  do not trigger another GPU render/readback, and are cached after first access.
- `RenderResult.to_numpy(max_edge=...)` requests an area-averaged, aspect-preserving
  RGB8 copy from the Rust core. Python/NumPy only receives the finished buffer;
  image processing remains in the shared wgpu path.
- NumPy is an explicit Python dependency for the diagnostic array handoff. The
  Rust core does not link the NumPy C API, avoiding the macOS import failure from
  the abandoned direct `numpy` crate integration.

## Next Batch

Add scene-linear black and white point controls:

1. Define identity, inversion, and out-of-range behavior in scene-linear Rec.2020.
2. Preserve hue by operating through luminance while leaving unclamped highlights
   available to later nodes.
3. Validate synthetic ramps, identity, clipping statistics, graph composition,
   and a real RAW render.
4. Measure preview overhead and update the Python stub and color/API docs.

## Verification

Run before every batch commit:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
uv run ruff check python tests examples
uv run ruff format --check python tests examples
uv run maturin develop --release
uv run pytest -q
```

Latest batch verification:

- All Rust, Clippy, Ruff, and pytest gates pass: 18 Rust tests, 10 Python tests.
- Release wheel builds for abi3 Python >= 3.10 and declares `numpy>=2.0`.
- Real RAW: Sony ILCE-7CM2 `DSC00971.ARW`, 3072x4608. Selected green foliage
  shifted toward yellow-green while sky, clouds, and neutral stone stayed stable.
- Exported Display P3 JPEG contains an ICC profile identified as `Display P3`.
- Apple M4 Pro / Metal, warm decoded-source cache, selective-color graph:
  2K-long-edge median `27.18 ms`; full 3072x4608 readback `52.32 ms`.
- Statistics on that render took `5.15 ms` on first access and were effectively
  free when cached. The `max_edge=512` diagnostic view took `75.78 ms` and
  produced a writable `(512, 341, 3)` `uint8` array.
- Neutral versus selectively graded full-frame mean luminance changed from
  `0.1372` to `0.1385`; low clipping changed from `0.0022%` to `0.0042%` and
  high clipping from `0.0052%` to `0.0053%`.

Also render a real RAW sample and validate the exported ICC profile for every
batch.
