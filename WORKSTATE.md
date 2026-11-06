# Work State

Updated: 2026-11-06
Branch: `rewrite/rust-core`
Latest feature commit: `412c53c feat: add OKLCh selective color node`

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
  sRGB/Display P3 export, and a one-image decoded-source cache.
- Selective color converts Rec.2020 linear input to OKLab on the GPU, selects a
  circular OKLCh hue band with feathering and near-neutral suppression, and
  applies weighted hue, chroma, and lightness changes. Pixels outside the
  selection and zero-shift renders are exact pass-throughs.

## Next Batch

Add render analysis to make color behavior directly observable from Python:

1. Expose a diagnostic downsampled pixel view without making Python the normal
   pixel-processing path.
2. Compute summary statistics in the output color space: channel minima/maxima,
   mean Rec.2020 luminance, and low/high clipping percentages.
3. Validate known synthetic patches, identity and selective-color masks, a real
   RAW render, and warm-preview overhead.
4. Update the Python stub and API/color docs, then commit.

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

- All Rust, Clippy, Ruff, and pytest gates pass: 15 Rust tests, 8 Python tests.
- Real RAW: Sony ILCE-7CM2 `DSC00971.ARW`, 3072x4608. Selected green foliage
  shifted toward yellow-green while sky, clouds, and neutral stone stayed stable.
- Exported Display P3 JPEG contains an ICC profile identified as `Display P3`.
- Apple M4 Pro / Metal, warm decoded-source cache, selective-color graph:
  2K-long-edge median `32.46 ms`; full 3072x4608 readback `52.32 ms`.

Also render a real RAW sample and validate the exported ICC profile for every
batch.
