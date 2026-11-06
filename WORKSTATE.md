# Work State

Updated: 2026-11-06
Branch: `rewrite/rust-core`
Latest commit: `8d4bda3 feat: add log-luminance tone curve node`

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
  log-luminance contrast, log-luminance tone curve, sRGB/Display P3 export, and
  a one-image decoded-source cache.
- Current blocker: the automated goal runner assigned an invalid one-token
  budget and stopped before implementation began.

## Next Batch

Implement a composable `selective_color` node:

1. Convert Rec.2020 linear RGB to OKLab/OKLCh on the GPU.
2. Select a circular hue range with configurable feathering.
3. Adjust hue, saturation, and perceptual lightness by the selection weight.
4. Validate identity behavior, selective isolation, real-RAW appearance, and
   warm-render performance.
5. Update the Python stub and color/API docs, then commit.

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

Also render a real RAW sample and validate the exported ICC profile.
