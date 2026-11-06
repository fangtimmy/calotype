# Work State

Updated: 2026-11-06
Branch: `rewrite/rust-core`
Latest feature commit: `4dd18e9 feat: add three-way color grading node`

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
  scene-linear black/white point, log-luminance contrast, log-luminance tone
  curve, OKLCh selective color, three-way color grading, sRGB/Display P3 export,
  render analysis, a bounded diagnostic RGB view, and a one-image decoded-source
  cache.
- Black/white point maps Rec.2020 luminance through an explicit scene-linear
  interval. Values below the black point become zero, the white point maps to
  one, and highlights above it remain above one for later graph nodes. RGB is
  scaled by the luminance ratio, and `black_point=0, white_point=1` is an exact
  pass-through.
- Three-way grading uses smooth, normalized log-luminance weights for shadows,
  midtones, and highlights. Each wheel adds a bounded OKLab chroma vector at
  constant OKLab lightness, and overlapping wheels blend their tint directions.
  Zero-strength wheels are an exact pass-through.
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

Start the mask foundation for local adjustments:

1. Add an explicitly typed scalar mask output, starting with a luminance range
   mask rather than making masks an untyped image convention.
2. Add a masked blend node that combines two image branches with the same
   dimensions and preserves alpha independently of color.
3. Validate identity/full mask boundaries, partial blending, graph composition,
   and a real RAW local adjustment.
4. Measure preview overhead and update the Python stub and mask/API docs.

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

- All Rust, Clippy, Ruff, and pytest gates pass: 20 Rust tests, 12 Python tests.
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
- Black/white point `0.012/0.92` on that full RAW changed mean luminance from
  `0.1385` to `0.1396`, low clipping from `0.0035%` to `4.48%`, and left high
  clipping at `0.0075%`. The 2K preview chain median changed from `64.41 ms` to
  `68.95 ms`, a `4.54 ms` node overhead.
- Teal-shadow/warm-highlight three-way grading (`0.35/0.25` strengths) changed
  full-frame mean luminance from `0.1403` to `0.1405`, low clipping from `3.24%`
  to `3.85%`, and left high clipping at `0.01%`. The 2K preview chain median
  changed from `58.50 ms` to `67.74 ms`, a `9.24 ms` node overhead.

Also render a real RAW sample and validate the exported ICC profile for every
batch.
