# calotype

**Status:** early implementation. The native vertical slice decodes camera RAW
and JPEG, PNG, and TIFF inputs, takes them into linear Rec.2020 with explicit
camera or ICC profiling, grades the result through a Rust graph on `wgpu`, then
exports PNG or JPEG. The grading node set is still intentionally small, with
exposure, white balance, saturation, and contrast
plus scene-linear black/white point, log-luminance tone curve, independent
smooth shadows/highlights/whites/blacks zones, per-channel linear RGB curves,
global OKLCh adjustment, an eight-band OKLCh hue mixer, an unclamped
black-and-white channel mixer, and OKLCh selective-color plus three-way
color-grade nodes currently available. Typed
luminance, geometric, OKLCh color-range, and freehand brush masks, mask inversion
and combination, typed mask blur, imported grayscale/alpha raster masks, and
masked blending support local adjustments. Shared-halo separable Gaussian blur,
local contrast, and edge-aware denoise provide spatial detail without a fixed
pipeline. Explicit crop, rotate, and scale nodes create upright coordinate
frames, with typed mask transforms and node-local preview/export geometry.
Registered 1D/3D `.cube` LUTs, explicit color-space conversions, straight-alpha
opacity and blend-mode compositing, gamut compression, and deterministic output
dither extend the same free-form DAG.
Graphs serialize as deterministic, versioned JSON and rebind RAW or encoded
sources and LUT resources by content identity when loaded. Any Image or Output
node can be inspected directly with bounded GPU histograms, waveform and
vectorscope reductions, clipping and percentiles, normalized patch statistics,
and typed mask coverage summaries.

calotype is a local, deterministic, non-destructive image color-grading engine
designed to be driven by AI-written Python programs.

The public contract is a Python SDK. The image-processing core is implemented in
Rust and executes on the GPU through `wgpu`. There is no bundled web UI, command
line interface, REPL protocol, or agent protocol. A future MCP integration would
be an optional adapter over the Python SDK, not part of the engine.

## Working example

```python
import calotype as ct

with ct.Engine() as engine:
    photo = engine.open("input.ARW")

    graph = ct.Graph()
    source = graph.source(photo)
    balanced = graph.white_balance(source, temperature=5200, tint=4)
    exposed = graph.exposure(balanced, ev=0.35)
    graded = graph.saturation(exposed, amount=1.08)
    graded = graph.black_white_point(graded, black_point=0.004, white_point=0.96)
    graded = graph.contrast(graded, amount=0.12)
    graded = graph.shadows(graded, amount=0.12)
    graded = graph.highlights(graded, amount=-0.08)
    graded = graph.rgb_curve(
        graded,
        red=[(0.0, 0.0), (0.5, 0.52), (1.0, 1.03)],
        green=[(0.0, 0.0), (1.0, 1.0)],
        blue=[(0.0, 0.0), (0.4, 0.37), (1.0, 0.98)],
    )
    bands = [(0.0, 1.0, 0.0)] * 8
    bands[0] = (5.0, 1.08, 0.01)
    graded = graph.oklch_adjust(
        graded,
        hue_shift=4.0,
        chroma_scale=1.04,
        lightness_offset=-0.005,
    )
    graded = graph.hue_bands(graded, bands=bands)
    graded = graph.three_way_grade(
        graded,
        shadows_hue=240,
        shadows_strength=0.15,
        highlights_hue=45,
        highlights_strength=0.1,
    )
    graded = graph.selective_color(
        graded,
        hue=153,
        hue_range=50,
        feather=12,
        saturation_shift=8,
        lightness_shift=-3,
    )
    graded = graph.log_tone_curve(
        graded,
        points=[(-8.0, -8.0), (-2.0, -2.4), (0.0, 0.0), (2.0, 2.5), (8.0, 7.0)],
    )
    highlights = graph.luminance_range_mask(
        graded, low_ev=0.5, high_ev=6.0, feather_ev=0.4
    )
    localized = graph.blend(graded, graph.exposure(graded, ev=-0.4), highlights)
    output = graph.output(localized, color_space="display-p3")

    graph.save("grade.calotype.json")
    restored = ct.Graph.load("grade.calotype.json", sources=[photo])
    output = restored.output_handle("main")

    result = engine.render(output, long_edge=1200)
    result.save("preview.jpg")
    print(result.stats.mean_luminance)
    print(result.diagnostics.cache_hits, result.diagnostics.cache_misses)

    before = engine.analyze(balanced, long_edge=1200)
    after = engine.analyze(
        localized,
        long_edge=1200,
        patches=[(0.35, 0.25, 0.15, 0.20)],
    )
    print(before.diagnostics.analysis_space)  # rec2020-linear
    print(before.high_clipping_percent)
    print(after.patches[0].rgb_mean)
```

Creative LUTs are ordinary content-addressed graph resources. A LUT declares
the color space of its samples; add an explicit conversion when it does not
match the current image branch:

```python
look = ct.Lut.from_cube("Kodak-2383.cube", color_space="srgb")
sRGB = graph.convert_color_space(localized, "srgb")
graded = graph.lut3d(sRGB, look)
working = graph.convert_color_space(graded, "rec2020-linear")
output = graph.output(
    working,
    color_space="display-p3",
    gamut_mapping="compress",
    dither="ordered-8x8",
)

restored = ct.Graph.load(
    "grade.calotype.json",
    sources=[photo],
    luts=[look],
)
```

The initial LUT interchange format is Adobe/Resolve `.cube` with one
`LUT_1D_SIZE` or `LUT_3D_SIZE` table and optional `DOMAIN_MIN`, `DOMAIN_MAX`,
and `TITLE` lines. LUT payloads are not duplicated into graph JSON; the document
stores a content identity and metadata, and loading requires the matching LUT
binding.

The SDK remains an early API. The rest of the documentation describes the target
contract, including features that are not implemented yet.

## Development

```bash
uv sync
uv run maturin develop --release
uv run python examples/raw_preview.py input.ARW
uv run python examples/synthetic_preview.py
uv run pytest
cargo test
./scripts/verify.sh macos /tmp/calotype-macos-artifacts
./scripts/test-linux-container.sh
```

Install from a wheel with `uv pip install`, or build from source as above. The
SDK is `cp310-abi3` for Python 3.10+ on macOS (Metal) and Linux (Vulkan). See
[docs/install.md](docs/install.md) for the supported matrix.

The Linux script builds a Debian environment with Mesa lavapipe and runs the
same Gate commands inside Vulkan. CI also builds and smoke-tests abi3 wheels on
macOS and Linux. The Linux source tree is copied into the image; only the
artifacts directory is mounted writable, so the host Python extension cannot be
modified. Lavapipe is a correctness profile only.

## Design goals

- **General by construction.** Camera models, RAW formats, image sizes, color
  spaces, and platforms are data or capability boundaries, never hard-coded
  defaults.
- **Python for orchestration.** AI can compose, inspect, cache, compare, and
  batch-process images by writing normal Python programs.
- **A composable image graph.** Operations are nodes in a typed directed acyclic
  graph. The engine does not impose a fixed sequence of grading stages.
- **Explicit lookup transforms.** LUT and profile versions are part of
  serialization and cache identity; grading nodes never silently apply a hidden
  camera or creative look.
- **Correct color by default.** Work proceeds in unclamped linear color, with
  explicit input, working-space, and output transforms.
- **GPU first.** Rendering, masks, curves, and compositing run on the GPU through
  one cross-platform abstraction.
- **One numeric path.** Color image intermediates use `RGBA32Float`, typed masks
  use scalar `R32Float`, and there is no public or platform-specific
  half-precision path.
- **One implementation path.** macOS and Linux share the same Rust source,
  shaders, and Python API. The GPU backend (Metal, Vulkan, or another supported
  backend) is selected at runtime by `wgpu`.
- **Inspectable artifacts.** Graphs serialize deterministically, renders expose
  scopes and statistics, and every result is reproducible from source plus
  graph.

## Non-goals

- A web application or graphical editor.
- A command line application as a second public surface.
- A custom wire protocol or long-running editing server.
- Camera-specific APIs such as `camera_vendor_model_shadows`.
- Platform-specific renderer forks such as `metal_renderer` and
  `vulkan_renderer`.
- Exact visual parity with any proprietary editor. The target is a capable,
  predictable grading system with documented color behavior.

## Architecture at a glance

```text
AI-authored Python
        |
        v
Public Python SDK
        |
        v
PyO3 boundary
        |
        v
Rust engine
  +-- rawler and encoded-image decoding
  +-- camera profiles and built-in color transforms
  +-- typed image graph
  +-- scheduling, caching, and resource lifetime
        |
        v
wgpu
  +-- macOS: Metal backend
  +-- Linux: Vulkan backend
  +-- other backends as available
```

## Documentation

- [Documentation index](docs/README.md)
- [Installation](docs/install.md)
- [Supported formats](docs/formats.md)
- [Color policy](docs/color-policy.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Architecture](docs/architecture.md)
- [Public Python API](docs/public-api.md)
- [Inspection and scopes](docs/inspection.md)
- [Typed image graph](docs/node-graph.md)
- [Color management](docs/color.md)
- [RAW and decoded image ingestion](docs/raw.md)
- [GPU and platform model](docs/gpu.md)
- [Testing strategy](docs/testing.md)
- [Roadmap](docs/roadmap.md)
- [Execution plan](PLAN.md)
- [Architecture decisions](docs/decisions/)

## Generality rule

The development corpus may start with a particular camera, RAW format, operating
system, or GPU. Those are test conditions only. A design is not accepted if it
requires a change to the public API, graph model, renderer, or file layout when a
new camera family, input format, color space, or supported platform is added.

Project-specific implementation notes and benchmark results belong in the test
or performance documentation. They must not leak into core architecture.

## Distribution

The SDK is distributed as a single abi3 wheel per platform, built by `maturin`
from the shared Rust + `wgpu` + WGSL source tree. `cp310-abi3` serves Python
3.10 and later. The only supported platforms are macOS (Metal) and Linux
(Vulkan), mirroring the CI wheel builds. See
`docs/decisions/0007-licensing-and-wheel-matrix.md` for the full matrix.

## License

The calotype Python SDK and Rust workspace are licensed under the MIT License
(`LICENSE`). The `rawler` RAW decoder remains under LGPL-2.1; its license text
and relinking obligations are documented in `THIRD_PARTY_NOTICES.md` and
vendored at `licenses/rawler-LGPL-2.1.txt`.
