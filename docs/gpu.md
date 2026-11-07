# GPU and Platform Model

## 1. Goals

The GPU layer must:

- Execute grading, masks, curves, filtering, and compositing at interactive speed.
- Use one source implementation on macOS and Linux.
- Hide backend-specific APIs from the Python SDK and graph.
- Adapt to device capabilities without branching on operating system.
- Avoid CPU/GPU copies in the normal editing path.
- Fail clearly when required capabilities are unavailable.

The GPU layer is not where camera or format behavior lives.

## 2. Graphics abstraction

`wgpu` is the only graphics API used by the engine.

At runtime, an adapter and backend are selected from those available on the
system. On the primary target platforms this normally means:

| Platform | Typical backend |
| --- | --- |
| macOS | Metal |
| Linux | Vulkan |

Those names describe runtime backends, not separate application code paths.
Engine and shader code must not contain:

- `if operating_system == "macos"` rendering branches.
- Separate Metal and Vulkan node implementations.
- Platform-specific graph or color behavior.
- A public "use Metal" or "use Vulkan" switch.

Diagnostics may report the selected backend. Behavior must remain defined by
capabilities and documented semantics.

## 3. Adapter selection

The engine requests the best available device for image compute.

Selection considers:

- Compute support.
- Required storage texture formats.
- Maximum texture dimension.
- Workgroup limits.
- Uniform and storage buffer limits.
- Timestamp query support for diagnostics, when available.
- Available memory and adapter type.

The default policy prefers a high-performance adapter. A caller may later request
a low-power or explicit diagnostic adapter, but such controls must not change
image semantics.

## 4. Capability-driven code

Portability is achieved through runtime capability checks, not platform
conditionals.

The engine queries the selected adapter for its actual limits and texture-format
features. The default device is requested with the adapter's reported limits
rather than `wgpu`'s conservative default limits. Engine setup records at least:

- Maximum 2D texture dimension.
- Maximum storage-buffer binding size.
- Maximum compute workgroup dimensions and invocations.
- Maximum compute workgroups per dimension.
- `Rgba32Float`, `R32Float`, and `Rgba8Unorm` storage support.
- Whether `Rgba32Float` can be sampled with a filtering sampler.

The current image path requires `Rgba32Float` upload, texture binding, and
storage access; `R32Float` texture and storage access for masks; and
`Rgba8Unorm` texture-binding, storage, and copy-source access for encoded output
and analysis. Missing required usages raise the typed capability error during
engine creation. Filter support is reported rather than assumed; current
resampling uses explicit texture loads and does not depend on a hardware
filtering sampler.

Each render plan declares requirements such as:

- `rgba32float` texture access.
- `float32-filterable` sampling where a node performs interpolated sampling.
- Single-channel mask storage.
- Read-only storage-buffer support for LUT tables.
- Maximum texture size sufficient for the requested image or tile.
- Maximum workgroup size.
- Optional shader features.

If a requirement is missing, the engine either:

1. Selects a documented, lower-capability algorithm, or
2. Raises a typed unsupported-capability error.

It must not silently produce a different visual result.

Image dimensions are checked against host addressing limits before any source
upload or intermediate allocation. The render planner then chooses full-frame or
tiled execution from the definition and execution dimensions, every reachable
node's halo, adapter texture and dispatch limits, decoded-source tile extents,
and the configured memory budget. A full-frame plan is selected only when every
required texture and dispatch fits and its complete working set fits the budget.
Otherwise a tile size is reduced until all source tiles, expanded halo tiles,
dispatch extents, and the estimated working set fit.
Planning uses the largest possible interior tile, including halo on both sides,
and a conservative source-window bound for every tile phase. It does not infer
safety from the smaller boundary tile at the image origin.

## 5. Resource formats

Initial image resources:

| Resource | Format | Notes |
| --- | --- | --- |
| Color image | `RGBA32Float` | Linear, unclamped, alpha reserved for composition |
| Mask | `R32Float` | Scalar coverage, no color transform |
| LUT 1D/3D | Read-only storage buffer of `vec4<f32>` | One shared interpolation kernel |
| Readback preview | `Rgba8Unorm` or encoded bytes | Display transform in shader, then readback |

Shader arithmetic and intermediate storage both use `f32`. The portable base
profile does not require shader `f16` support.

LUT payloads are cached by content identity and uploaded once per engine. The
1D kernel linearly interpolates each channel between the two surrounding rows.
The 3D kernel manually interpolates the eight surrounding entries with the
`.cube` red-fastest layout. Both preserve alpha and issue one compute dispatch
per tile, so no 3D texture feature or backend-specific sampling behavior is
required.

There is no public precision setting. An internal behavior-preserving storage
optimization must invalidate affected cache entries.

### 5.1 Shared color math

`shaders/color_math.wgsl` contains side-effect-free Rec.2020 luminance,
Rec.2020-to-OKLab, OKLab-to-Rec.2020, OKLab/OKLCh conversion, signed cube-root,
hue-wrap, hue-distance, neutral-chroma handling, and finite-value helpers.
OKLCh hue evaluation uses an explicit chroma branch, so exact neutral pixels
never call `atan2(0, 0)`. Grading kernels concatenate this source fragment
before their node entry point; there is no runtime shader framework or dynamic
include system.

The fragment carries the marker `calotype-color-math-v2`. That exact version is
part of `SHADER_MANIFEST` and therefore every Image, Mask, Source, and Output
cache key. Editing the shared conversion constants or helpers without advancing
the fragment and manifest versions is a cache-correctness bug. Three-way grade,
selective color, color-range masks, tone-zone, RGB-curve, global OKLCh, and
eight-band OKLCh nodes all share the applicable conversion functions.

### 5.2 Analysis reductions

Inspection uses the same graph planner and WGSL node pipeline but stops at the
requested Image or Mask node. It does not require an Output node and never reads
back an image-sized RGBA frame.

For an Image node, the selected execution texture is reduced by `scope.wgsl`
into one storage buffer containing:

- Three channel histograms.
- One luminance histogram.
- Waveform and vectorscope bins.
- Per-channel low and high clipping counters.

Output-node analysis invokes the same output kernel into one transient
`Rgba8Unorm` analysis texture, then reads normalized stored levels in the scope
and patch reductions. This is intentionally the same pipeline and storage
conversion used by rendering, including NaN and infinity handling, so a
same-build analysis cannot drift at quantization boundaries. The encoded
analysis texture is not copied back to Rust. Image-node analysis uses shared
non-finite detection to reject NaN or infinity with `AnalysisError`.
`patch_stats.wgsl` uses the same execution texture to accumulate normalized
patch count, min, max, and sum. `mask_analysis.wgsl` performs the equivalent
coverage reduction for `R32Float` masks.

Storage atomics are `uint32`, while Python receives `uint64` counters so sums do
not overflow during array construction. Analysis rejects execution images above
the `uint32` pixel-count limit before dispatch. Bin counts and buffer sizes are
validated in Rust against fixed API limits and the selected adapter's maximum
storage-buffer binding size. On the normal finite Image/Output path, one scope
pixel contributes at most nine atomic increments; Image analysis adds one
non-finite detection atomic on its error path.

For identical execution pixels, integer scope counters and histogram-derived
percentiles are exact across backends. Normal grading outputs in the conformance
fixture are byte-identical across the tested Metal and Vulkan builds. The
quantization-boundary fixture can store adjacent `u8` levels because upstream
`f32` evaluation and fused operations are backend-dependent; each build's
analysis must match its own actual frame, and integer scopes are not required to
match when their execution pixels differ. Patch and mask workgroups reduce local
`f32` sums, write one small partial record per 64x64 tile, and Rust combines the
partials in `f64` before division. Patches are dispatched sequentially, so
partial memory is bounded by one patch rather than growing with patch count and
never requires reading back the full frame. It still grows linearly with the
number of 64x64 workgroups, and therefore with execution-image area.
Backend-dependent local addition order remains why cross-platform conformance
treats scalar summaries as tolerance-bounded.

Only the counters and patch summaries are read back. Full image pixels never
cross the analysis boundary. Output analysis has one `Rgba8Unorm` temporary
texture at execution-image size but no frame-sized mapping or copy. Dispatch
counts and workgroup size derive from the validated output-bin count, so shaders
always write inside allocated storage.

## 6. Render plan

A render request is compiled into a plan:

```text
validated graph
  -> definition and execution resolution
  -> source resampling for previews
  -> cache lookup
  -> pass lowering
  -> resource allocation
  -> command encoding
  -> queue submission
  -> completion
  -> statistics/readback
  -> encoding
```

Graph definition resolution and render execution resolution are separate. A
graph records source and node dimensions; a render request may choose a smaller
execution size from `long_edge`. For a decoded source, the engine first applies a
GPU area-average box filter in scene-linear RGBA to produce the execution-sized
source, then evaluates the reachable graph at that size. Procedural test-pattern
sources are generated directly at execution size. The final output pass only
applies the display transform and encoding; it never performs a preview resize.

The area-average policy weights each source pixel by the exact overlap between
its unit footprint and the destination pixel footprint, including fractional
edge coverage. It preserves mean value and avoids the point-sampling aliasing of
the removed final-image bilinear shrink.

Render diagnostics report the graph definition dimensions, execution dimensions,
and selected policy: `none`, `area-average`, `procedural`, or `mixed` when both
decoded and procedural sources are reachable.

The plan may reuse:

- Decoded source textures.
- Intermediate node outputs.
- Masks.
- Content-addressed LUT buffers.
- Final preview transforms.

Typed mask resources are single-channel `R32Float` textures. Mask inversion is
folded into its consumer rather than materialized as a separate texture, and an
exposure blended over its own input can lower to one masked-exposure pass.
These lowerings preserve the graph's clamp, inversion, alpha, and mix semantics.
Brush-mask stroke metadata and points are uploaded as compact read-only storage
buffers; WGSL evaluates their ordered coverage without a CPU mask texture.

LUT resources use the graph's registered content identity. Their descriptors,
format version, declared color space, dimensions, and domain are part of graph
serialization and recursive node/cache hashes. The table payload itself remains
out of graph JSON and is supplied through an explicit binding on load.

`blur_mask` lowers to two `R32Float` compute passes, horizontal then vertical.
The normalized Gaussian weights live in a read-only storage buffer, and the
shader clamps out-of-image samples to the nearest edge. Inversion of the blur
input is fused into the final vertical pass, avoiding an extra mask texture.
The graph node declares a pixel halo of `ceil(3 * sigma_pixels)` on every side.
The renderer evaluates the upstream mask over that expanded tile-local source
region and clamps sampling to the global execution bounds, not to the local
texture. Nested blur and mask-combination branches accumulate their halos, and
each intermediate image or mask texture is allocated only at the tile extent it
needs.

### 6.1 Spatial image filters and imported masks

`spatial.gaussian_blur` uses the same horizontal/vertical pass structure for
`Rgba32Float` image data. It reads an upstream tile expanded by the declared
`ceil(3 * sigma_pixels)` halo, clamps sampling against the global execution
bounds, preserves the central pixel alpha, and writes exactly the requested
output region. The horizontal intermediate is included in working-set
accounting.

`spatial.local_contrast` reuses that Gaussian intermediate and a second
pointwise pass. The second pass compares Rec.2020 luminance with the blurred
luminance and scales the original RGB by a luminance ratio. It does not clamp
negative values or highlights above one, and it never modifies alpha.

`spatial.edge_aware_denoise` is a single bilateral compute pass over the
declared halo. Spatial weights use shorter-edge-relative sigma; range weights
use Rec.2020 luminance difference with fixed sigma `0.1`. Non-finite neighbours
are ignored, non-finite centers pass through, and the final result mixes by the
documented amount. No spatial node bypasses the shared `HaloSemantics::Pixels`
scheduler or introduces a second tile planner.

Imported raster masks are uploaded as `R32Float` tiles from a CPU-owned,
content-addressed resource. Their source upload is limited to the tile's source
window. When a preview is smaller than the mask's definition dimensions, an
area-average mask resample produces execution-sized coverage; it uses explicit
texture loads and no hardware filtering sampler. Graph JSON contains only the
mask descriptor and never the payload.

### 6.2 Geometry and node-local execution

Geometry does not change the single render scheduler into a second pipeline.
Each image and mask node has definition dimensions and a coordinate frame, and
executes at the same scale as the root output:

```text
node_execution_width  = round(node_definition_width  * root_execution_width
                              / root_definition_width)
node_execution_height = round(node_definition_height * root_execution_height
                              / root_definition_height)
```

The root `long_edge` still selects preview execution dimensions. A source feeding
a crop therefore keeps enough resolution for the cropped region instead of being
pre-resized to the final frame. A tile request is recursively mapped through the
geometry graph; upstream nodes allocate only the transformed source window plus
the bilinear tap allowance.

`geometry.crop`, `geometry.rotate`, and `geometry.scale` share one manual
bilinear `Rgba32Float` geometry kernel. `mask.transform` uses the equivalent
`R32Float` kernel. The destination pixel center is converted through definition
geometry, the inverse affine transform, and source execution geometry. There is
no hardware filtering sampler or platform branch.

Crop and scale clamp source sampling to the edge. Expanded rotation returns
transparent RGBA outside the source rectangle. Non-finite bilinear taps select
the nearest integer tap, preserving the documented deterministic fallback.
Straight alpha is interpolated directly; RGB is never clamped to `0..1`.

Contiguous geometry nodes are collapsed into one affine sample while lowering
the image path. A pointwise, grading, mask, or composite node terminates the
chain. Mask transforms compose the same affine path, and graph validation
rejects implicit frame changes.

The working-set planner records required textures per node instead of assuming
every intermediate has root execution dimensions. It includes transformed
source windows, decoded-source uploads, raster-mask uploads, and multi-pass
filter intermediates before choosing full-frame or tiled execution. No geometry
node bypasses cache keys, memory accounting, or adapter texture/dispatch limits.

Resource aliasing and buffer/texture reuse are allowed only when lifetimes are
proven disjoint.

## 7. Tiling and memory

The engine must not assume every image fits in one GPU texture.

The scheduler selects full-frame or tiled rendering from:

- Adapter maximum texture dimension.
- Image dimensions.
- Intermediate count.
- Graph dependencies.
- Configured memory budget.
- Readback requirements.

Tiling is a scheduling decision. Tiled and full-frame rendering must produce
equivalent results within the documented tolerance, including filter halos and
mask overlaps.

The default tile size is 1024 pixels per axis, reduced for the adapter limits,
dispatch limits, graph halo, decoded-source mapping, and memory budget. Tiles
cover the execution rectangle without overlap at the output. Spatial nodes
declare halo requirements, which the planner adds recursively through their
inputs. Every output pixel is written exactly once and the encoded result is
stitched in CPU memory.

Synthetic sources generate only the requested global-coordinate tile. Decoded
sources upload only the source rectangle that contributes to a tile and apply
the area-average downsample into that tile, so no full-resolution source texture
is created for an oversized or memory-constrained image. Image, mask, source,
and encoded-output GPU resources carry a tile-local origin plus the global
canvas size; per-pixel shaders operate locally while geometric, downsample, and
filter shaders map back to global coordinates.

Inspection uses the same planner. Scope histograms, waveform bins, vectorscope
bins, clipping counters, patch summaries, and mask coverage summaries are
reduced per tile and aggregated with global coordinates. Analysis never stitches
a full-frame GPU image or returns full-frame pixels to Python.

## 8. CPU/GPU boundaries

CPU work:

- File probing.
- RAW decompression and metadata parsing.
- Demosaicing unless a decoder or future node provides a GPU path.
- Profile/LUT file parsing.
- JPEG/PNG/TIFF encoding.
- Filesystem access.

GPU work:

- Creative grading.
- Curves and LUT application.
- Color-space transforms.
- LUT interpolation.
- Masks and compositing.
- Spatial filters and detail operations.
- Statistics and scope generation where practical.

Only bounded analysis reductions and encoded output cross back to the CPU.

## 9. Shader organization

Shaders are authored in WGSL.

Guidelines:

- One shared shader library for all platforms.
- Node shaders receive explicit uniform/parameter blocks.
- Color-space assumptions are encoded in shader interfaces, not inferred.
- Boundary handling is explicit for spatial operations.
- No platform-conditional shader code.
- Shader source and node ABI are versioned together.

Backend-specific workarounds, if ever required, must be capability-detected and
documented. They may not create different graded results.

## 10. Caching on the GPU

The engine has one process-local, content-addressed LRU cache for GPU resources.
It stores decoded source textures, Image node results, Mask node results, and
encoded Output textures. The default budget is 1 GiB and is configurable through
the Python engine constructor.

Image and Mask keys combine the recursive B03 node hash with the typed resource
kind, execution dimensions, full-frame/tiled mode, tile dimensions, canvas,
tile region, cache schema, and shader manifest version. Decoded-source keys use
the same source identity and region contract but omit execution dimensions, so
a full-frame source texture remains reusable across preview scales. The source
identity contains the file content hash, decoder name/version, detected format,
and camera-profile identity.
The cache schema and shader manifest constants are part of the engine build; a
WGSL interface or resource-layout change must bump them so old process-local
entries cannot be reused under new behavior.

LUT storage buffers have a separate engine-local content cache. They are not
texture-cache entries and are currently retained for the engine lifetime; graph
and output caches still include the full LUT identity, so changing or rebinding
a LUT cannot reuse stale image results.

Entries are charged by their logical texture payload bytes. Driver row padding,
tiling, allocator overhead, staging buffers, and transient uncached textures are
outside the cache budget. Insertion evicts the least recently used unpinned
entries until the budget is satisfied. Every entry used by an active render is
pinned until that render context is dropped, so no active input, intermediate,
mask, or output can be evicted underneath it. A resource larger than the entire
budget is rendered normally but not retained. If a successful eviction set
cannot make room, the insertion leaves the existing cache unchanged.

At native source size, the decoded Source entry owns the texture and no duplicate
Image entry is charged for it. A downsampled preview is a distinct
execution-sized Image entry. Repeating an unchanged render hits the encoded
Output entry and avoids graph allocation and execution, although final readback
and Python result construction still occur.

A cache miss executes the same f32 Rust/wgpu/WGSL path as a cache hit.
`Engine.render(..., cache=False)` bypasses lookup and insertion without selecting
another precision or color path. It exists for diagnosis and equivalence tests.

Render diagnostics report hits, misses, evictions, current used bytes, configured
budget, and whether caching was bypassed. These counters describe the current
render request. Changing only a leaf node reuses unaffected upstream and sibling
branches while recomputing that node and its downstream output.

## 11. Performance targets

These are goals for a warm cache on a representative mid-range GPU. They are not
promises for every device or graph.

| Operation | Target |
| --- | --- |
| 2K-long-edge preview, common grading graph | under 100 ms |
| Single-node parameter change with cached upstream nodes | under 50 ms |
| 1024-point freehand brush at 2048x1365 | under 50 ms |
| 24 MP export, excluding file encode | under 3 seconds |
| Repeated preview with no graph change | effectively instantaneous |
| Full-resolution CPU/GPU copy | eliminated from normal path |

Benchmarks record:

- Adapter and backend.
- Image dimensions.
- Graph shape.
- Cold and warm timings.
- Peak GPU/CPU memory.
- Readback and encode time.

The freehand brush benchmark uses one 1024-point stroke on a 2048x1365
execution image, excludes warmup, and reports the seven-run median with adapter,
backend, graph shape, dimensions, and cache diagnostics. Segment bucket
indexing is enabled only after this measured scenario; the unindexed path
remains the correctness fallback if the bounded index would exceed one million
tile-segment records.

Performance work must preserve color behavior and cross-platform equivalence.

The versioned `performance-scenarios-v1` benchmark measures four graph-level
scenarios on one synthetic source: a 2K-long-edge preview, a repeated preview
with no graph change, a single leaf parameter change, and a tiled export on a
bounded-memory engine. It reports seven-run medians, the tiled execution mode,
and adapter/backend/driver identity. Decode and file encode are host-codec
boundaries outside the GPU graph and are not claimed as GPU execution;
readback is included in every rendered frame timing and has no separate GPU
stage.

## 12. Device loss and errors

The engine distinguishes:

- No adapter.
- Adapter does not satisfy required capabilities.
- Shader compilation failure.
- Out-of-memory.
- Device lost.
- Validation error caused by an engine bug.
- Unsupported output format or readback.

The Python SDK maps missing required adapter features to `CapabilityError`.
`ImageTooLargeError`, a subclass of `CapabilityError`, reports dimensions that
cannot be represented on the host or for which even a 1x1 tile plus its halo
cannot fit the adapter and configured memory budget. Oversized intermediate
extents that can be tiled do not raise.

Device loss invalidates GPU caches. CPU-side source data and serialized graphs
remain valid. Recovery may recreate the device and replay the graph, but only
when the public API explicitly supports it. A requested extent that cannot fit
even a 1x1 tile plus its required halo under the configured budget raises the
typed image-too-large error.

The boundary tests in `crates/calotype-core/src/fuzz.rs` and the render tests
cover this classification deterministically:

- A one-byte memory budget classifies the resulting 1x1-tile failure as
  `ImageTooLargeError`.
- Missing adapter capabilities and storage-buffer limits map to
  `CapabilityError`.
- Device loss remains a `Render` error until the public API adds a recovery
  path; it is validated through error-kind classification rather than by
  forcing a real backend fault.
- Untrusted file probing, graph JSON, ICC, LUT, and raster-mask parsers are
  exercised with deterministic malformed inputs and must return typed errors
  instead of panicking.

## 13. Platform support policy

Primary supported platforms:

- macOS on Apple Silicon and supported Intel hardware.
- Linux on common Vulkan-capable GPUs.

Source portability is not the same as single-binary portability. Wheels are built
per target, and Linux requires an appropriate graphics driver/runtime. That is
packaging and runtime support, not a separate engine implementation.

Additional platforms may be supported if `wgpu` provides the required
capabilities and all conformance tests pass.

## 14. Conformance

The same graph and input must produce equivalent output on every supported
platform within the documented tolerance.

Conformance covers:

- Matrix and transfer transforms.
- Curves and LUT interpolation.
- Output gamut mapping and ordered dither.
- Mask generation and compositing.
- Spatial filtering at tile boundaries.
- Resize and output transforms.
- Crop, rotate, scale, and explicit mask-coordinate transforms.
- Statistics.
- Serialization and cache round trips.

## 15. Validation profiles

Correctness profiles are named separately from performance profiles. A software
adapter establishes API and shader correctness but never supplies latency or
throughput conclusions.

| Profile | Environment | Adapter path | Use |
| --- | --- | --- | --- |
| `macos-m4pro-metal` | macOS 27.2, Apple M4 Pro 16-core GPU, 24 GB, Metal 4 | Metal | Correctness and performance |
| `linux-bookworm-arm64-lavapipe` | Debian 12 arm64 container, Rust 1.89, Mesa 22.3.6 / LLVM 15.0.6, Vulkan loader 1.3.239 | Vulkan software | Correctness only |
| `github-macos-26-metal` | GitHub-hosted `macos-26` runner | Metal | Correctness, performance, and wheel smoke |
| `github-ubuntu-24.04-lavapipe` | GitHub-hosted `ubuntu-24.04` runner in the same container | Vulkan software | Correctness and wheel smoke |

Each conformance artifact records the actual adapter name, driver, backend,
capabilities, render dimensions, and resampling policy. The declared profile is
context; the artifact is the evidence.

The renderer remains capability-driven. Mesa loader variables and software-ICD
selection exist only in the Linux test container. There is no renderer,
shader, graph, or color-management branch for Vulkan or Mesa.
