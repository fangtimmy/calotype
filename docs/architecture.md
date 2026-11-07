# Architecture

## 1. System boundary

calotype is an embeddable image-grading engine with one public surface: the
Python SDK.

The SDK is not a wrapper around a separate executable. Importing `calotype` loads
a native extension and creates an engine in the current Python process. Images,
graphs, caches, and GPU resources remain inside that process.

```text
user or AI-written Python
             |
             v
       calotype SDK
             |
        PyO3 binding
             |
             v
        Rust engine
   +--------+---------+---------+
   |                  |         |
 rawler and          image     color
 encoded input        graph
   |                  |         |
   +--------+---------+---------+
            |
          wgpu
            |
  Metal / Vulkan / other backend
```

No network service, editing daemon, command interpreter, or second process is
required for normal operation.

## 2. Layers and ownership

### 2.1 Python SDK

Responsibilities:

- Present ergonomic, typed Python objects and functions.
- Validate user-facing argument shapes at the Python/native boundary.
- Convert paths and small metadata values.
- Provide type stubs and examples for AI-assisted programming.
- Translate native failures into stable Python exception types.

The Python SDK does not own pixel buffers. Its image and node objects are handles
into native state. Returning a NumPy array is an explicit diagnostic operation,
not the primary image transport.

### 2.2 Native binding

The PyO3 layer is intentionally thin:

- Map Python calls to Rust operations.
- Hold native resource owners for Python lifetimes.
- Release the GIL during decode, render, encode, and other long-running work.
- Convert native errors without embedding policy in the binding.

The binding must not contain grading behavior or platform-specific renderer
selection.

### 2.3 Rust engine

The engine is the source of truth for:

- Format detection and decoder selection.
- Camera metadata normalization.
- Node graph validation and compilation.
- Color transform selection.
- Render scheduling and cache invalidation.
- GPU resource and memory budgets.
- Deterministic serialization of graphs and results.

The engine is independent of Python. Binding-specific concerns stay outside it.

### 2.4 GPU layer

The GPU layer owns:

- Adapter capability discovery.
- Texture and buffer allocation.
- Shader compilation.
- Compute-pass execution.
- Readback for previews, statistics, and final encoding.

The GPU layer does not know whether an image came from a RAW file, a TIFF, or a
synthetic test buffer. It receives normalized resources from the engine.

## 3. Runtime object model

The minimum public runtime model is:

| Object | Responsibility |
| --- | --- |
| `Engine` | Owns the adapter, device, decoder registry, profile store, and render caches |
| `Image` or `Photo` | Owns one immutable decoded source and its metadata |
| `Graph` | Owns nodes, edges, coordinate frames, and registered content-addressed LUT and raster-mask resources; can serialize and restore its definition |
| `Node` | A typed handle to one graph operation and its ports |
| `RenderResult` | Owns rendered image data, statistics, and output metadata |
| `ProfileStore` | Internal future boundary for resolving camera and ICC profiles by stable identifiers |

Concrete naming may change before 1.0. The ownership relationships must not.

An `Engine` is explicit. The SDK should not hide a process-global GPU device
behind a convenience function. A module-level convenience context may exist
later, but the explicit object remains the canonical API.

## 4. Lifecycle

```text
create Engine
  -> select adapter and initialize device
  -> open source image
  -> decode and normalize metadata
  -> build or load graph
  -> validate graph
  -> compile graphics plan
  -> reuse cached nodes where possible
  -> execute GPU work
  -> compute statistics
  -> encode preview or export
  -> release engine
```

Resources are scoped:

- Engine-owned resources live until the engine is closed.
- Image-owned resources live while any node or result references the image.
- Graph-owned definitions are cheap and serializable.
- Cached GPU intermediates follow a configurable memory budget.
- `RenderResult` owns any CPU-side output needed for its documented lifetime.

## 5. Data movement

The default path keeps pixels on the GPU:

```text
file bytes
  -> CPU decoder
  -> normalized input representation
  -> GPU upload
  -> GPU source resample when preview dimensions are smaller
  -> GPU graph evaluation
  -> GPU preview transform
  -> GPU readback
  -> CPU encoder
  -> output bytes
```

CPU/GPU round trips are only allowed at explicit boundaries:

- Initial upload.
- Final preview/export readback.
- Small statistics or scope readback.
- Operations that are documented as CPU-only because a robust GPU
  implementation is not available yet.

Python must not receive a full-resolution pixel array in the normal editing
path. That would make the Python SDK a second image transport and undermine the
GPU design.

## 6. Decoder boundary

Input formats are handled through a decoder boundary rather than branching in
the graph or renderer.

A decoder reports:

- Format and decoder version.
- Native image or mosaic representation.
- Dimensions, active area, orientation, and cropping metadata.
- Bit depth and channel interpretation.
- Per-channel black and white levels.
- CFA or channel layout when applicable.
- As-shot white balance and camera color metadata.
- Lens metadata when available.
- Embedded profile and preview capabilities.

The engine normalizes those values before the graph sees an image. No camera
model or extension-specific branch appears in node implementations.

Supporting a new format should add a decoder, not modify the graph compiler.
Supporting a new camera profile should add profile data, not modify the SDK.

## 7. Graph compilation

There is no central fixed grading pipeline. A graph is validated and compiled:

1. Verify node identities, parameter types, and port types.
2. Detect cycles and reject invalid connections.
3. Resolve the requested output and prune dead branches.
4. Determine required color transforms and output precision.
5. Separate graph definition dimensions from requested execution dimensions,
   choosing source resampling and a full-frame or tile schedule.
   Geometry nodes create explicit upright coordinate frames while preserving
   node-local definition dimensions through that schedule.
6. Query caches using node and dependency hashes.
7. Emit GPU passes for missing work.
8. Reuse or evict intermediates according to the memory budget.

Compilation is deterministic for the same graph, image metadata, engine version,
and profile versions.

## 8. Caching

There are three cache levels:

| Level | Key | Typical use |
| --- | --- | --- |
| Decoded-source cache | Content hash, decoder, format, profile identity | Reusing a full source texture across render scales |
| Graph-node cache | Recursive node hash, typed resource, execution dimensions, engine versions | Iterative editing and branched graphs |
| Encoded-output cache | Output node hash, color space, execution dimensions, engine versions | Repeated preview or export requests |

Caches are implementation details and never required for correctness. Disabling
all caches must produce the same output, only slower.

The current cache is process-local and contains GPU textures only. It is bounded
by an engine memory budget, evicts least-recently-used unpinned resources, and
pins every resource used by an active render. Image, Mask, and encoded Output
resources are distinct typed entries. A decoded source is keyed independently of
render scale; a preview resample is a separate execution-sized Image entry.

Cache entries include engine, shader-manifest, schema, node implementation, and
source decoder/profile versions where relevant. A cache hit from an incompatible
implementation is a correctness bug. Bypassing the cache selects exactly the
same numeric path and must produce identical output.

## 9. Concurrency

The first public contract is synchronous:

```python
result = engine.render(output, long_edge=2048)
```

Internally, GPU setup is asynchronous. The Python call blocks while releasing the
GIL until the result is ready.

The initial engine may serialize work on one device queue. Batch code should be
able to submit independent graphs without reopening the source or rebuilding the
device. Parallel submission may improve throughput later; it must not change
graph semantics.

Graph definitions are immutable once rendered. Mutating a rendered graph creates
a new revision rather than changing results already in flight.

## 10. Error model

Errors are grouped by stable, user-actionable categories:

- Invalid input path or unreadable file.
- Unsupported or ambiguous file format.
- Decoder failure or missing camera profile.
- Invalid graph structure.
- Invalid node parameter or incompatible port type.
- Invalid inspection target type (`TypeError`).
- Invalid inspection bins, scope dimensions, or patch geometry (`AnalysisError`).
- Unsupported color transform.
- GPU adapter unavailable or required capability missing.
- Out-of-memory or image too large for the current scheduling limit.
- Encoding failure.

Errors include the failing object and the available alternatives where possible.
They do not silently downgrade to a hidden CPU engine or a different image
interpretation.

The Python binding maps missing required adapter features to `CapabilityError`.
An image or dispatch extent beyond the current device limit maps to
`ImageTooLargeError`, which subclasses `CapabilityError`. Invalid analysis
parameters and options map to `AnalysisError`, which subclasses `ValueError`.
Invalid target types map to `TypeError`.

## 11. Dependency direction

```text
Python SDK
    depends on native binding
native binding
    depends on Rust engine
Rust engine
    depends on decoders, color data, graph compiler
GPU layer
    depends on wgpu and shader sources
```

Lower layers never import or call upward into Python. Platform names do not
appear in engine or node code.

The initial implementation stack is deliberately small:

| Layer | Choice |
| --- | --- |
| Python orchestration | Python SDK managed with `uv` |
| Native binding | PyO3, packaged with `maturin` |
| Engine | Rust 1.89 minimum, Rust 2024 edition |
| RAW input | rawler `0.8.0`, pinned exactly |
| Encoded input | `image` 0.25.10 for JPEG/PNG/TIFF; `tiff` 0.11.3 for TIFF metadata including the ICC tag |
| Color | Built-in transforms; supported ICC profiles parsed with moxcms |
| GPU | `wgpu` and shared WGSL |

OpenColorIO, LittleCMS, a second RAW decoder, and C++ native dependencies are
not part of the initial stack. They are added only when a concrete supported
input requires them and the additional packaging and semantic complexity is
accepted in a new decision record.

## 12. Extensibility rules

Safe extension points:

- New input decoders.
- New camera, ICC, and LUT profile data.
- New node types that obey the typed-port contract.
- New output encoders.
- New color transforms with explicit metadata.
- New GPUs supported by the same graphics abstraction.

Unsafe extension points:

- Camera-specific parameters leaking into generic nodes.
- Per-platform shader variants selected by operating system.
- A hidden default pipeline that users cannot inspect or replace.
- Python callbacks executed per pixel.
- Graph nodes with non-deterministic outputs or hidden global state.

The engine should be general first. Optimizations for a particular GPU, codec,
or image class must remain capability-detected and behaviorally equivalent.

## 13. Versioning

The following are independently versioned:

- Python API compatibility.
- Graph serialization schema.
- Node behavior.
- Decoder implementations.
- Camera/profile data packs.
- Shader ABI and rendered output format.

A serialized graph records the graph schema version and the engine version that
created it. Reproducing an old result may require the corresponding profile and
decoder data, not only the graph JSON.
