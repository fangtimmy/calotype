# Typed Image Graph

## 1. Purpose

The image graph is the central editing model. It must support global grading,
local masks, LUTs, compositing, additional outputs, and future operations without
encoding a preferred order in the engine.

The graph is a directed acyclic graph, not a list of fixed stages.

```text
source A ──> exposure ────────────────┐
                                      ├─> blend ──> output
source A ──> mask generator ──> grade ─┘

source A ──> detail ──> inspection output
```

## 2. Core entities

### 2.1 Node

A node has:

- Stable node ID.
- Registered node type and implementation version.
- Immutable parameter values.
- Typed input ports.
- Typed output ports.
- Optional display label and metadata for tooling.

A node is a logical operation. It may lower to one shader pass, several passes, a
CPU operation, or a lookup. The public graph must not assume one node equals one
GPU dispatch.

### 2.2 Port

Ports are typed. Initial port types are:

| Type | Meaning |
| --- | --- |
| `Image` | Two-dimensional color image with color-space metadata |
| `Mask` | Single-channel coverage values |
| `Lut` | One-dimensional or three-dimensional lookup data |
| `Scalar` | Small numeric value or curve parameter |
| `Output` | A renderable graph endpoint |

An image port carries:

- Width and height.
- Alpha/premultiplication convention.
- Color space identifier.
- Transfer function.
- Reference white when relevant.
- Data range and clipping policy.

An edge is valid only when its source and destination port types are compatible.
Color space compatibility is explicit, not inferred from file names or node
names.

### 2.3 Graph

A graph owns nodes, edges, and named outputs. It supports:

- Multiple source images.
- Branches reused by several outputs.
- Multiple output nodes.
- Disconnected nodes that remain available for later inspection.

The graph definition is independent of render resolution and GPU resources.

### 2.4 Output

An output node defines an encoding target, not a creative grading stage.

It chooses:

- Input node and output port.
- Display or archival color transform.
- Output color space.
- Optional metadata and bit-depth policy.

Changing an output target must not mutate upstream grades.

## 3. No fixed arrangement

The engine must not contain code equivalent to:

```text
white balance -> exposure -> contrast -> HSL -> clarity -> sharpen
```

Those operations exist as nodes, but their order, presence, and connections are
entirely user-defined. A preset is a graph, not a fixed pipeline plus parameter
values.

Convenience functions may create several nodes at once, but the resulting graph
must be inspectable and editable like any other graph. There are no hidden,
undeletable stages.

## 4. Node taxonomy

Taxonomy helps discovery; it does not impose order.

- **Source:** file image, generated image, solid color, test pattern.
- **Color transform:** matrix, transfer function, camera profile, LUT, white
  balance.
- **Tone:** exposure, curve, contrast, black/white point, tone mapping.
- **Color adjustment:** HSL/OKLCH bands, selective color, grading, saturation.
- **Spatial filter:** blur, sharpen, clarity, texture, noise reduction, edge
  extraction.
- **Mask generator:** geometric shapes, ranges, qualifiers, imported masks,
  semantic masks when an optional provider is installed.
- **Composite:** blend, mask application, opacity, blend mode.
- **Geometry:** crop, rotation, scale, lens correction.
- **Utility:** split channels, merge channels, inspect, cache, output.

New nodes must fit the port model rather than creating a private side channel.

## 5. Graph invariants

Every valid graph satisfies:

- It is acyclic.
- Every required input is connected exactly once.
- Every connection has compatible port types.
- Every output declares a supported color transform.
- Every node can be reconstructed from its type, version, and parameters.
- Every node's evaluation is deterministic for the same inputs and versions.
- No node depends on hidden mutable global state.
- Node dependencies are explicit in the graph.

Validation happens at graph boundaries. Once compiled, the engine trusts the
validated typed plan.

## 6. Color-space propagation

Color spaces are properties of image ports, not global process state.

The compiler must be able to answer:

- What color space is on this input?
- Does this node accept that space?
- Does it produce the same or a different space?
- Is an explicit conversion node required?

Automatic conversion is allowed only when it is part of a registered node's
documented contract. The compiler must not silently reinterpret values because
two color spaces happen to use similar arrays.

Mask ports do not carry an RGB color space. They carry explicit range and origin
metadata.

## 7. Resolution and spatial semantics

The graph definition has a fixed resolution for a given source and node layout.
A render request has a separate execution resolution. When `long_edge` requests
a smaller preview, the engine resamples the source once on the GPU before graph
evaluation, then executes reachable image and mask nodes at the preview
resolution. It does not evaluate the graph at full resolution and resize the
finished output.

The preview source policy is an area-average box filter in scene-linear RGBA.
This preserves local mean value and rejects high-frequency content that cannot
be represented at the preview size. Full-resolution rendering remains the
behavioral reference; preview and export must remain visually comparable.

Spatial node parameters should be expressed in resolution-independent units
where possible:

- Blur radius as a fraction of the image's short edge.
- Mask feather as normalized image distance.
- Crop and geometry in normalized coordinates.

A node that cannot be scale-invariant declares a resolution policy. The renderer
uses that metadata when compiling previews. Normalized mask coordinates,
shorter-edge-relative radii and feathers, and EXIF-upright geometry are evaluated
against the execution resolution so they stay aligned with image content at any
preview size.

Every image node also has a coordinate frame. Pointwise nodes preserve their
input frame; geometry nodes create a new frame. All reachable nodes execute at
the same scale as the root output, so a source feeding a crop remains larger
than the cropped preview instead of being resized to the final output before the
crop. Masks bind to a frame, not merely to dimensions.

Output encoding does not resize. The execution resolution is chosen before graph
evaluation and reported in render diagnostics.

## 8. Evaluation

The evaluator processes one requested output:

1. Resolve the output node.
2. Walk upstream dependencies.
3. Validate and topologically sort the reachable subgraph.
4. Prune unreachable nodes.
5. Determine required color transforms and precision.
6. Choose a full-frame or tiled schedule.
7. Query caches for every node.
8. Execute cache misses in dependency order.
9. Retain intermediates according to the memory budget.
10. Apply the output transform and encode or read back.

Multiple outputs may share intermediate nodes. The scheduler uses the DAG rather
than re-evaluating common ancestors.

## 9. Pass lowering and fusion

The logical graph and the GPU pass graph are different layers.

One node may lower to:

- A single compute pass.
- A horizontal and vertical blur pair.
- A lookup table plus a combine pass.
- A CPU metadata operation with no image pass.

The compiler may fuse adjacent per-pixel operations when doing so is
behaviorally identical. Fusion must not cross a boundary that changes sampling,
color space, precision, mask semantics, or cache visibility.

Optimization passes must be deterministic and replaceable without changing the
public graph.

## 10. Caching

A node cache key includes:

- Node type and implementation version.
- Complete normalized parameters.
- Upstream node cache keys.
- Input image content and decoder versions.
- Source color metadata.
- Render scale and resolution policy.
- Relevant profile and LUT versions.
- Engine shader/manifest version.

Cache keys must not include Python object identity, temporary paths, or GPU
adapter identity unless behavior genuinely differs.

Changing a leaf node invalidates only its downstream dependents. Editing a graph
branch must not invalidate an unrelated output branch.

The current GPU cache is process-local and memory-budgeted. It keys decoded
sources without execution dimensions, and keys Image, Mask, and encoded Output
resources with the typed kind, execution dimensions, render schedule, tile
region, shader manifest, and recursive node hash. Sources, common upstream
branches, and sibling branches therefore survive parameter changes outside their
dependency path. Cache bypass executes the same rendering path and only removes
lookup and insertion.

## 11. Serialization

A serialized graph is a data document, not executable Python.

The current schema identifier is `calotype.graph`, with
`schema_version: 1`. Documents use compact, deterministic JSON. Saving the same
graph repeatedly produces identical bytes, and `save -> load -> save` preserves
those bytes.

Shape:

```json
{
  "schema": "calotype.graph",
  "schema_version": 1,
  "nodes": [
    {
      "id": "n0",
      "type": "source.synthetic",
      "version": 1,
      "inputs": [],
      "outputs": [{"name": "image", "kind": "image"}],
      "params": {"height": 1000, "width": 1600}
    },
    {
      "id": "n1",
      "type": "tone.exposure",
      "version": 1,
      "inputs": [
        {"name": "image", "kind": "image", "node": "n0", "port": "image"}
      ],
      "outputs": [{"name": "image", "kind": "image"}],
      "params": {"ev": 0.25}
    },
    {
      "id": "n2",
      "type": "output.display",
      "version": 2,
      "inputs": [
        {"name": "image", "kind": "image", "node": "n1", "port": "image"}
      ],
      "outputs": [{"name": "output", "kind": "output"}],
      "params": {
        "color_space": "srgb",
        "dither": "none",
        "gamut_mapping": "clip",
        "profile": "calotype-builtin-matrix-shaper",
        "profile_version": 1
      }
    }
  ],
  "outputs": [{"name": "main", "node": "n2", "port": "output"}]
}
```

Node and port rules:

- Node IDs are positional and canonical: `n0`, `n1`, ... in dependency order.
  An input must reference an earlier node. Reordering the node array, renaming
  IDs, or inserting a node without assigning canonical positional IDs is
  rejected; the loader does not topologically reorder arbitrary JSON.
- Every node has one stable type identifier and a per-type implementation
  version. Changing one operation to version 2 does not force unrelated node
  types to change versions. A loader accepts only the registered version for
  that exact type and reports an explicit error for any other combination.
- Every input and output carries an explicit `kind`. The implemented kinds are
  `image`, `mask`, `lut`, `scalar`, and `output`.
- Inputs name the destination role (`image`, `base`, `adjusted`, `top`,
  `opacity`, `lut`, `mask`, `left`, or `right`) and the source node port.
- Top-level outputs are named and reference an `output` port. When
  `graph.output(...)` has no explicit name, the engine chooses the first unused
  name from `main`, `output-2`, `output-3`, and so on.
- The node array, input arrays, output arrays, and parameter object keys are
  deterministic. Parameter keys are serialized in lexical order.

The implemented node registry is:

| Type | Inputs | Output |
| --- | --- | --- |
| `source.synthetic` | none | Image |
| `source.photo` | none | Image |
| `value.scalar` | none | Scalar |
| `resource.lut` | none | Lut |
| `tone.exposure` | Image | Image |
| `color.white_balance` | Image | Image |
| `color.saturation` | Image | Image |
| `tone.contrast` | Image | Image |
| `tone.log_curve` | Image | Image |
| `tone.black_white_point` | Image | Image |
| `tone.shadows` | Image | Image |
| `tone.highlights` | Image | Image |
| `tone.whites` | Image | Image |
| `tone.blacks` | Image | Image |
| `tone.rgb_curve` | Image | Image |
| `color.oklch_adjust` | Image | Image |
| `color.hue_bands` | Image | Image |
| `color.black_white_mix` | Image | Image |
| `color.three_way_grade` | Image | Image |
| `color.selective` | Image | Image |
| `spatial.gaussian_blur` | Image | Image |
| `spatial.local_contrast` | Image | Image |
| `spatial.edge_aware_denoise` | Image | Image |
| `geometry.crop` | Image | Image |
| `geometry.rotate` | Image | Image |
| `geometry.scale` | Image | Image |
| `resource.mask` | Image frame | Mask |
| `color.lut_1d` | Image, Lut | Image |
| `color.lut_3d` | Image, Lut | Image |
| `color.convert` | Image | Image |
| `mask.luminance_range` | Image | Mask |
| `mask.linear_gradient` | Image | Mask |
| `mask.radial` | Image | Mask |
| `mask.color_range` | Image | Mask |
| `mask.brush` | Image | Mask |
| `mask.blur` | Mask | Mask |
| `mask.invert` | Mask | Mask |
| `mask.combine` | Mask, Mask | Mask |
| `mask.transform` | Mask, Image target | Mask |
| `composite.blend` | Image, Image, Mask | Image |
| `composite.opacity` | Image, Scalar | Image |
| `composite.blend_mode` | Image, Image, Scalar | Image |
| `output.display` | Image | Output |

All current registry entries are version 1 except `output.display` and
`resource.mask`, whose version 2 adds output gamut/dither policy plus built-in
profile metadata for outputs, and an explicit coordinate-frame image input for
imported masks. Their versions are independent: upgrading one row does not
change or invalidate any other row. A document using a previous version is
rejected rather than migrated implicitly.

The B09 parameter objects are
`{"red": [[x, y], ...], "green": [[x, y], ...], "blue": [[x, y], ...]}`,
`{"hue_shift": f32, "chroma_scale": f32, "lightness_offset": f32}`,
`{"bands": [{"hue_shift": f32, "chroma_scale": f32, "lightness_offset": f32}; 8]}`
and `{"weights": [f32; 3]}`.
Units, ranges, identity, alpha, non-finite input, and out-of-range behavior are
specified in [color.md](color.md).

The B10.1 spatial-filter parameter objects are:

```json
{"sigma": 0.0}
{"amount": 0.0, "sigma": 0.01}
{"amount": 0.0, "sigma": 0.0005}
```

respectively for `spatial.gaussian_blur`, `spatial.local_contrast`, and
`spatial.edge_aware_denoise`. Their frozen contracts are:

- `sigma` is measured in shorter-edge units. It is `0..=0.02` for Gaussian
  blur and local contrast, and `0..=0.001` for edge-aware denoise.
- The Gaussian radius is `ceil(3 * sigma * shorter_edge)` pixels. Sampling
  clamps to the execution-image edge. RGB is filtered independently; the
  central input alpha is copied unchanged. `sigma=0` is bit-identical identity.
- Local contrast first applies the same separable Gaussian to RGB, reads
  Rec.2020 luminance, and computes `L' = L + amount * (L - blur_L)`.
  `amount=0` is identity. For positive finite input luminance, RGB is scaled by
  `L'/L`; zero or negative luminance and non-finite pixels pass through.
  Neither negative RGB nor values above one are clipped.
- Edge-aware denoise is a bounded bilateral filter. Its spatial radius is
  `ceil(3 * sigma * shorter_edge)`, its range term compares Rec.2020 luminance
  against the centre with a fixed sigma of `0.1`, and its output is
  `mix(center, bilateral, amount)`. `amount=0` is identity. Non-finite samples
  are ignored; a non-finite centre or an unusable filter sum passes through.
- All three nodes preserve straight alpha, clamp only out-of-image sampling,
  declare their halo through the shared scheduler, and are full-frame/tiled
  equivalent. They never add a fixed pipeline stage.

`resource.mask` is a content-addressed raster Mask resource. Its descriptor
contains the semantic SHA-256 id, format version, decoded format, decoder
identity, dimensions, EXIF orientation, and whether coverage came from
grayscale or alpha. The payload is not stored in graph JSON. Loading requires
an explicit `RasterMask` binding; missing, duplicate, incompatible, and
dimension-mismatched bindings are errors. Grayscale samples and alpha coverage
are normalized to `0..1`; RGB-only images are rejected rather than silently
converted to luminance. Imported masks are orientation-normalized at ingestion
and never receive an ICC/color transform. The resource node's Image input
records the coordinate frame in which the mask is defined.

The B10.3 geometry parameter objects are:

```json
{"x": 0.1, "y": 0.2, "width": 0.6, "height": 0.5}
{"degrees": 12.5}
{"width": 2048, "height": 1365}
```

respectively for `geometry.crop`, `geometry.rotate`, and `geometry.scale`.
`mask.transform` has no scalar parameters; its Mask input is the source
coverage and its Image input names the destination coordinate frame.

Geometry rules frozen by [geometry.md](geometry.md):

- Upright frames use a top-left origin, x right, y down, and pixel boundaries
  `[0, width] x [0, height]`.
- Crop coordinates are finite normalized values inside the input frame and
  snap to round-half-up pixel boundaries. The full rectangle is identity.
- Rotation degrees are finite in `-180..=180`, clockwise in the y-down frame.
  The output expands to the rotated bounding box; outside pixels are
  transparent. Zero degrees is identity.
- Scale takes positive integer output dimensions and maps the full input frame
  to the full output frame. Equal dimensions are identity.
- Image geometry interpolates straight RGBA bilinearly in scene-linear space.
  Crop/scale clamp at the edge; expanded rotation is transparent outside.
  Negative RGB and highlights above one are not clamped.
- A mask crossing geometry requires `mask.transform`. It composes the exact
  source-to-target affine path and samples coverage once. Reverse, unrelated,
  and implicit frame changes are rejected.
- Blends, composites, and mask combinations require matching frame identities.
  Equal dimensions alone are insufficient.
- Contiguous geometry nodes are composed into one affine sample. A pointwise or
  grading node between them ends that fused geometry run.

Source nodes persist a content and decoder identity, never a path or process
identity:

```json
{
  "content_hash": "sha256:ab97c503...",
  "decoder": "rawler",
  "decoder_version": "0.8.0",
  "format": "ARW",
  "profile": {
    "kind": "rawler-camera-matrix",
    "camera_make": "Sony",
    "camera_model": "ILCE-7CM2"
  }
}
```

The content hash is SHA-256 over the exact bytes supplied to the decoder.
Loading requires an explicitly supplied `Photo` whose complete source identity
matches. A missing hash, duplicate matching identity, or incompatible
decoder/profile identity is an error. The loader never guesses based on paths,
file names, or Image IDs.

LUT resources follow the same rule. Their `resource.lut` node stores a
`sha256:` content ID plus format version `1`, declared color space, dimension,
size, and domain. `Graph.from_json`/`load` require exactly one matching `Lut`
binding; the table payload is never embedded in graph JSON. `color.lut_1d` and
`color.lut_3d` reference the content ID and require an image branch already in
that declared color space. Explicit `color.convert` nodes perform primaries and
transfer conversion, including encoded sRGB and Display P3. Color-conversion,
compositing, opacity, and output nodes serialize built-in profile name/version
metadata so a profile implementation change participates in node and cache
hashes.

Unknown schemas, schema versions, node types, node versions, fields, parameter
fields, or port kinds fail explicitly. The Python binding raises `GraphError`,
which subclasses `ValueError`.

Node type and implementation version are a pair. A future implementation may
register `tone.contrast` version 2 while `tone.exposure` remains version 1; an
unknown pair is never interpreted using another type's parameters.

The Rust API also exposes canonical graph bytes, a `sha256:` graph hash, and a
recursive `sha256:` node hash. Node hashes include node type/version,
parameters, typed ports, and upstream hashes, but exclude append-only node IDs
and output names. B05 uses these interfaces as cache-key inputs.

## 12. Extensibility

The first version should ship a small set of well-tested built-in nodes. The DAG
should be fully general, but the node registry should not become an unlimited
plugin platform before the data model is stable.

Future extension options include:

- Additional built-in nodes.
- Profile and LUT data packs.
- Optional provider packages for semantic masks.
- A constrained custom-shader node once shader language, resource limits, and
  security policy are defined.

Python callbacks must never execute per pixel. Arbitrary Python callbacks would
move image work back to the CPU, make caching unsafe, and break GPU portability.

## 13. Testing requirements

Every node requires:

- A parameter schema and validation tests.
- Known-input/output tests on synthetic images.
- Color-space and precision tests where applicable.
- Preview/full-resolution behavior tests for spatial operations.
- Serialization round-trip tests.
- Cache invalidation tests.
- GPU/reference comparison within a documented tolerance.

The graph itself requires:

- Cycle rejection.
- Port type mismatch rejection.
- Shared-branch correctness.
- Dead-branch pruning.
- Multi-output correctness.
- Deterministic serialization.
- Cross-platform rendering equivalence.
