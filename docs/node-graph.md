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

## 11. Serialization

A serialized graph is a data document, not executable Python.

Illustrative shape:

```json
{
  "schema": 1,
  "nodes": [
    {
      "id": "n0",
      "type": "source.image",
      "version": 1,
      "params": {"source_hash": "sha256:..."}
    },
    {
      "id": "n1",
      "type": "tone.exposure",
      "version": 1,
      "params": {"ev": 0.3}
    }
  ],
  "edges": [
    {
      "from": ["n0", "image"],
      "to": ["n1", "image"]
    }
  ],
  "outputs": {
    "main": {"node": "n1", "port": "image", "color_space": "srgb"}
  }
}
```

Requirements:

- Stable type identifiers and implementation versions.
- Explicit graph schema version.
- No Python pointers, callbacks, or module paths.
- Deterministic field ordering for hashing and diffs.
- Source references include a content hash.
- Unknown node types fail with a useful error rather than being ignored.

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
