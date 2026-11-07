# Geometry Contract

## 1. Coordinate frames

Geometry is defined in upright image coordinates with the origin at the
top-left, positive x to the right, and positive y downward. The decoded source
is already EXIF-normalized at ingestion; graph geometry never applies EXIF
orientation again.

An image frame has a definition width and height. Pixel `(x, y)` covers the
half-open rectangle `[x, x + 1) x [y, y + 1)` and its center is
`(x + 0.5, y + 0.5)`.

- Every source starts in the shared normalized source frame.
- A pointwise image node preserves its input frame and dimensions.
- `geometry.crop`, `geometry.rotate`, and `geometry.scale` create a new frame.
- `composite.blend` and `composite.blend_mode` require both image branches to be
  in the same frame.
- A mask generator binds to the frame of its image input. Mask blur, inversion,
  and combination preserve that frame.
- Crossing a geometry boundary with a mask requires an explicit
  `mask.transform` node targeting an image in the destination frame.

Frame identity and pixel dimensions are both validated. Equal dimensions alone
do not authorize implicit mask resampling across geometry.

## 2. Definition and execution geometry

The root image node defines the output definition dimensions. A render request
selects execution dimensions from `long_edge`, preserving aspect ratio and
never upscaling.

Every image and mask node executes at the same normalized scale as the root:
its execution dimensions are derived from its own definition dimensions and
the root execution long edge. This keeps a cropped source larger than the final
preview, so preview execution does not discard content before the crop.

Each GPU image and mask carries a node-local texture extent, a node-local
canvas, and a global execution origin. Tiled rendering requests a root execution
region, transforms that region through geometry as needed, and evaluates
upstream nodes only over the source window required by the transform.

Changing definition or execution geometry changes node hashes and cache keys.
Preview and export use the same node semantics and differ only by execution
scale.

## 3. Shared sampling policy

Crop, rotate, scale, and mask transform use explicit manual bilinear sampling of
scene-linear `Rgba32Float` images or `R32Float` coverage. Hardware filtering
samplers are not required.

Contiguous geometry nodes are composed into one affine transform and sampled
once. A pointwise or grading node between two geometry nodes ends the fused
geometry run, so the renderer never performs hidden image-space fusion across a
nonlinear operation. This avoids cumulative interpolation drift between crop,
rotate, and scale while preserving arbitrary graph ordering.

- A destination pixel center is mapped back into source definition geometry.
- The point is converted to source execution pixel-center coordinates.
- Four neighboring taps are weighted bilinearly.
- Crop and scale clamp out-of-frame taps to the nearest source edge.
- Expanded rotation produces RGBA `(0, 0, 0, 0)` outside the source rectangle;
  destination pixels whose centers map inside use the normal bilinear path.
- Mask transform produces coverage `0` outside and clamps values to `0..=1`
  inside.
- RGB is never clipped to `0..=1`. Interpolating finite negative values or
  highlights above one is allowed.
- Alpha is interpolated as a straight-alpha channel and is not premultiplied.

If any bilinear image tap is non-finite, the nearest integer source tap passes
through instead. This keeps isolated non-finite pixels deterministic without
letting one sample contaminate an entire neighborhood. Geometry parameters
themselves must be finite.

## 4. `geometry.crop`

Version: `1`.

Input: Image. Output: Image.

```json
{"x": 0.1, "y": 0.2, "width": 0.6, "height": 0.5}
```

- `x`, `y`, `width`, and `height` are finite normalized upright-frame values.
- `x >= 0`, `y >= 0`, `width > 0`, `height > 0`.
- `x + width <= 1` and `y + height <= 1`, with `1e-6` float tolerance.
- Pixel bounds snap to definitions with round-half-up:
  `left = round(x * W)`, `right = round((x + width) * W)`, and similarly for
  y. Both resulting dimensions must be positive.
- Output definition dimensions are `right - left` by `bottom - top`.
- The source-to-output affine map is translation by `(-left, -top)` in
  definition pixel-boundary coordinates.
- Sampling clamps at the cropped source bounds.
- The full rectangle `0, 0, 1, 1` is a bit-identical identity and reuses the
  upstream allocation.

## 5. `geometry.rotate`

Version: `1`.

Input: Image. Output: Image.

```json
{"degrees": 12.5}
```

- `degrees` is finite and in `-180..=180`; positive values rotate the image
  clockwise in the upright, y-down coordinate frame.
- The output frame is expanded to contain the rotated image. Its dimensions are
  `ceil(abs(cos) * W + abs(sin) * H - 1e-6)` and
  `ceil(abs(sin) * W + abs(cos) * H - 1e-6)`.
- The input frame center maps to the output frame center.
- Pixels mapping outside the original source rectangle are transparent black
  `(0, 0, 0, 0)`.
- `degrees=0` is a bit-identical identity and reuses the upstream allocation.
- There are no camera, crop-aspect, or platform-specific rotation branches.

## 6. `geometry.scale`

Version: `1`.

Input: Image. Output: Image.

```json
{"width": 2048, "height": 1365}
```

- Target width and height are positive integers and define the output frame
  directly.
- The entire input frame maps onto the entire output frame.
- Sampling clamps at the source edge. Downsampling uses the same bilinear
  geometry policy; it is not a second preview-resampler implementation.
- Equal input and output dimensions are a bit-identical identity and reuse the
  upstream allocation.

## 7. `mask.transform`

Version: `1`.

Inputs: Mask and destination Image. Output: Mask.

The node is created only when the mask's current frame differs from the
destination image frame. The destination image is an explicit typed input and
participates in the node hash.

- The mask frame must be an ancestor of the destination frame through geometry
  nodes.
- The composed source-to-destination affine transform is the exact composition
  of the crop, rotate, and scale nodes on that path.
- A mask already in the destination frame does not need a transform node and is
  returned unchanged by the SDK helper.
- A target image outside the mask frame's descendant geometry path is rejected
  rather than guessed from equal dimensions.
- Coverage outside the transformed source frame is zero. Finite in-frame
  coverage is bilinearly interpolated and clamped to `0..=1`.

Blends and mask combinations reject masks from another frame. Imported raster
masks store the frame of the image used when they are imported.

## 8. Error policy

Invalid normalized rectangles, zero crop dimensions, non-positive scale
dimensions, non-finite parameters, unsupported frame transforms, and frame
mismatches raise graph construction errors before rendering.

Host-address or adapter-dimension failures for otherwise valid dimensions use
the existing render planning and image-too-large errors. Graph geometry never
silently substitutes a different border or sampling policy.
