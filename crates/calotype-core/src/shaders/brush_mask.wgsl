struct BrushMaskParams {
    stroke_count: u32,
    min_dimension: f32,
    origin: vec2<u32>,
    canvas_size: vec2<u32>,
    tile_size: u32,
    tiles_x: u32,
    use_index: u32,
    _padding: u32,
}

struct BrushStrokeData {
    point_offset: u32,
    point_count: u32,
    radius: f32,
    hardness: f32,
    flow: f32,
    erase: u32,
    bbox_min: vec2<f32>,
    bbox_max: vec2<f32>,
}

struct BrushTileStrokeData {
    stroke_index: u32,
    segment_offset: u32,
    segment_count: u32,
    _padding: u32,
}

struct BrushSegmentData {
    start: vec2<f32>,
    end: vec2<f32>,
}

@group(0) @binding(0) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(1) var<uniform> params: BrushMaskParams;
@group(0) @binding(2) var<storage, read> strokes: array<BrushStrokeData>;
@group(0) @binding(3) var<storage, read> points: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> tile_stroke_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> tile_strokes: array<BrushTileStrokeData>;
@group(0) @binding(6) var<storage, read> segments: array<BrushSegmentData>;

fn segment_distance(point: vec2<f32>, start: vec2<f32>, end: vec2<f32>) -> f32 {
    let segment = end - start;
    let length_squared = dot(segment, segment);
    if (length_squared <= 1.0e-12) {
        return distance(point, start);
    }
    let projection = clamp(dot(point - start, segment) / length_squared, 0.0, 1.0);
    return distance(point, start + segment * projection);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let point = (vec2<f32>(id.xy + params.origin) + vec2<f32>(0.5)) / params.min_dimension;
    var mask = 0.0;

    var tile_entry_start = 0u;
    var tile_entry_end = params.stroke_count;
    if (params.use_index != 0u) {
        let tile_x = min((id.x + params.origin.x) / params.tile_size, params.tiles_x - 1u);
        let tile_y = (id.y + params.origin.y) / params.tile_size;
        let tiles_y =
            (params.canvas_size.y + params.tile_size - 1u) / params.tile_size;
        let tile_index = min(tile_y, tiles_y - 1u) * params.tiles_x + tile_x;
        tile_entry_start = tile_stroke_offsets[tile_index];
        tile_entry_end = tile_stroke_offsets[tile_index + 1u];
    }

    for (var entry_index = tile_entry_start; entry_index < tile_entry_end; entry_index += 1u) {
        var stroke_index = entry_index;
        var segment_start = 0u;
        var segment_count = 0u;
        if (params.use_index != 0u) {
            let entry = tile_strokes[entry_index];
            stroke_index = entry.stroke_index;
            segment_start = entry.segment_offset;
            segment_count = entry.segment_count;
        }
        if (stroke_index >= params.stroke_count) {
            continue;
        }
        let stroke = strokes[stroke_index];
        if (
            point.x < stroke.bbox_min.x
            || point.y < stroke.bbox_min.y
            || point.x > stroke.bbox_max.x
            || point.y > stroke.bbox_max.y
        ) {
            continue;
        }

        var minimum_distance = 1.0e20;
        if (params.use_index != 0u) {
            for (var segment_index = segment_start;
                segment_index < segment_start + segment_count;
                segment_index += 1u
            ) {
                let segment = segments[segment_index];
                minimum_distance = min(
                    minimum_distance,
                    segment_distance(point, segment.start, segment.end),
                );
            }
        } else {
            let first = points[stroke.point_offset];
            if (stroke.point_count == 1u) {
                minimum_distance = distance(point, first);
            } else {
                var previous = first;
                for (var point_index = 1u; point_index < stroke.point_count; point_index += 1u) {
                    let current = points[stroke.point_offset + point_index];
                    minimum_distance = min(
                        minimum_distance,
                        segment_distance(point, previous, current),
                    );
                    previous = current;
                }
            }
        }
        if (minimum_distance >= 1.0e20) {
            continue;
        }
        var coverage: f32;
        if (stroke.hardness >= 1.0) {
            coverage = select(1.0, 0.0, minimum_distance > stroke.radius);
        } else {
            let normalized_distance = minimum_distance / stroke.radius;
            coverage = 1.0 - smoothstep(stroke.hardness, 1.0, normalized_distance);
        }
        let alpha = clamp(coverage * stroke.flow, 0.0, 1.0);

        if (stroke.erase != 0u) {
            mask *= 1.0 - alpha;
        } else {
            mask = alpha + mask * (1.0 - alpha);
        }
    }

    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(mask, 0.0, 0.0, 0.0));
}
