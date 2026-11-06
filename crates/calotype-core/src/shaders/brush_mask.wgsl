struct BrushMaskParams {
    stroke_count: u32,
    min_dimension: f32,
    origin: vec2<u32>,
    canvas_size: vec2<u32>,
    _padding_0: u32,
    _padding_1: u32,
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

@group(0) @binding(0) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(1) var<uniform> params: BrushMaskParams;
@group(0) @binding(2) var<storage, read> strokes: array<BrushStrokeData>;
@group(0) @binding(3) var<storage, read> points: array<vec2<f32>>;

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

    for (var stroke_index = 0u; stroke_index < params.stroke_count; stroke_index += 1u) {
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
