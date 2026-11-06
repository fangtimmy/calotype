struct MaskResampleParams {
    source_origin: vec2<u32>,
    source_size: vec2<u32>,
    destination_origin: vec2<u32>,
    destination_size: vec2<u32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> params: MaskResampleParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let destination_coordinate = id.xy + params.destination_origin;
    let source_x0 =
        f32(destination_coordinate.x) * f32(params.source_size.x)
        / f32(params.destination_size.x);
    let source_y0 =
        f32(destination_coordinate.y) * f32(params.source_size.y)
        / f32(params.destination_size.y);
    let source_x1 =
        f32(destination_coordinate.x + 1u) * f32(params.source_size.x)
        / f32(params.destination_size.x);
    let source_y1 =
        f32(destination_coordinate.y + 1u) * f32(params.source_size.y)
        / f32(params.destination_size.y);
    let start_x = u32(floor(source_x0));
    let start_y = u32(floor(source_y0));
    let end_x = min(
        params.source_size.x,
        max(start_x + 1u, u32(ceil(source_x1))),
    );
    let end_y = min(
        params.source_size.y,
        max(start_y + 1u, u32(ceil(source_y1))),
    );

    var coverage = 0.0;
    var total_area = 0.0;
    for (var y = start_y; y < end_y; y += 1u) {
        let overlap_y = max(
            0.0,
            min(source_y1, f32(y + 1u)) - max(source_y0, f32(y)),
        );
        for (var x = start_x; x < end_x; x += 1u) {
            let overlap_x = max(
                0.0,
                min(source_x1, f32(x + 1u)) - max(source_x0, f32(x)),
            );
            let area = overlap_x * overlap_y;
            let sample = textureLoad(
                source,
                vec2<i32>(i32(x) - i32(params.source_origin.x), i32(y) - i32(params.source_origin.y)),
                0,
            );
            coverage += clamp(sample.r, 0.0, 1.0) * area;
            total_area += area;
        }
    }

    let result = select(0.0, coverage / total_area, total_area > 0.0);
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(clamp(result, 0.0, 1.0), 0.0, 0.0, 0.0));
}
