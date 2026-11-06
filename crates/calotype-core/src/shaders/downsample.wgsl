struct DownsampleParams {
    source_origin: vec2<u32>,
    source_size: vec2<u32>,
    target_origin: vec2<u32>,
    target_size: vec2<u32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: DownsampleParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let local_target_size = vec2<u32>(textureDimensions(destination));
    if (id.x >= local_target_size.x || id.y >= local_target_size.y) {
        return;
    }

    let target_coordinate = id.xy + params.target_origin;
    let source_size = vec2<f32>(params.source_size);
    let target_size_f = vec2<f32>(params.target_size);
    let requested_start = vec2<f32>(target_coordinate) * source_size / target_size_f;
    let requested_end =
        vec2<f32>(target_coordinate + vec2<u32>(1u)) * source_size / target_size_f;
    let local_origin = vec2<i32>(params.source_origin);
    let local_end = local_origin + vec2<i32>(textureDimensions(source));
    let start = clamp(
        requested_start,
        vec2<f32>(local_origin),
        vec2<f32>(local_end),
    );
    let end = clamp(requested_end, vec2<f32>(local_origin), vec2<f32>(local_end));
    let first = clamp(vec2<i32>(floor(start)), local_origin, local_end);
    let last = clamp(vec2<i32>(ceil(end)), local_origin, local_end);

    var rgb_sum = vec3<f32>(0.0);
    var alpha_sum = 0.0;
    var total_weight = 0.0;
    for (var y = first.y; y < last.y; y += 1) {
        let y_start = max(start.y, f32(y));
        let y_end = min(end.y, f32(y + 1));
        let y_weight = max(0.0, y_end - y_start);
        for (var x = first.x; x < last.x; x += 1) {
            let x_start = max(start.x, f32(x));
            let x_end = min(end.x, f32(x + 1));
            let weight = max(0.0, x_end - x_start) * y_weight;
            let pixel = textureLoad(source, vec2<i32>(x, y) - local_origin, 0);
            rgb_sum += pixel.rgb * pixel.a * weight;
            alpha_sum += pixel.a * weight;
            total_weight += weight;
        }
    }

    if (total_weight > 0.0) {
        let alpha = alpha_sum / total_weight;
        var rgb = vec3<f32>(0.0);
        if (alpha_sum > 0.0) {
            rgb = rgb_sum / alpha_sum;
        }
        textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, alpha));
    } else {
        textureStore(destination, vec2<i32>(id.xy), vec4<f32>(0.0));
    }
}
