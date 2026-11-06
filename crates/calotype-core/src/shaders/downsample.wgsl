@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let target_size = vec2<u32>(textureDimensions(destination));
    if (id.x >= target_size.x || id.y >= target_size.y) {
        return;
    }

    let source_size = vec2<f32>(textureDimensions(source));
    let target_size_f = vec2<f32>(target_size);
    let start = vec2<f32>(id.xy) * source_size / target_size_f;
    let end = vec2<f32>(id.xy + vec2<u32>(1u)) * source_size / target_size_f;
    let first = vec2<i32>(floor(start));
    let last = min(vec2<i32>(ceil(end)), vec2<i32>(source_size));

    var sum = vec4<f32>(0.0);
    for (var y = first.y; y < last.y; y += 1) {
        let y_start = max(start.y, f32(y));
        let y_end = min(end.y, f32(y + 1));
        let y_weight = max(0.0, y_end - y_start);
        for (var x = first.x; x < last.x; x += 1) {
            let x_start = max(start.x, f32(x));
            let x_end = min(end.x, f32(x + 1));
            let weight = max(0.0, x_end - x_start) * y_weight;
            sum += textureLoad(source, vec2<i32>(x, y), 0) * weight;
        }
    }

    let area = max(0.0, end.x - start.x) * max(0.0, end.y - start.y);
    textureStore(destination, vec2<i32>(id.xy), sum / area);
}
