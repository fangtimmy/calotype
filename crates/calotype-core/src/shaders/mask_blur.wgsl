struct MaskBlurParams {
    radius: u32,
    invert_mask: u32,
    step: vec2<i32>,
    source_origin: vec2<u32>,
    destination_origin: vec2<u32>,
    destination_size: vec2<u32>,
    canvas_size: vec2<u32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> params: MaskBlurParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.destination_size.x || id.y >= params.destination_size.y) {
        return;
    }

    let coordinate = id.xy + params.destination_origin;
    let maximum = params.canvas_size - vec2<u32>(1u);
    let local = vec2<i32>(coordinate) - vec2<i32>(params.source_origin);
    var weight = textureLoad(source, local, 0).r * weights[0];
    for (var offset = 1u; offset <= params.radius; offset += 1u) {
        let delta = params.step * i32(offset);
        let before = clamp(
            vec2<i32>(coordinate) - delta,
            vec2<i32>(0),
            vec2<i32>(maximum),
        );
        let after = clamp(
            vec2<i32>(coordinate) + delta,
            vec2<i32>(0),
            vec2<i32>(maximum),
        );
        weight += (
            textureLoad(source, before - vec2<i32>(params.source_origin), 0).r
            + textureLoad(source, after - vec2<i32>(params.source_origin), 0).r
        ) * weights[offset];
    }

    if (params.invert_mask != 0u) {
        weight = 1.0 - weight;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(clamp(weight, 0.0, 1.0), 0.0, 0.0, 0.0));
}
