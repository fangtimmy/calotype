struct MaskBlurParams {
    radius: u32,
    invert_mask: u32,
    step: vec2<i32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> params: MaskBlurParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let maximum = vec2<i32>(dimensions) - vec2<i32>(1);
    var weight = textureLoad(source, coordinate, 0).r * weights[0];
    for (var offset = 1u; offset <= params.radius; offset += 1u) {
        let delta = params.step * i32(offset);
        let before = clamp(coordinate - delta, vec2<i32>(0), maximum);
        let after = clamp(coordinate + delta, vec2<i32>(0), maximum);
        weight += (
            textureLoad(source, before, 0).r + textureLoad(source, after, 0).r
        ) * weights[offset];
    }

    if (params.invert_mask != 0u) {
        weight = 1.0 - weight;
    }
    textureStore(destination, coordinate, vec4<f32>(clamp(weight, 0.0, 1.0), 0.0, 0.0, 0.0));
}
