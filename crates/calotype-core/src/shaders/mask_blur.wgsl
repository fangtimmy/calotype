struct MaskBlurParams {
    radius: u32,
    invert_mask: u32,
    step: vec2<i32>,
    tile_origin: vec2<u32>,
    tile_size: vec2<u32>,
    source_min: vec2<i32>,
    source_max: vec2<i32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> params: MaskBlurParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.tile_size.x || id.y >= params.tile_size.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy + params.tile_origin);
    var weight = textureLoad(source, coordinate, 0).r * weights[0];
    for (var offset = 1u; offset <= params.radius; offset += 1u) {
        let delta = params.step * i32(offset);
        let before = clamp(coordinate - delta, params.source_min, params.source_max);
        let after = clamp(coordinate + delta, params.source_min, params.source_max);
        weight += (
            textureLoad(source, before, 0).r + textureLoad(source, after, 0).r
        ) * weights[offset];
    }

    if (params.invert_mask != 0u) {
        weight = 1.0 - weight;
    }
    textureStore(destination, coordinate, vec4<f32>(clamp(weight, 0.0, 1.0), 0.0, 0.0, 0.0));
}
