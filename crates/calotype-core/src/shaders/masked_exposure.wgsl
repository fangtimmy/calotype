struct MaskedExposureParams {
    ev: f32,
    invert_mask: u32,
    _padding_0: u32,
    _padding_1: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var mask: texture_2d<f32>;
@group(0) @binding(2) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var<uniform> params: MaskedExposureParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let base = textureLoad(source, coordinate, 0);
    var weight = clamp(textureLoad(mask, coordinate, 0).r, 0.0, 1.0);
    if (params.invert_mask != 0u) {
        weight = 1.0 - weight;
    }

    let adjusted = vec4<f32>(base.rgb * exp2(params.ev), base.a);
    textureStore(destination, coordinate, mix(base, adjusted, weight));
}
