struct BlackWhiteMixParams {
    weights: vec4<f32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: BlackWhiteMixParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    if (!all_finite(pixel.rgb)) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let mixed = dot(params.weights.xyz, pixel.rgb);
    if (!is_finite_scalar(mixed)) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(mixed, mixed, mixed, pixel.a));
}
