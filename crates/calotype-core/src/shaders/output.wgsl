struct OutputParams {
    matrix_0: vec4<f32>,
    matrix_1: vec4<f32>,
    matrix_2: vec4<f32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: OutputParams;

fn srgb_encode(value: f32) -> f32 {
    let clamped = clamp(value, 0.0, 1.0);
    if (clamped <= 0.0031308) {
        return 12.92 * clamped;
    }
    return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let source_pixel = textureLoad(source, vec2<i32>(id.xy), 0);

    let linear = vec3<f32>(
        dot(params.matrix_0.xyz, source_pixel.rgb),
        dot(params.matrix_1.xyz, source_pixel.rgb),
        dot(params.matrix_2.xyz, source_pixel.rgb),
    );
    let encoded = vec3<f32>(
        srgb_encode(linear.r),
        srgb_encode(linear.g),
        srgb_encode(linear.b),
    );
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(encoded, source_pixel.a));
}
