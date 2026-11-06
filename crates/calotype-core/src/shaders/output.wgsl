struct OutputParams {
    matrix_0: vec4<f32>,
    matrix_1: vec4<f32>,
    matrix_2: vec4<f32>,
    origin: vec2<u32>,
    gamut_mapping: u32,
    dither: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: OutputParams;

fn ordered_threshold(x: u32, y: u32) -> f32 {
    var index = y % 8u;
    let bayer = array<u32, 64>(
        0u, 32u, 8u, 40u, 2u, 34u, 10u, 42u,
        48u, 16u, 56u, 24u, 50u, 18u, 58u, 26u,
        12u, 44u, 4u, 36u, 14u, 46u, 6u, 38u,
        60u, 28u, 52u, 20u, 62u, 30u, 54u, 22u,
        3u, 35u, 11u, 43u, 1u, 33u, 9u, 41u,
        51u, 19u, 59u, 27u, 49u, 17u, 57u, 25u,
        15u, 47u, 7u, 39u, 13u, 45u, 5u, 37u,
        63u, 31u, 55u, 23u, 61u, 29u, 53u, 21u,
    );
    return (f32(bayer[index * 8u + x % 8u]) + 0.5) / 64.0 - 0.5;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let source_pixel = textureLoad(source, vec2<i32>(id.xy), 0);

    var linear = vec3<f32>(
        dot(params.matrix_0.xyz, source_pixel.rgb),
        dot(params.matrix_1.xyz, source_pixel.rgb),
        dot(params.matrix_2.xyz, source_pixel.rgb),
    );
    if (params.gamut_mapping == 1u) {
        linear = max(linear, vec3<f32>(0.0));
        let peak = max(linear.r, max(linear.g, linear.b));
        if (peak > 1.0) {
            linear /= peak;
        }
    }
    var encoded = vec3<f32>(
        output_encode(linear.r),
        output_encode(linear.g),
        output_encode(linear.b),
    );
    if (params.dither == 1u) {
        let offset = ordered_threshold(
            params.origin.x + id.x,
            params.origin.y + id.y,
        ) / 255.0;
        encoded = clamp(encoded + vec3<f32>(offset), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(encoded, source_pixel.a));
}
