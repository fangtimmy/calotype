struct OutputParams {
    target_width: u32,
    target_height: u32,
    _padding0: u32,
    _padding1: u32,
    matrix_0: vec4<f32>,
    matrix_1: vec4<f32>,
    matrix_2: vec4<f32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: OutputParams;

fn load_clamped(coordinate: vec2<i32>, size: vec2<i32>) -> vec4<f32> {
    let maximum = size - vec2<i32>(1);
    return textureLoad(source, clamp(coordinate, vec2<i32>(0), maximum), 0);
}

fn sample_bilinear(uv: vec2<f32>, size: vec2<i32>) -> vec4<f32> {
    let position = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(position));
    let fraction = fract(position);

    let top_left = load_clamped(base, size);
    let top_right = load_clamped(base + vec2<i32>(1, 0), size);
    let bottom_left = load_clamped(base + vec2<i32>(0, 1), size);
    let bottom_right = load_clamped(base + vec2<i32>(1, 1), size);

    let top = mix(top_left, top_right, fraction.x);
    let bottom = mix(bottom_left, bottom_right, fraction.x);
    return mix(top, bottom, fraction.y);
}

fn srgb_encode(value: f32) -> f32 {
    let clamped = clamp(value, 0.0, 1.0);
    if (clamped <= 0.0031308) {
        return 12.92 * clamped;
    }
    return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.target_width || id.y >= params.target_height) {
        return;
    }

    let source_size = vec2<i32>(textureDimensions(source));
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5))
        / vec2<f32>(f32(params.target_width), f32(params.target_height));
    let source_pixel = sample_bilinear(uv, source_size);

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
