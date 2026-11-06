struct ColorConvertParams {
    matrix: array<vec4<f32>, 3>,
    decode: u32,
    encode: u32,
    _padding0: u32,
    _padding1: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: ColorConvertParams;

fn srgb_decode(value: f32) -> f32 {
    if (value <= 0.04045) {
        return value / 12.92;
    }
    return pow((value + 0.055) / 1.055, 2.4);
}

fn srgb_encode(value: f32) -> f32 {
    if (value <= 0.0031308) {
        return 12.92 * value;
    }
    return 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let pixel = textureLoad(source, coordinate, 0);
    var rgb = pixel.rgb;
    if (params.decode != 0u) {
        rgb = vec3<f32>(srgb_decode(rgb.r), srgb_decode(rgb.g), srgb_decode(rgb.b));
    }
    rgb = vec3<f32>(
        dot(params.matrix[0].xyz, rgb),
        dot(params.matrix[1].xyz, rgb),
        dot(params.matrix[2].xyz, rgb),
    );
    if (params.encode != 0u) {
        rgb = vec3<f32>(srgb_encode(rgb.r), srgb_encode(rgb.g), srgb_encode(rgb.b));
    }
    textureStore(destination, coordinate, vec4<f32>(rgb, pixel.a));
}
