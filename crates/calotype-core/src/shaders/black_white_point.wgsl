struct BlackWhitePointParams {
    black_point: f32,
    white_point: f32,
    _padding0: f32,
    _padding1: f32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: BlackWhitePointParams;

const REC2020_LUMA: vec3<f32> = vec3<f32>(0.2627, 0.677998, 0.059302);

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    if (params.black_point == 0.0 && params.white_point == 1.0) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let luminance = dot(REC2020_LUMA, pixel.rgb);
    if (luminance <= params.black_point) {
        textureStore(destination, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, pixel.a));
        return;
    }

    let adjusted = (luminance - params.black_point) / (params.white_point - params.black_point);
    let rgb = pixel.rgb * (adjusted / luminance);
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
