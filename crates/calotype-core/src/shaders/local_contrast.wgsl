struct LocalContrastParams {
    amount: f32,
    _padding_0: f32,
    _padding_1: f32,
    _padding_2: f32,
    source_origin: vec2<u32>,
    blurred_origin: vec2<u32>,
    destination_origin: vec2<u32>,
    _padding_3: vec2<u32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var blurred: texture_2d<f32>;
@group(0) @binding(2) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var<uniform> params: LocalContrastParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = id.xy + params.destination_origin;
    let source_pixel = textureLoad(
        source,
        vec2<i32>(coordinate) - vec2<i32>(params.source_origin),
        0,
    );
    let blurred_pixel = textureLoad(
        blurred,
        vec2<i32>(coordinate) - vec2<i32>(params.blurred_origin),
        0,
    );
    if (!all_finite(source_pixel.rgb) || !all_finite(blurred_pixel.rgb)) {
        textureStore(destination, vec2<i32>(id.xy), source_pixel);
        return;
    }

    let luminance = dot(REC2020_LUMA, source_pixel.rgb);
    let blurred_luminance = dot(REC2020_LUMA, blurred_pixel.rgb);
    if (!is_finite_scalar(luminance) || luminance <= 0.0) {
        textureStore(destination, vec2<i32>(id.xy), source_pixel);
        return;
    }

    let adjusted_luminance = luminance + params.amount * (luminance - blurred_luminance);
    if (!is_finite_scalar(adjusted_luminance)) {
        textureStore(destination, vec2<i32>(id.xy), source_pixel);
        return;
    }
    let rgb = source_pixel.rgb * (adjusted_luminance / luminance);
    if (!all_finite(rgb)) {
        textureStore(destination, vec2<i32>(id.xy), source_pixel);
        return;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, source_pixel.a));
}
