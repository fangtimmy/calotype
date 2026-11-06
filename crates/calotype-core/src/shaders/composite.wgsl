struct CompositeParams {
    mode: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
}

struct OpacityParams {
    opacity: f32,
    _padding0: f32,
    _padding1: f32,
    _padding2: f32,
}

@group(0) @binding(0) var base: texture_2d<f32>;
@group(0) @binding(1) var top: texture_2d<f32>;
@group(0) @binding(2) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var<uniform> params: CompositeParams;
@group(0) @binding(4) var<uniform> opacity: OpacityParams;

fn blend_color(base: vec3<f32>, top: vec3<f32>, mode: u32) -> vec3<f32> {
    if (mode == 1u) {
        return base * top;
    }
    if (mode == 2u) {
        return base + top - base * top;
    }
    if (mode == 3u) {
        let low = 2.0 * base * top;
        let high = 1.0 - 2.0 * (1.0 - base) * (1.0 - top);
        return select(high, low, base < vec3<f32>(0.5));
    }
    if (mode == 4u) {
        return min(base, top);
    }
    if (mode == 5u) {
        return max(base, top);
    }
    if (mode == 6u) {
        return base + top;
    }
    if (mode == 7u) {
        return abs(base - top);
    }
    return top;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let coordinate = vec2<i32>(id.xy);
    let base_pixel = textureLoad(base, coordinate, 0);
    let top_pixel = textureLoad(top, coordinate, 0);
    let base_alpha = clamp(base_pixel.a, 0.0, 1.0);
    let top_alpha = clamp(top_pixel.a, 0.0, 1.0) * opacity.opacity;
    let blended = blend_color(base_pixel.rgb, top_pixel.rgb, params.mode);
    let out_alpha = top_alpha + base_alpha * (1.0 - top_alpha);
    if (out_alpha <= 1e-20) {
        textureStore(destination, coordinate, vec4<f32>(0.0));
        return;
    }
    let out_rgb = (
        (1.0 - top_alpha) * base_alpha * base_pixel.rgb
        + top_alpha * ((1.0 - base_alpha) * top_pixel.rgb + base_alpha * blended)
    ) / out_alpha;
    textureStore(destination, coordinate, vec4<f32>(out_rgb, out_alpha));
}
