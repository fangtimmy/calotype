struct ColorRangeMaskParams {
    hue_center_degrees: f32,
    hue_range_degrees: f32,
    hue_feather_degrees: f32,
    low_ev: f32,
    high_ev: f32,
    feather_ev: f32,
    chroma_min: f32,
    chroma_max: f32,
    chroma_feather: f32,
    _padding0: f32,
    _padding1: f32,
    _padding2: f32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> params: ColorRangeMaskParams;

fn range_weight(value: f32, minimum: f32, maximum: f32, feather: f32) -> f32 {
    var lower = select(0.0, 1.0, value >= minimum);
    if (feather > 0.0) {
        lower = smoothstep(minimum - feather, minimum, value);
    }

    var upper = select(0.0, 1.0, value <= maximum);
    if (feather > 0.0) {
        upper = 1.0 - smoothstep(maximum, maximum + feather, value);
    }

    return lower * upper;
}

fn hue_weight(hue_degrees: f32, chroma: f32) -> f32 {
    let delta = hue_distance_degrees(hue_degrees, params.hue_center_degrees);

    let full_width = params.hue_range_degrees * 0.5;
    var selection = 1.0;
    if (delta > full_width) {
        if (params.hue_feather_degrees <= 0.0) {
            selection = 0.0;
        } else {
            let transition = (delta - full_width) / params.hue_feather_degrees;
            selection = 1.0 - smoothstep(0.0, 1.0, transition);
        }
    }

    return selection * smoothstep(0.002, 0.01, chroma);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    let lab = rec2020_to_oklab(pixel.rgb);
    let chroma = length(lab.yz);
    let hue_degrees = oklab_to_oklch(lab).z;

    let luminance = max(dot(REC2020_LUMA, pixel.rgb), 0.0);
    let tone = log2(max(luminance, 1.0e-6) / MIDDLE_GRAY);
    let weight = hue_weight(hue_degrees, chroma)
        * range_weight(chroma, params.chroma_min, params.chroma_max, params.chroma_feather)
        * range_weight(tone, params.low_ev, params.high_ev, params.feather_ev);

    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(weight, 0.0, 0.0, 0.0));
}
