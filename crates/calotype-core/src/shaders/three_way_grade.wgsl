struct ThreeWayGradeParams {
    shadows_hue_degrees: f32,
    shadows_strength: f32,
    midtones_hue_degrees: f32,
    midtones_strength: f32,
    highlights_hue_degrees: f32,
    highlights_strength: f32,
    _padding0: f32,
    _padding1: f32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: ThreeWayGradeParams;

const MAX_CHROMA_OFFSET: f32 = 0.1;

fn wheel_offset(hue_degrees: f32, strength: f32) -> vec2<f32> {
    let hue = radians(hue_degrees);
    return vec2<f32>(cos(hue), sin(hue)) * (strength * MAX_CHROMA_OFFSET);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    if (
        params.shadows_strength == 0.0
        && params.midtones_strength == 0.0
        && params.highlights_strength == 0.0
    ) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let luminance = dot(REC2020_LUMA, pixel.rgb);
    if (luminance <= 0.0) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let tone = log2(luminance / MIDDLE_GRAY);
    let shadows_weight = 1.0 - smoothstep(-2.0, 0.0, tone);
    let highlights_weight = smoothstep(0.0, 2.0, tone);
    let midtones_weight = 1.0 - shadows_weight - highlights_weight;

    let offset =
        wheel_offset(params.shadows_hue_degrees, params.shadows_strength) * shadows_weight
        + wheel_offset(params.midtones_hue_degrees, params.midtones_strength) * midtones_weight
        + wheel_offset(params.highlights_hue_degrees, params.highlights_strength)
            * highlights_weight;

    let lab = rec2020_to_oklab(pixel.rgb);
    let adjusted = vec3<f32>(lab.x, lab.yz + offset);
    let rgb = oklab_to_rec2020(adjusted);
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
