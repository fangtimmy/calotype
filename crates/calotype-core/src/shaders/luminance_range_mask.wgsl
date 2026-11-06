struct LuminanceRangeMaskParams {
    low_ev: f32,
    high_ev: f32,
    feather_ev: f32,
    _padding: f32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: LuminanceRangeMaskParams;

const REC2020_LUMA: vec3<f32> = vec3<f32>(0.2627, 0.677998, 0.059302);
const MIDDLE_GRAY: f32 = 0.18;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    let luminance = max(dot(REC2020_LUMA, pixel.rgb), 0.0);
    let tone = log2(max(luminance, 1.0e-6) / MIDDLE_GRAY);

    var lower = select(0.0, 1.0, tone >= params.low_ev);
    if (params.feather_ev > 0.0) {
        lower = smoothstep(params.low_ev - params.feather_ev, params.low_ev, tone);
    }

    var upper = select(0.0, 1.0, tone <= params.high_ev);
    if (params.feather_ev > 0.0) {
        upper = 1.0 - smoothstep(params.high_ev, params.high_ev + params.feather_ev, tone);
    }

    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(lower * upper, 0.0, 0.0, 1.0));
}
