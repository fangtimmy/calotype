struct ToneZoneParams {
    amount: f32,
    zone: u32,
    _padding: vec2<f32>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: ToneZoneParams;

const PI: f32 = 3.141592653589793;
const ZONE_HALF_WIDTH_EV: f32 = 2.0;
const MAX_ZONE_SHIFT_EV: f32 = 2.0;

fn zone_center_ev(zone: u32) -> f32 {
    switch zone {
        case 0u: { return -3.0; } // blacks
        case 1u: { return -1.0; } // shadows
        case 2u: { return 1.0; } // highlights
        case 3u: { return 3.0; } // whites
        default: { return 0.0; }
    }
}

fn zone_weight(tone_ev: f32, center_ev: f32) -> f32 {
    let distance = abs(tone_ev - center_ev);
    if (distance >= ZONE_HALF_WIDTH_EV) {
        return 0.0;
    }
    return 0.5 + 0.5 * cos(PI * distance / ZONE_HALF_WIDTH_EV);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    if (params.amount == 0.0 || !all_finite(pixel.rgb)) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let luminance = dot(REC2020_LUMA, pixel.rgb);
    if (!is_finite_scalar(luminance) || luminance <= 0.0) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let tone_ev = log2(luminance / MIDDLE_GRAY);
    let weight = zone_weight(tone_ev, zone_center_ev(params.zone));
    if (weight <= 0.0) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let adjusted_luminance =
        luminance * exp2(MAX_ZONE_SHIFT_EV * params.amount * weight);
    if (!is_finite_scalar(adjusted_luminance) || adjusted_luminance <= 0.0) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let rgb = pixel.rgb * (adjusted_luminance / luminance);
    if (!all_finite(rgb)) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
