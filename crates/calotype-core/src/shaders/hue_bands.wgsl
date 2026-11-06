struct HueBandParams {
    hue_shift: f32,
    chroma_scale: f32,
    lightness_offset: f32,
    _padding: f32,
}

struct HueBandsParams {
    bands: array<HueBandParams, 8>,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: HueBandsParams;

const PI: f32 = 3.141592653589793;
const BAND_COUNT: u32 = 8u;
const CENTER_SPACING: f32 = 45.0;

fn band_weight(hue: f32, center: f32) -> f32 {
    let distance = hue_distance_degrees(hue, center);
    if (distance >= CENTER_SPACING) {
        return 0.0;
    }
    return 0.5 + 0.5 * cos(PI * distance / CENTER_SPACING);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    if (!all_finite(pixel.rgb)) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let lch = oklab_to_oklch(rec2020_to_oklab(pixel.rgb));
    if (lch.y <= NEUTRAL_CHROMA) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    var hue_shift = 0.0;
    var chroma_scale = 0.0;
    var lightness_offset = 0.0;
    var total_weight = 0.0;
    for (var index = 0u; index < BAND_COUNT; index += 1u) {
        let band = params.bands[index];
        let weight = band_weight(lch.z, f32(index) * CENTER_SPACING);
        hue_shift += band.hue_shift * weight;
        chroma_scale += band.chroma_scale * weight;
        lightness_offset += band.lightness_offset * weight;
        total_weight += weight;
    }
    if (total_weight <= 0.0) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let adjusted = vec3<f32>(
        lch.x + lightness_offset / total_weight,
        lch.y * chroma_scale / total_weight,
        wrap_hue_degrees(lch.z + hue_shift / total_weight),
    );
    let rgb = oklab_to_rec2020(oklch_to_oklab(adjusted));
    if (!all_finite(rgb)) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
