struct SelectiveColorParams {
    hue_center_degrees: f32,
    hue_range_degrees: f32,
    feather_degrees: f32,
    hue_shift_degrees: f32,
    saturation_shift: f32,
    lightness_shift: f32,
    _padding0: f32,
    _padding1: f32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var destination: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: SelectiveColorParams;

fn hue_selection_weight(hue_degrees: f32, chroma: f32) -> f32 {
    var delta = abs(hue_degrees - params.hue_center_degrees);
    delta = min(delta, 360.0 - delta);

    let full_width = params.hue_range_degrees * 0.5;
    var hue_weight = 1.0;
    if (delta > full_width) {
        if (params.feather_degrees <= 0.0) {
            hue_weight = 0.0;
        } else {
            let transition = (delta - full_width) / params.feather_degrees;
            hue_weight = 1.0 - smoothstep(0.0, 1.0, transition);
        }
    }

    return hue_weight * smoothstep(0.002, 0.01, chroma);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(destination);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }

    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
    if (
        params.hue_shift_degrees == 0.0
        && params.saturation_shift == 0.0
        && params.lightness_shift == 0.0
    ) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let lab = rec2020_to_oklab(pixel.rgb);
    let chroma = length(lab.yz);
    var hue_degrees = degrees(atan2(lab.z, lab.y));
    if (hue_degrees < 0.0) {
        hue_degrees += 360.0;
    }

    let weight = hue_selection_weight(hue_degrees, chroma);
    if (weight <= 0.0) {
        textureStore(destination, vec2<i32>(id.xy), pixel);
        return;
    }

    let adjusted_hue = hue_degrees + params.hue_shift_degrees * weight;
    let adjusted_chroma = chroma * max(
        0.0,
        1.0 + params.saturation_shift * 0.01 * weight,
    );
    let adjusted_lightness = lab.x + params.lightness_shift * 0.01 * weight;
    let adjusted_lab = vec3<f32>(
        adjusted_lightness,
        adjusted_chroma * cos(radians(adjusted_hue)),
        adjusted_chroma * sin(radians(adjusted_hue)),
    );
    let rgb = oklab_to_rec2020(adjusted_lab);
    textureStore(destination, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
