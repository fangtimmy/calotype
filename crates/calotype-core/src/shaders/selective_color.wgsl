struct SelectiveColorParams {
    to_lms_0: vec4<f32>,
    to_lms_1: vec4<f32>,
    to_lms_2: vec4<f32>,
    oklab_to_lms_0: vec4<f32>,
    oklab_to_lms_1: vec4<f32>,
    oklab_to_lms_2: vec4<f32>,
    lms_to_rec2020_0: vec4<f32>,
    lms_to_rec2020_1: vec4<f32>,
    lms_to_rec2020_2: vec4<f32>,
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

const OKLAB_TO_LMS_ROOT_0: vec3<f32> = vec3<f32>(1.0, 0.3963377774, 0.2158037573);
const OKLAB_TO_LMS_ROOT_1: vec3<f32> = vec3<f32>(1.0, -0.1055613458, -0.0638541728);
const OKLAB_TO_LMS_ROOT_2: vec3<f32> = vec3<f32>(1.0, -0.0894841775, -1.2914855480);
const LMS_ROOT_TO_OKLAB_0: vec3<f32> = vec3<f32>(0.2104542553, 0.7936177850, -0.0040720468);
const LMS_ROOT_TO_OKLAB_1: vec3<f32> = vec3<f32>(1.9779984951, -2.4285922050, 0.4505937099);
const LMS_ROOT_TO_OKLAB_2: vec3<f32> = vec3<f32>(0.0259040371, 0.7827717662, -0.8086757660);

fn signed_cube_root(value: f32) -> f32 {
    return sign(value) * pow(abs(value), 1.0 / 3.0);
}

fn rec2020_to_oklab(rgb: vec3<f32>) -> vec3<f32> {
    let lms = vec3<f32>(
        dot(params.to_lms_0.xyz, rgb),
        dot(params.to_lms_1.xyz, rgb),
        dot(params.to_lms_2.xyz, rgb),
    );
    let lms_root = vec3<f32>(
        signed_cube_root(lms.x),
        signed_cube_root(lms.y),
        signed_cube_root(lms.z),
    );
    return vec3<f32>(
        dot(LMS_ROOT_TO_OKLAB_0, lms_root),
        dot(LMS_ROOT_TO_OKLAB_1, lms_root),
        dot(LMS_ROOT_TO_OKLAB_2, lms_root),
    );
}

fn oklab_to_rec2020(lab: vec3<f32>) -> vec3<f32> {
    let lms_root = vec3<f32>(
        dot(OKLAB_TO_LMS_ROOT_0, lab),
        dot(OKLAB_TO_LMS_ROOT_1, lab),
        dot(OKLAB_TO_LMS_ROOT_2, lab),
    );
    let lms = lms_root * lms_root * lms_root;
    return vec3<f32>(
        dot(params.lms_to_rec2020_0.xyz, lms),
        dot(params.lms_to_rec2020_1.xyz, lms),
        dot(params.lms_to_rec2020_2.xyz, lms),
    );
}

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
