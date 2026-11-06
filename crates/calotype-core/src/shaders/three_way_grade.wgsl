struct ThreeWayGradeParams {
    to_lms_0: vec4<f32>,
    to_lms_1: vec4<f32>,
    to_lms_2: vec4<f32>,
    oklab_to_lms_0: vec4<f32>,
    oklab_to_lms_1: vec4<f32>,
    oklab_to_lms_2: vec4<f32>,
    lms_to_rec2020_0: vec4<f32>,
    lms_to_rec2020_1: vec4<f32>,
    lms_to_rec2020_2: vec4<f32>,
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

const OKLAB_TO_LMS_ROOT_0: vec3<f32> = vec3<f32>(1.0, 0.3963377774, 0.2158037573);
const OKLAB_TO_LMS_ROOT_1: vec3<f32> = vec3<f32>(1.0, -0.1055613458, -0.0638541728);
const OKLAB_TO_LMS_ROOT_2: vec3<f32> = vec3<f32>(1.0, -0.0894841775, -1.2914855480);
const LMS_ROOT_TO_OKLAB_0: vec3<f32> = vec3<f32>(0.2104542553, 0.7936177850, -0.0040720468);
const LMS_ROOT_TO_OKLAB_1: vec3<f32> = vec3<f32>(1.9779984951, -2.4285922050, 0.4505937099);
const LMS_ROOT_TO_OKLAB_2: vec3<f32> = vec3<f32>(0.0259040371, 0.7827717662, -0.8086757660);
const REC2020_LUMA: vec3<f32> = vec3<f32>(0.2627, 0.677998, 0.059302);
const MIDDLE_GRAY: f32 = 0.18;
const MAX_CHROMA_OFFSET: f32 = 0.1;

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
