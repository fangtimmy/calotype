// calotype-color-math-v2
// Shared, pure Rec.2020 <-> OKLab/OKLCh conversion helpers.

const REC2020_LUMA: vec3<f32> = vec3<f32>(0.2627, 0.677998, 0.059302);
const MIDDLE_GRAY: f32 = 0.18;
const MAX_F32: f32 = 3.402823466e+38;
const NEUTRAL_CHROMA: f32 = 1.0e-7;

const REC2020_TO_LMS_0: vec3<f32> = vec3<f32>(0.61668837, 0.36015910, 0.02304343);
const REC2020_TO_LMS_1: vec3<f32> = vec3<f32>(0.26514001, 0.63585645, 0.09903050);
const REC2020_TO_LMS_2: vec3<f32> = vec3<f32>(0.10015059, 0.20400450, 0.69632471);

const OKLAB_TO_LMS_ROOT_0: vec3<f32> = vec3<f32>(1.0, 0.39633778, 0.21580375);
const OKLAB_TO_LMS_ROOT_1: vec3<f32> = vec3<f32>(1.0, -0.10556134, -0.06385417);
const OKLAB_TO_LMS_ROOT_2: vec3<f32> = vec3<f32>(1.0, -0.08948418, -1.29148553);
const LMS_ROOT_TO_OKLAB_0: vec3<f32> = vec3<f32>(0.21045426, 0.79361780, -0.00407205);
const LMS_ROOT_TO_OKLAB_1: vec3<f32> = vec3<f32>(1.97799850, -2.42859220, 0.45059370);
const LMS_ROOT_TO_OKLAB_2: vec3<f32> = vec3<f32>(0.02590404, 0.78277177, -0.80867577);

const LMS_TO_REC2020_0: vec3<f32> = vec3<f32>(2.14014045, -1.24635617, 0.10643180);
const LMS_TO_REC2020_1: vec3<f32> = vec3<f32>(-0.88483189, 2.16317284, -0.27836226);
const LMS_TO_REC2020_2: vec3<f32> = vec3<f32>(-0.04857881, -0.45449156, 1.50235649);

fn is_finite_scalar(value: f32) -> bool {
    return value == value && abs(value) <= MAX_F32;
}

fn all_finite(rgb: vec3<f32>) -> bool {
    return is_finite_scalar(rgb.x)
        && is_finite_scalar(rgb.y)
        && is_finite_scalar(rgb.z);
}

fn signed_cube_root(value: f32) -> f32 {
    return sign(value) * pow(abs(value), 1.0 / 3.0);
}

fn rec2020_to_oklab(rgb: vec3<f32>) -> vec3<f32> {
    let lms = vec3<f32>(
        dot(REC2020_TO_LMS_0, rgb),
        dot(REC2020_TO_LMS_1, rgb),
        dot(REC2020_TO_LMS_2, rgb),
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
        dot(LMS_TO_REC2020_0, lms),
        dot(LMS_TO_REC2020_1, lms),
        dot(LMS_TO_REC2020_2, lms),
    );
}

fn wrap_hue_degrees(hue: f32) -> f32 {
    return hue - 360.0 * floor(hue / 360.0);
}

fn oklab_to_oklch(lab: vec3<f32>) -> vec3<f32> {
    let chroma = length(lab.yz);
    var hue = 0.0;
    // Keep exact neutrals away from backend-dependent atan2(0, 0).
    if (chroma > NEUTRAL_CHROMA) {
        hue = wrap_hue_degrees(degrees(atan2(lab.z, lab.y)));
    }
    return vec3<f32>(lab.x, chroma, hue);
}

fn oklch_to_oklab(lch: vec3<f32>) -> vec3<f32> {
    let radians_hue = radians(lch.z);
    return vec3<f32>(lch.x, lch.y * cos(radians_hue), lch.y * sin(radians_hue));
}

fn hue_distance_degrees(left: f32, right: f32) -> f32 {
    let delta = abs(wrap_hue_degrees(left) - wrap_hue_degrees(right));
    return min(delta, 360.0 - delta);
}
