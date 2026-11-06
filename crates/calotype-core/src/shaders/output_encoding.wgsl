fn finite(value: f32) -> f32 {
    if (value != value) {
        return 0.0;
    }
    return value;
}

fn srgb_encode(value: f32) -> f32 {
    let clamped = clamp(value, 0.0, 1.0);
    if (clamped <= 0.0031308) {
        return 12.92 * clamped;
    }
    return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

fn output_encode(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if (bits == 0x7f800000u) {
            return 1.0;
        }
        return 0.0;
    }
    return srgb_encode(value);
}

fn non_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u;
}
