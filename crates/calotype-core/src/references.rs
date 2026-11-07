//! Independent per-node CPU reference evaluators.
//!
//! These pure functions are test and documentation oracles. They intentionally
//! do not build a second CPU DAG renderer: there is no scheduling, mask
//! management, caching, or color management here. The renderer remains the
//! single wgpu/WGSL path.

#![allow(dead_code)]

use crate::color::{
    REC2020_LUMA, oklab_to_rec2020_reference, rec2020_to_oklab_reference, saturation_matrix,
    white_balance_matrix,
};
use crate::{HUE_BAND_COUNT, HueBandSettings, OklchAdjustSettings, ToneZone};

const MIDDLE_GRAY: f32 = 0.18;
const ZONE_HALF_WIDTH_EV: f32 = 2.0;
const MAX_ZONE_SHIFT_EV: f32 = 2.0;
const NEUTRAL_CHROMA: f32 = 1.0e-7;
const PI: f32 = std::f32::consts::PI;

pub(crate) fn exposure(rgb: [f32; 3], ev: f32) -> [f32; 3] {
    let scale = ev.exp2();
    rgb.map(|channel| channel * scale)
}

pub(crate) fn white_balance(rgb: [f32; 3], temperature: f32, tint: f32) -> [f32; 3] {
    apply_matrix(white_balance_matrix(temperature, tint), rgb)
}

pub(crate) fn saturation(rgb: [f32; 3], amount: f32) -> [f32; 3] {
    apply_matrix(saturation_matrix(amount), rgb)
}

pub(crate) fn contrast(rgb: [f32; 3], amount: f32) -> [f32; 3] {
    let luminance = dot3(REC2020_LUMA, rgb);
    if luminance <= 0.0 {
        return rgb;
    }
    let adjusted = (luminance / MIDDLE_GRAY).powf(amount.exp2()) * MIDDLE_GRAY;
    rgb.map(|channel| channel * (adjusted / luminance))
}

pub(crate) fn log_tone_curve(rgb: [f32; 3], points: &[(f32, f32)]) -> [f32; 3] {
    let luminance = dot3(REC2020_LUMA, rgb);
    if luminance <= 0.0 {
        return rgb;
    }
    let input_ev = (luminance / MIDDLE_GRAY).log2();
    let output_ev = evaluate_curve(input_ev, points);
    let adjusted = MIDDLE_GRAY * output_ev.exp2();
    rgb.map(|channel| channel * (adjusted / luminance))
}

pub(crate) fn black_white_point(rgb: [f32; 3], black_point: f32, white_point: f32) -> [f32; 3] {
    if black_point == 0.0 && white_point == 1.0 {
        return rgb;
    }
    let luminance = dot3(REC2020_LUMA, rgb);
    if luminance <= black_point {
        return [0.0, 0.0, 0.0];
    }
    let adjusted = (luminance - black_point) / (white_point - black_point);
    rgb.map(|channel| channel * (adjusted / luminance))
}

pub(crate) fn tone_zone(rgb: [f32; 3], amount: f32, zone: ToneZone) -> [f32; 3] {
    if amount == 0.0 || rgb.iter().any(|channel| !channel.is_finite()) {
        return rgb;
    }
    let luminance = dot3(REC2020_LUMA, rgb);
    if !luminance.is_finite() || luminance <= 0.0 {
        return rgb;
    }
    let tone_ev = (luminance / MIDDLE_GRAY).log2();
    let weight = zone_weight(tone_ev, zone_center_ev(zone));
    if weight <= 0.0 {
        return rgb;
    }
    let adjusted_luminance = luminance * (MAX_ZONE_SHIFT_EV * amount * weight).exp2();
    if !adjusted_luminance.is_finite() || adjusted_luminance <= 0.0 {
        return rgb;
    }
    let scaled = rgb.map(|channel| channel * (adjusted_luminance / luminance));
    if scaled.iter().any(|channel| !channel.is_finite()) {
        return rgb;
    }
    scaled
}

pub(crate) fn rgb_curve(points: &[(f32, f32)], value: f32) -> f64 {
    let points: Vec<(f64, f64)> = points
        .iter()
        .map(|(x, y)| (f64::from(*x), f64::from(*y)))
        .collect();
    let value = f64::from(value);
    let segment = |left: (f64, f64), right: (f64, f64)| {
        left.1 + (value - left.0) * (right.1 - left.1) / (right.0 - left.0)
    };
    if value <= points[0].0 {
        return segment(points[0], points[1]);
    }
    let last = points[points.len() - 1];
    let previous = points[points.len() - 2];
    if value >= last.0 {
        return segment(previous, last);
    }
    for pair in points.windows(2) {
        if value <= pair[1].0 {
            return segment(pair[0], pair[1]);
        }
    }
    last.1
}

pub(crate) fn oklch_adjust(rgb: [f32; 3], settings: OklchAdjustSettings) -> [f32; 3] {
    let lab = rec2020_to_oklab_reference(rgb);
    let chroma = lab[1].hypot(lab[2]);
    let hue = if chroma <= NEUTRAL_CHROMA {
        0.0
    } else {
        (lab[2].atan2(lab[1]).to_degrees() + 360.0).rem_euclid(360.0)
    };
    let adjusted_hue = (hue + settings.hue_shift).rem_euclid(360.0).to_radians();
    let adjusted_chroma = chroma * settings.chroma_scale;
    oklab_to_rec2020_reference([
        lab[0] + settings.lightness_offset,
        adjusted_chroma * adjusted_hue.cos(),
        adjusted_chroma * adjusted_hue.sin(),
    ])
}

pub(crate) fn hue_bands(rgb: [f32; 3], bands: &[HueBandSettings; HUE_BAND_COUNT]) -> [f32; 3] {
    let lab = rec2020_to_oklab_reference(rgb);
    let chroma = lab[1].hypot(lab[2]);
    if chroma <= NEUTRAL_CHROMA {
        return rgb;
    }
    let hue = (lab[2].atan2(lab[1]).to_degrees() + 360.0).rem_euclid(360.0);
    let mut hue_shift = 0.0;
    let mut chroma_scale = 0.0;
    let mut lightness_offset = 0.0;
    let mut total = 0.0;
    for (index, band) in bands.iter().enumerate() {
        let distance = hue_distance(hue, index as f32 * 45.0);
        let weight = if distance >= 45.0 {
            0.0
        } else {
            0.5 + 0.5 * (PI * distance / 45.0).cos()
        };
        hue_shift += band.hue_shift * weight;
        chroma_scale += band.chroma_scale * weight;
        lightness_offset += band.lightness_offset * weight;
        total += weight;
    }
    let hue = (hue + hue_shift / total).to_radians();
    let chroma = chroma * chroma_scale / total;
    oklab_to_rec2020_reference([
        lab[0] + lightness_offset / total,
        chroma * hue.cos(),
        chroma * hue.sin(),
    ])
}

pub(crate) fn black_white_mix(rgb: [f32; 3], weights: [f32; 3]) -> [f32; 3] {
    if rgb.iter().any(|channel| !channel.is_finite()) {
        return rgb;
    }
    let weight_sum = weights.iter().sum::<f32>();
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return rgb;
    }
    let normalized = weights.map(|weight| weight / weight_sum);
    let mixed = dot3(normalized, rgb);
    if !mixed.is_finite() {
        return rgb;
    }
    [mixed, mixed, mixed]
}

/// Fixed composition oracle: exposure followed by contrast.
pub(crate) fn exposure_then_contrast(rgb: [f32; 3], ev: f32, contrast_amount: f32) -> [f32; 3] {
    contrast(exposure(rgb, ev), contrast_amount)
}

/// Fixed composition oracle: white balance followed by saturation.
pub(crate) fn white_balance_then_saturation(
    rgb: [f32; 3],
    temperature: f32,
    tint: f32,
    saturation_amount: f32,
) -> [f32; 3] {
    saturation(white_balance(rgb, temperature, tint), saturation_amount)
}

pub(crate) fn gaussian_weights(sigma_pixels: f32) -> (u32, Vec<f32>) {
    if sigma_pixels == 0.0 {
        return (0, vec![1.0]);
    }
    let radius = (3.0 * sigma_pixels).ceil().max(1.0) as u32;
    let denominator = 2.0 * sigma_pixels * sigma_pixels;
    let mut weights = Vec::with_capacity(radius as usize + 1);
    weights.push(1.0);
    let mut sum = 1.0;
    for offset in 1..=radius {
        let weight = (-((offset * offset) as f32) / denominator).exp();
        sum += 2.0 * weight;
        weights.push(weight);
    }
    for weight in &mut weights {
        *weight /= sum;
    }
    (radius, weights)
}

/// Separable Gaussian reference with edge clamp and non-finite center passthrough.
/// `pixels` is row-major RGBA; alpha is copied from the center, matching the GPU.
pub(crate) fn gaussian_blur(
    pixels: &[[f32; 4]],
    width: u32,
    height: u32,
    sigma: f32,
    shorter_edge: u32,
) -> Vec<[f32; 4]> {
    let sigma_pixels = sigma * shorter_edge as f32;
    let (radius, weights) = gaussian_weights(sigma_pixels);
    if radius == 0 {
        return pixels.to_vec();
    }
    let width = width as i32;
    let height = height as i32;
    let index = |x: i32, y: i32| {
        let x = x.clamp(0, width - 1) as usize;
        let y = y.clamp(0, height - 1) as usize;
        y * width as usize + x
    };
    let horizontal = convolve(pixels, &index, &weights, width, height, true);
    convolve(&horizontal, &index, &weights, width, height, false)
}

fn convolve(
    pixels: &[[f32; 4]],
    index: &impl Fn(i32, i32) -> usize,
    weights: &[f32],
    out_width: i32,
    out_height: i32,
    horizontal: bool,
) -> Vec<[f32; 4]> {
    let mut result = Vec::with_capacity(out_width as usize * out_height as usize);
    for y in 0..out_height {
        for x in 0..out_width {
            let center = pixels[index(x, y)];
            if center[..3].iter().any(|channel| !channel.is_finite()) {
                result.push(center);
                continue;
            }
            let mut rgb = [
                center[0] * weights[0],
                center[1] * weights[0],
                center[2] * weights[0],
            ];
            let mut passthrough = false;
            for (offset, weight) in weights.iter().enumerate().skip(1) {
                let offset = offset as i32;
                let (before, after) = if horizontal {
                    (pixels[index(x - offset, y)], pixels[index(x + offset, y)])
                } else {
                    (pixels[index(x, y - offset)], pixels[index(x, y + offset)])
                };
                if before[..3]
                    .iter()
                    .chain(after[..3].iter())
                    .any(|channel| !channel.is_finite())
                {
                    passthrough = true;
                    break;
                }
                for channel in 0..3 {
                    rgb[channel] += (before[channel] + after[channel]) * weight;
                }
            }
            if passthrough || rgb.iter().any(|channel| !channel.is_finite()) {
                result.push(center);
            } else {
                result.push([rgb[0], rgb[1], rgb[2], center[3]]);
            }
        }
    }
    result
}

fn evaluate_curve(value: f32, points: &[(f32, f32)]) -> f32 {
    let first = points[0];
    if value <= first.0 {
        return first.1;
    }
    let last = points[points.len() - 1];
    for pair in points.windows(2) {
        let (start, end) = (pair[0], pair[1]);
        if value < end.0 {
            let fraction = (value - start.0) / (end.0 - start.0);
            return start.1 + fraction * (end.1 - start.1);
        }
    }
    last.1
}

fn zone_center_ev(zone: ToneZone) -> f32 {
    match zone {
        ToneZone::Blacks => -3.0,
        ToneZone::Shadows => -1.0,
        ToneZone::Highlights => 1.0,
        ToneZone::Whites => 3.0,
    }
}

fn zone_weight(tone_ev: f32, center_ev: f32) -> f32 {
    let distance = (tone_ev - center_ev).abs();
    if distance >= ZONE_HALF_WIDTH_EV {
        0.0
    } else {
        0.5 + 0.5 * (PI * distance / ZONE_HALF_WIDTH_EV).cos()
    }
}

fn hue_distance(left: f32, right: f32) -> f32 {
    let delta = (left.rem_euclid(360.0) - right.rem_euclid(360.0)).abs();
    delta.min(360.0 - delta)
}

fn apply_matrix(matrix: [[f32; 3]; 3], rgb: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| dot3(row, rgb))
}

fn dot3(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointwise_references_have_exact_identities() {
        let rgb = [0.18, 0.32, 0.71];
        assert_eq!(exposure(rgb, 0.0), rgb);
        assert_eq!(saturation(rgb, 1.0), rgb);
        assert_eq!(contrast(rgb, 0.0), rgb);
        assert_eq!(black_white_point(rgb, 0.0, 1.0), rgb);
        assert_eq!(
            black_white_mix(rgb, [0.2627, 0.677998, 0.059302])[0].to_bits(),
            {
                let mixed = dot3([0.2627, 0.677998, 0.059302], rgb);
                mixed.to_bits()
            }
        );
    }

    #[test]
    fn composition_oracles_are_stable() {
        let rgb = [0.1, 0.5, 1.2];
        let first = exposure_then_contrast(rgb, 0.5, 0.25);
        let second = contrast(exposure(rgb, 0.5), 0.25);
        assert_eq!(first, second);
        let first = white_balance_then_saturation(rgb, 5200.0, 8.0, 0.8);
        let second = saturation(white_balance(rgb, 5200.0, 8.0), 0.8);
        assert_eq!(first, second);
    }

    #[test]
    fn gaussian_weights_are_normalized_and_blur_clamps_at_edges() {
        let (_radius, weights) = gaussian_weights(1.0);
        let total: f32 = weights[0] + 2.0 * weights[1..].iter().sum::<f32>();
        assert!((total - 1.0).abs() < 1.0e-6);

        let pixels = vec![[1.0, 0.0, 0.0, 1.0]; 9];
        let blurred = gaussian_blur(&pixels, 3, 3, 0.5, 3);
        assert_eq!(blurred.len(), 9);
        for pixel in blurred {
            assert!(
                (pixel[0] - 1.0).abs() < 1.0e-6,
                "constant field must stay constant"
            );
            assert!(pixel[3] == 1.0);
        }

        // A center impulse must spread along both axes, not just horizontally.
        let mut impulse = vec![[0.0, 0.0, 0.0, 1.0]; 25];
        impulse[12] = [1.0, 0.0, 0.0, 1.0];
        let blurred = gaussian_blur(&impulse, 5, 5, 0.5, 5);
        assert!(blurred[12][0] < 1.0);
        assert!(blurred[13][0] > 0.0, "right neighbor must receive energy");
        assert!(blurred[17][0] > 0.0, "down neighbor must receive energy");
    }
}
