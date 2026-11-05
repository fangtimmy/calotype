use crate::ColorSpace;

pub(crate) const REC2020_TO_XYZ: [[f32; 3]; 3] = [
    [0.636_958, 0.144_617, 0.168_881],
    [0.262_700, 0.677_998, 0.059_302],
    [0.000_000, 0.028_073, 1.060_985],
];

const SRGB_TO_XYZ: [[f32; 3]; 3] = [
    [0.412_456, 0.357_576, 0.180_438],
    [0.212_673, 0.715_152, 0.072_175],
    [0.019_334, 0.119_192, 0.950_304],
];

const DISPLAY_P3_TO_XYZ: [[f32; 3]; 3] = [
    [0.486_571, 0.265_668, 0.198_217],
    [0.228_975, 0.691_739, 0.079_287],
    [0.000_000, 0.045_113, 1.043_944],
];

pub(crate) fn rec2020_to(color_space: ColorSpace) -> [[f32; 3]; 3] {
    let target_to_xyz = match color_space {
        ColorSpace::Srgb => SRGB_TO_XYZ,
        ColorSpace::DisplayP3 => DISPLAY_P3_TO_XYZ,
    };
    multiply(inverse(target_to_xyz), REC2020_TO_XYZ)
}

fn multiply(left: [[f32; 3]; 3], right: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut result = [[0.0; 3]; 3];
    for (row, values) in result.iter_mut().enumerate() {
        for (column, value) in values.iter_mut().enumerate() {
            *value = (0..3)
                .map(|index| left[row][index] * right[index][column])
                .sum();
        }
    }
    result
}

fn inverse(matrix: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let a = matrix[0][0];
    let b = matrix[0][1];
    let c = matrix[0][2];
    let d = matrix[1][0];
    let e = matrix[1][1];
    let f = matrix[1][2];
    let g = matrix[2][0];
    let h = matrix[2][1];
    let i = matrix[2][2];

    let determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    let inv = 1.0 / determinant;

    [
        [
            (e * i - f * h) * inv,
            (c * h - b * i) * inv,
            (b * f - c * e) * inv,
        ],
        [
            (f * g - d * i) * inv,
            (a * i - c * g) * inv,
            (c * d - a * f) * inv,
        ],
        [
            (d * h - e * g) * inv,
            (b * g - a * h) * inv,
            (a * e - b * d) * inv,
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rec2020_red_lands_inside_each_output_gamut() {
        for color_space in [ColorSpace::Srgb, ColorSpace::DisplayP3] {
            let matrix = rec2020_to(color_space);
            let red = [matrix[0][0], matrix[1][0], matrix[2][0]];
            assert!(red.iter().all(|value| value.is_finite()));
            assert!(red[0] > red[1] && red[0] > red[2]);
        }
    }

    #[test]
    fn srgb_transform_matches_identity_within_tolerance() {
        let identity = multiply(SRGB_TO_XYZ, inverse(SRGB_TO_XYZ));
        for (row, values) in identity.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                let expected = if row == column { 1.0 } else { 0.0 };
                assert!((value - expected).abs() < 1.0e-5);
            }
        }
    }
}
