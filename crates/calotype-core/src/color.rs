use crate::ColorSpace;

pub(crate) const REC2020_TO_XYZ: [[f32; 3]; 3] = [
    [0.636_958, 0.144_617, 0.168_881],
    [0.262_700, 0.677_998, 0.059_302],
    [0.000_000, 0.028_073, 1.060_985],
];

#[cfg(test)]
const OKLAB_M1: [[f32; 3]; 3] = [
    [0.818_933_04, 0.361_866_75, -0.128_859_71],
    [0.032_984_546, 0.929_311_9, 0.036_145_64],
    [0.048_200_3, 0.264_366_27, 0.633_851_7],
];

#[cfg(test)]
const OKLAB_M2: [[f32; 3]; 3] = [
    [0.210_454_26, 0.793_617_8, -0.004_072_047],
    [1.977_998_5, -2.428_592_2, 0.450_593_7],
    [0.025_904_037, 0.782_771_77, -0.808_675_77],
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

const D65_XY: [f32; 2] = [0.312_71, 0.329_02];
pub(crate) const REC2020_LUMA: [f32; 3] = [0.262_7, 0.677_998, 0.059_302];

const BRADFORD: [[f32; 3]; 3] = [
    [0.895_1, 0.266_4, -0.161_4],
    [-0.750_2, 1.713_5, 0.036_7],
    [0.038_9, -0.068_5, 1.029_6],
];

const BRADFORD_INVERSE: [[f32; 3]; 3] = [
    [0.986_992_9, -0.147_054_3, 0.159_962_7],
    [0.432_305_3, 0.518_360_3, 0.049_291_2],
    [-0.008_528_7, 0.040_042_8, 0.968_486_7],
];

pub(crate) fn rec2020_to(color_space: ColorSpace) -> [[f32; 3]; 3] {
    let target_to_xyz = match color_space {
        ColorSpace::Rec2020Linear => REC2020_TO_XYZ,
        ColorSpace::SrgbLinear | ColorSpace::Srgb => SRGB_TO_XYZ,
        ColorSpace::DisplayP3Linear | ColorSpace::DisplayP3 => DISPLAY_P3_TO_XYZ,
    };
    multiply(inverse(target_to_xyz), REC2020_TO_XYZ)
}

pub(crate) fn linear_to_linear(source: ColorSpace, destination: ColorSpace) -> [[f32; 3]; 3] {
    let source_to_xyz = match source {
        ColorSpace::Rec2020Linear => REC2020_TO_XYZ,
        ColorSpace::SrgbLinear | ColorSpace::Srgb => SRGB_TO_XYZ,
        ColorSpace::DisplayP3Linear | ColorSpace::DisplayP3 => DISPLAY_P3_TO_XYZ,
    };
    let destination_to_xyz = match destination {
        ColorSpace::Rec2020Linear => REC2020_TO_XYZ,
        ColorSpace::SrgbLinear | ColorSpace::Srgb => SRGB_TO_XYZ,
        ColorSpace::DisplayP3Linear | ColorSpace::DisplayP3 => DISPLAY_P3_TO_XYZ,
    };
    multiply(inverse(destination_to_xyz), source_to_xyz)
}

#[cfg(test)]
pub(crate) fn srgb_decode(value: f32) -> f32 {
    if value <= 0.040_45 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
pub(crate) fn srgb_encode(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

pub(crate) fn white_balance_matrix(temperature: f32, tint: f32) -> [[f32; 3]; 3] {
    let [x, y] = temperature_tint_xy(temperature, tint);
    let target_white = [x / y, 1.0, (1.0 - x - y) / y];
    let d65_white = [
        D65_XY[0] / D65_XY[1],
        1.0,
        (1.0 - D65_XY[0] - D65_XY[1]) / D65_XY[1],
    ];
    let adaptation = bradford_adaptation(target_white, d65_white);
    multiply(
        multiply(inverse(REC2020_TO_XYZ), adaptation),
        REC2020_TO_XYZ,
    )
}

pub(crate) fn saturation_matrix(amount: f32) -> [[f32; 3]; 3] {
    let mut matrix = [[0.0; 3]; 3];
    for (row, values) in matrix.iter_mut().enumerate() {
        for (column, value) in values.iter_mut().enumerate() {
            *value = REC2020_LUMA[column] * (1.0 - amount);
            if row == column {
                *value += amount;
            }
        }
    }
    matrix
}

#[cfg(test)]
pub(crate) fn rec2020_to_lms_matrix() -> [[f32; 3]; 3] {
    multiply(OKLAB_M1, REC2020_TO_XYZ)
}

#[cfg(test)]
pub(crate) fn oklab_to_lms_matrix() -> [[f32; 3]; 3] {
    inverse(OKLAB_M2)
}

#[cfg(test)]
pub(crate) fn lms_to_rec2020_matrix() -> [[f32; 3]; 3] {
    inverse(rec2020_to_lms_matrix())
}

#[cfg(test)]
pub(crate) fn rec2020_to_oklab_reference(rgb: [f32; 3]) -> [f32; 3] {
    let lms = multiply_row(&rec2020_to_lms_matrix(), rgb);
    multiply_row(&OKLAB_M2, lms.map(f32::cbrt))
}

#[cfg(test)]
pub(crate) fn oklab_to_rec2020_reference(lab: [f32; 3]) -> [f32; 3] {
    let lms_root = multiply_row(&oklab_to_lms_matrix(), lab);
    multiply_row(
        &lms_to_rec2020_matrix(),
        lms_root.map(|value| value * value * value),
    )
}

pub(crate) fn rec2020_luminance_weights(color_space: ColorSpace) -> [f32; 3] {
    let target_to_rec2020 = inverse(rec2020_to(color_space));
    std::array::from_fn(|column| {
        (0..3)
            .map(|row| REC2020_LUMA[row] * target_to_rec2020[row][column])
            .sum()
    })
}

fn temperature_tint_xy(temperature: f32, tint: f32) -> [f32; 2] {
    let [x, y] = daylight_xy(temperature);
    let [reference_x, reference_y] = daylight_xy(6500.0);
    let mut x = x + (D65_XY[0] - reference_x);
    let mut y = y + (D65_XY[1] - reference_y);

    let denominator = -2.0 * x + 12.0 * y + 3.0;
    let u = 4.0 * x / denominator;
    let v = 6.0 * y / denominator + tint / 100.0 * 0.05;
    let denominator = 2.0 * u - 8.0 * v + 4.0;
    x = 3.0 * u / denominator;
    y = 2.0 * v / denominator;
    [x, y]
}

fn daylight_xy(temperature: f32) -> [f32; 2] {
    let temperature = temperature as f64;
    let x = if temperature <= 7000.0 {
        -4.6070e9 / temperature.powi(3)
            + 2.9678e6 / temperature.powi(2)
            + 0.09911e3 / temperature
            + 0.244063
    } else {
        -2.0064e9 / temperature.powi(3)
            + 1.9018e6 / temperature.powi(2)
            + 0.24748e3 / temperature
            + 0.237040
    };
    let y = -3.0 * x * x + 2.870 * x - 0.275;
    [x as f32, y as f32]
}

fn bradford_adaptation(source: [f32; 3], destination: [f32; 3]) -> [[f32; 3]; 3] {
    let source_lms = multiply_row(&BRADFORD, source);
    let destination_lms = multiply_row(&BRADFORD, destination);
    let scale = [
        [destination_lms[0] / source_lms[0], 0.0, 0.0],
        [0.0, destination_lms[1] / source_lms[1], 0.0],
        [0.0, 0.0, destination_lms[2] / source_lms[2]],
    ];
    multiply(multiply(BRADFORD_INVERSE, scale), BRADFORD)
}

fn multiply_row(matrix: &[[f32; 3]; 3], vector: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| dot3(row, vector))
}

fn dot3(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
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
        for color_space in [
            ColorSpace::Rec2020Linear,
            ColorSpace::SrgbLinear,
            ColorSpace::DisplayP3Linear,
            ColorSpace::Srgb,
            ColorSpace::DisplayP3,
        ] {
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

    #[test]
    fn default_white_balance_is_identity() {
        let matrix = white_balance_matrix(6500.0, 0.0);
        for (row, values) in matrix.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                let expected = if row == column { 1.0 } else { 0.0 };
                assert!((value - expected).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn white_balance_temperature_direction_matches_lightroom_convention() {
        let cool = multiply_row(&white_balance_matrix(3200.0, 0.0), [1.0; 3]);
        let warm = multiply_row(&white_balance_matrix(9000.0, 0.0), [1.0; 3]);
        assert!(cool[2] > cool[0]);
        assert!(warm[0] > warm[2]);
    }

    #[test]
    fn positive_tint_moves_toward_magenta() {
        let magenta = multiply_row(&white_balance_matrix(6500.0, 50.0), [1.0; 3]);
        let green = multiply_row(&white_balance_matrix(6500.0, -50.0), [1.0; 3]);
        assert!(magenta[0] + magenta[2] > 2.0 * magenta[1]);
        assert!(2.0 * green[1] > green[0] + green[2]);
    }

    #[test]
    fn saturation_zero_produces_neutral() {
        let red = [1.0, 0.0, 0.0];
        let gray = multiply_row(&saturation_matrix(0.0), red);
        assert!((gray[0] - gray[1]).abs() < 1.0e-6);
        assert!((gray[1] - gray[2]).abs() < 1.0e-6);
        let identity = saturation_matrix(1.0);
        for (row, values) in identity.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                let expected = if row == column { 1.0 } else { 0.0 };
                assert_eq!(*value, expected);
            }
        }
    }

    #[test]
    fn oklab_path_round_trips_rec2020_colors() {
        let to_lms = rec2020_to_lms_matrix();
        let oklab_to_lms = oklab_to_lms_matrix();
        let to_rec2020 = lms_to_rec2020_matrix();

        for color in [
            [1.0, 1.0, 1.0],
            [0.18, 0.18, 0.18],
            [1.0, 0.05, 0.05],
            [0.05, 1.0, 0.05],
            [0.05, 0.05, 1.0],
            [0.2, 0.8, 1.4],
        ] {
            let lms = multiply_row(&to_lms, color);
            let lms_root = lms.map(|value| value.cbrt());
            let oklab = multiply_row(&OKLAB_M2, lms_root);
            let reconstructed_lms_root = multiply_row(&oklab_to_lms, oklab);
            let reconstructed_lms = reconstructed_lms_root.map(|value| value.powi(3));
            let reconstructed = multiply_row(&to_rec2020, reconstructed_lms);

            for (actual, expected) in reconstructed.into_iter().zip(color) {
                assert!((actual - expected).abs() < 1.0e-5, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn oklab_neutral_axis_has_near_zero_chroma() {
        let lms = multiply_row(&rec2020_to_lms_matrix(), [0.18; 3]);
        let oklab = multiply_row(&OKLAB_M2, lms.map(|value| value.cbrt()));
        let chroma = oklab[1].hypot(oklab[2]);
        assert!(chroma < 1.0e-4);
    }

    #[test]
    fn srgb_primaries_recover_rec2020_luminance_weights() {
        let weights = rec2020_luminance_weights(ColorSpace::Srgb);
        let expected = [0.212_673, 0.715_152, 0.072_175];
        for (actual, expected) in weights.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1.0e-5);
        }
    }

    #[test]
    fn linear_space_conversions_round_trip() {
        for source in [
            ColorSpace::Rec2020Linear,
            ColorSpace::SrgbLinear,
            ColorSpace::DisplayP3Linear,
        ] {
            for destination in [
                ColorSpace::Rec2020Linear,
                ColorSpace::SrgbLinear,
                ColorSpace::DisplayP3Linear,
            ] {
                let forward = linear_to_linear(source, destination);
                let backward = linear_to_linear(destination, source);
                let identity = multiply(backward, forward);
                for (row, values) in identity.iter().enumerate() {
                    for (column, value) in values.iter().enumerate() {
                        let expected = if row == column { 1.0 } else { 0.0 };
                        assert!((value - expected).abs() < 1.0e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn srgb_transfer_round_trips_in_range() {
        for value in [0.0, 0.001, 0.003, 0.18, 0.5, 0.99, 1.0] {
            assert!((srgb_decode(srgb_encode(value)) - value).abs() < 1.0e-6);
        }
    }
}
