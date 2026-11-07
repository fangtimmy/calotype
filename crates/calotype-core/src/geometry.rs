use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropSettings {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl CropSettings {
    pub fn identity() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        }
    }

    pub fn is_identity(self) -> bool {
        self == Self::identity()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotateSettings {
    pub degrees: f32,
}

impl RotateSettings {
    pub fn identity() -> Self {
        Self { degrees: 0.0 }
    }

    pub fn is_identity(self) -> bool {
        self.degrees == 0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleSettings {
    pub width: u32,
    pub height: u32,
}

impl ScaleSettings {
    pub fn is_identity(self, input: (u32, u32)) -> bool {
        input == (self.width, self.height)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CropPixels {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Affine2 {
    pub m00: f64,
    pub m01: f64,
    pub m02: f64,
    pub m10: f64,
    pub m11: f64,
    pub m12: f64,
}

impl Affine2 {
    pub(crate) fn identity() -> Self {
        Self {
            m00: 1.0,
            m01: 0.0,
            m02: 0.0,
            m10: 0.0,
            m11: 1.0,
            m12: 0.0,
        }
    }

    pub(crate) fn translation(x: f64, y: f64) -> Self {
        Self {
            m00: 1.0,
            m01: 0.0,
            m02: x,
            m10: 0.0,
            m11: 1.0,
            m12: y,
        }
    }

    pub(crate) fn scale(x: f64, y: f64) -> Self {
        Self {
            m00: x,
            m01: 0.0,
            m02: 0.0,
            m10: 0.0,
            m11: y,
            m12: 0.0,
        }
    }

    fn rotation(degrees: f64) -> Self {
        let radians = degrees.to_radians();
        let cosine = radians.cos();
        let sine = radians.sin();
        Self {
            m00: cosine,
            m01: -sine,
            m02: 0.0,
            m10: sine,
            m11: cosine,
            m12: 0.0,
        }
    }

    /// Compose two maps where `self` is applied first.
    pub(crate) fn then(self, next: Self) -> Self {
        Self {
            m00: next.m00 * self.m00 + next.m01 * self.m10,
            m01: next.m00 * self.m01 + next.m01 * self.m11,
            m02: next.m00 * self.m02 + next.m01 * self.m12 + next.m02,
            m10: next.m10 * self.m00 + next.m11 * self.m10,
            m11: next.m10 * self.m01 + next.m11 * self.m11,
            m12: next.m10 * self.m02 + next.m11 * self.m12 + next.m12,
        }
    }

    pub(crate) fn transform(self, x: f64, y: f64) -> (f64, f64) {
        (
            self.m00 * x + self.m01 * y + self.m02,
            self.m10 * x + self.m11 * y + self.m12,
        )
    }

    pub(crate) fn invert(self) -> Result<Self> {
        let determinant = self.m00 * self.m11 - self.m01 * self.m10;
        if !determinant.is_finite() || determinant.abs() < 1e-12 {
            return Err(Error::graph("geometry transform is not invertible"));
        }
        let inverse = 1.0 / determinant;
        let m00 = self.m11 * inverse;
        let m01 = -self.m01 * inverse;
        let m10 = -self.m10 * inverse;
        let m11 = self.m00 * inverse;
        Ok(Self {
            m00,
            m01,
            m10,
            m11,
            m02: -(m00 * self.m02 + m01 * self.m12),
            m12: -(m10 * self.m02 + m11 * self.m12),
        })
    }
}

pub(crate) fn crop_pixels(
    input: (u32, u32),
    settings: CropSettings,
) -> Result<(CropPixels, (u32, u32))> {
    if ![settings.x, settings.y, settings.width, settings.height]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(Error::graph("crop coordinates must be finite"));
    }
    const TOLERANCE: f32 = 1.0e-6;
    if settings.x < 0.0
        || settings.y < 0.0
        || settings.width <= 0.0
        || settings.height <= 0.0
        || settings.x + settings.width > 1.0 + TOLERANCE
        || settings.y + settings.height > 1.0 + TOLERANCE
    {
        return Err(Error::graph(
            "crop must be a positive normalized rectangle inside the input frame",
        ));
    }

    let left = round_normalized(settings.x, input.0);
    let top = round_normalized(settings.y, input.1);
    let right = round_normalized((settings.x + settings.width).min(1.0), input.0);
    let bottom = round_normalized((settings.y + settings.height).min(1.0), input.1);
    if right <= left || bottom <= top {
        return Err(Error::graph(
            "crop snaps to an empty pixel rectangle in the input definition",
        ));
    }
    let pixels = CropPixels {
        left,
        top,
        width: right - left,
        height: bottom - top,
    };
    Ok((pixels, (pixels.width, pixels.height)))
}

pub(crate) fn rotate_dimensions(input: (u32, u32), degrees: f32) -> Result<(u32, u32)> {
    if !degrees.is_finite() || !(-180.0..=180.0).contains(&degrees) {
        return Err(Error::graph(
            "rotation degrees must be finite and between -180 and 180",
        ));
    }
    let radians = f64::from(degrees).to_radians();
    let cosine = radians.cos().abs();
    let sine = radians.sin().abs();
    let width = f64::from(input.0) * cosine + f64::from(input.1) * sine;
    let height = f64::from(input.0) * sine + f64::from(input.1) * cosine;
    Ok((rounded_extent(width), rounded_extent(height)))
}

pub(crate) fn scale_dimensions(settings: ScaleSettings) -> Result<(u32, u32)> {
    if settings.width == 0 || settings.height == 0 {
        return Err(Error::graph("scale dimensions must be positive"));
    }
    Ok((settings.width, settings.height))
}

pub(crate) fn crop_affine(input: (u32, u32), pixels: CropPixels) -> Result<Affine2> {
    if input.0 == pixels.width && input.1 == pixels.height && pixels.left == 0 && pixels.top == 0 {
        return Ok(Affine2::identity());
    }
    Ok(Affine2::translation(
        -f64::from(pixels.left),
        -f64::from(pixels.top),
    ))
}

pub(crate) fn rotate_affine(
    input: (u32, u32),
    output: (u32, u32),
    degrees: f32,
) -> Result<Affine2> {
    let rotation = Affine2::translation(-f64::from(input.0) / 2.0, -f64::from(input.1) / 2.0)
        .then(Affine2::rotation(f64::from(degrees)))
        .then(Affine2::translation(
            f64::from(output.0) / 2.0,
            f64::from(output.1) / 2.0,
        ));
    if ![
        rotation.m00,
        rotation.m01,
        rotation.m02,
        rotation.m10,
        rotation.m11,
        rotation.m12,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(Error::graph(
            "rotation produced a non-finite affine transform",
        ));
    }
    Ok(rotation)
}

pub(crate) fn scale_affine(input: (u32, u32), output: (u32, u32)) -> Result<Affine2> {
    let affine = Affine2::scale(
        f64::from(output.0) / f64::from(input.0),
        f64::from(output.1) / f64::from(input.1),
    );
    Ok(affine)
}

pub(crate) fn transformed_extent(
    target_extent: (u32, u32),
    inverse: Affine2,
) -> Result<(u32, u32)> {
    let width = f64::from(target_extent.0);
    let height = f64::from(target_extent.1);
    let corners = [
        inverse.transform(0.0, 0.0),
        inverse.transform(width, 0.0),
        inverse.transform(0.0, height),
        inverse.transform(width, height),
    ];
    let min_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let max_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let min_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let max_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    let width = (max_x - min_x).max(1.0) + 2.0;
    let height = (max_y - min_y).max(1.0) + 2.0;
    if !width.is_finite()
        || !height.is_finite()
        || width > u32::MAX as f64
        || height > u32::MAX as f64
    {
        return Err(Error::render("geometry source window size overflow"));
    }
    Ok((width as u32, height as u32))
}

fn round_normalized(value: f32, dimension: u32) -> u32 {
    (f64::from(value) * f64::from(dimension) + 0.5)
        .floor()
        .clamp(0.0, f64::from(dimension)) as u32
}

fn rounded_extent(value: f64) -> u32 {
    (value - 1.0e-6).ceil().max(1.0).min(f64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_snaps_to_pixel_boundaries_and_identity_is_stable() {
        let (pixels, dimensions) = crop_pixels(
            (100, 80),
            CropSettings {
                x: 0.1,
                y: 0.2,
                width: 0.6,
                height: 0.5,
            },
        )
        .unwrap();
        assert_eq!(
            pixels,
            CropPixels {
                left: 10,
                top: 16,
                width: 60,
                height: 40,
            }
        );
        assert_eq!(dimensions, (60, 40));
        let (identity, dimensions) = crop_pixels((100, 80), CropSettings::identity()).unwrap();
        assert_eq!(dimensions, (100, 80));
        assert_eq!(
            crop_affine((100, 80), identity).unwrap(),
            Affine2::identity()
        );
    }

    #[test]
    fn right_angle_rotation_dimensions_do_not_gain_a_pixel() {
        assert_eq!(rotate_dimensions((100, 50), 90.0).unwrap(), (50, 100));
        assert_eq!(rotate_dimensions((100, 50), -90.0).unwrap(), (50, 100));
        assert_eq!(rotate_dimensions((100, 50), 180.0).unwrap(), (100, 50));
    }

    #[test]
    fn affine_inverse_round_trips_and_composition_orders_correctly() {
        let affine = Affine2::translation(4.0, 7.0)
            .then(Affine2::scale(2.0, 3.0))
            .then(Affine2::translation(-1.0, 5.0));
        let point = affine.transform(8.0, 9.0);
        let recovered = affine.invert().unwrap().transform(point.0, point.1);
        assert!((recovered.0 - 8.0).abs() < 1e-9);
        assert!((recovered.1 - 9.0).abs() < 1e-9);
    }
}
