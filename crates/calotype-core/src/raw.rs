use std::path::Path;
use std::sync::Arc;
use std::{fmt, fmt::Display};

use rawler::RawImage;
use rawler::decoders::RawDecodeParams;
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rawler::imgop::xyz::Illuminant;
use rawler::rawsource::RawSource;
use sha2::{Digest, Sha256};

use crate::color::REC2020_TO_XYZ;
use crate::source::Image;
use crate::{Error, Result};

const DECODER_NAME: &str = "rawler";
const DECODER_VERSION: &str = "0.8.0";
const CAMERA_PROFILE_KIND: &str = "rawler-camera-matrix";

const PRIORITY_ILLUMINANTS: [Illuminant; 8] = [
    Illuminant::D65,
    Illuminant::D50,
    Illuminant::D55,
    Illuminant::D75,
    Illuminant::A,
    Illuminant::B,
    Illuminant::C,
    Illuminant::Flash,
];

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct SourceProfile {
    pub kind: String,
    pub camera_make: String,
    pub camera_model: String,
}

impl Display for SourceProfile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}:{}:{}",
            self.kind, self.camera_make, self.camera_model
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct SourceIdentity {
    pub content_hash: String,
    pub decoder: String,
    pub decoder_version: String,
    pub format: String,
    pub profile: SourceProfile,
}

impl SourceIdentity {
    fn from_metadata(
        content_hash: String,
        format: String,
        camera_make: String,
        camera_model: String,
    ) -> Self {
        Self {
            content_hash,
            decoder: DECODER_NAME.to_string(),
            decoder_version: DECODER_VERSION.to_string(),
            format,
            profile: SourceProfile {
                kind: CAMERA_PROFILE_KIND.to_string(),
                camera_make,
                camera_model,
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(image_id: u64) -> Self {
        Self::from_metadata(
            format!("sha256:{image_id:064x}"),
            "TEST".to_string(),
            "calotype".to_string(),
            "synthetic fixture".to_string(),
        )
    }
}

#[derive(Clone, Debug)]
pub struct Photo {
    image: Arc<Image>,
    source: SourceIdentity,
    lens_model: Option<String>,
    orientation: Option<u16>,
}

impl Photo {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        std::panic::catch_unwind(|| decode(path))
            .map_err(|_| Error::decode("rawler panicked while decoding the RAW file"))?
    }

    pub fn width(&self) -> u32 {
        self.image.width()
    }

    pub fn height(&self) -> u32 {
        self.image.height()
    }

    pub fn format(&self) -> &str {
        &self.source.format
    }

    pub fn decoder(&self) -> String {
        format!("{DECODER_NAME} {DECODER_VERSION}")
    }

    pub fn source_hash(&self) -> &str {
        &self.source.content_hash
    }

    pub fn camera_make(&self) -> &str {
        &self.source.profile.camera_make
    }

    pub fn camera_model(&self) -> &str {
        &self.source.profile.camera_model
    }

    pub fn lens_model(&self) -> Option<&str> {
        self.lens_model.as_deref()
    }

    pub fn orientation(&self) -> Option<u16> {
        self.orientation
    }

    pub(crate) fn image(&self) -> Arc<Image> {
        Arc::clone(&self.image)
    }

    pub(crate) fn source_identity(&self) -> &SourceIdentity {
        &self.source
    }

    #[cfg(test)]
    pub(crate) fn for_test(image: Image, content_hash: &str) -> Self {
        Self {
            image: Arc::new(image),
            source: SourceIdentity::from_metadata(
                content_hash.to_string(),
                "TEST".to_string(),
                "calotype".to_string(),
                "synthetic fixture".to_string(),
            ),
            lens_model: None,
            orientation: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test_identity(image: Image, source: SourceIdentity) -> Self {
        Self {
            image: Arc::new(image),
            source,
            lens_model: None,
            orientation: None,
        }
    }
}

fn content_hash(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn decode(path: &Path) -> Result<Photo> {
    let source = RawSource::new(path).map_err(|error| {
        Error::decode(format!(
            "failed to open RAW file {}: {error}",
            path.display()
        ))
    })?;
    let digest = content_hash(source.buf());
    let decoder = rawler::get_decoder(&source).map_err(rawler_error)?;
    let params = RawDecodeParams::default();
    let raw = decoder
        .raw_image(&source, &params, false)
        .map_err(rawler_error)?;
    let metadata = decoder
        .raw_metadata(&source, &params)
        .map_err(rawler_error)?;
    let format = format!("{:?}", decoder.format_hint());
    let orientation = metadata.exif.orientation;

    let develop = RawDevelop::new_with(&[
        ProcessingStep::Rescale,
        ProcessingStep::Demosaic,
        ProcessingStep::FujiRotate,
        ProcessingStep::CropActiveArea,
        ProcessingStep::CropDefault,
    ]);
    let intermediate = develop.develop_intermediate(&raw).map_err(rawler_error)?;
    let image = to_working_image(&raw, intermediate)?;
    let image = apply_orientation(image, orientation)?;

    Ok(Photo {
        image: Arc::new(image),
        source: SourceIdentity::from_metadata(digest, format, metadata.make, metadata.model),
        lens_model: metadata.lens.map(|lens| lens.lens_name),
        orientation,
    })
}

fn to_working_image(raw: &RawImage, intermediate: Intermediate) -> Result<Image> {
    let wb = if raw.wb_coeffs[0].is_nan() {
        [1.0; 4]
    } else {
        raw.wb_coeffs
    };

    match intermediate {
        Intermediate::Monochrome(pixels) => {
            let width = u32::try_from(pixels.width)
                .map_err(|_| Error::decode("decoded image width exceeds u32"))?;
            let height = u32::try_from(pixels.height)
                .map_err(|_| Error::decode("decoded image height exceeds u32"))?;
            let mut rgba = Vec::with_capacity(pixels.data.len() * 4);
            for value in pixels.into_inner() {
                rgba.extend_from_slice(&[value, value, value, 1.0]);
            }
            Image::new(width, height, rgba)
        }
        Intermediate::ThreeColor(pixels) => {
            let matrix = camera_to_working::<3>(raw)?;
            let width = u32::try_from(pixels.width)
                .map_err(|_| Error::decode("decoded image width exceeds u32"))?;
            let height = u32::try_from(pixels.height)
                .map_err(|_| Error::decode("decoded image height exceeds u32"))?;
            let mut rgba = Vec::with_capacity(pixels.data.len() * 4);
            for pixel in pixels.into_inner() {
                let camera = [pixel[0] * wb[0], pixel[1] * wb[1], pixel[2] * wb[2]];
                rgba.extend_from_slice(&[
                    dot(&matrix[0], &camera),
                    dot(&matrix[1], &camera),
                    dot(&matrix[2], &camera),
                    1.0,
                ]);
            }
            Image::new(width, height, rgba)
        }
        Intermediate::FourColor(pixels) => {
            let matrix = camera_to_working::<4>(raw)?;
            let width = u32::try_from(pixels.width)
                .map_err(|_| Error::decode("decoded image width exceeds u32"))?;
            let height = u32::try_from(pixels.height)
                .map_err(|_| Error::decode("decoded image height exceeds u32"))?;
            let mut rgba = Vec::with_capacity(pixels.data.len() * 4);
            for pixel in pixels.into_inner() {
                let camera = [
                    pixel[0] * wb[0],
                    pixel[1] * wb[1],
                    pixel[2] * wb[2],
                    pixel[3] * wb[3],
                ];
                rgba.extend_from_slice(&[
                    dot(&matrix[0], &camera),
                    dot(&matrix[1], &camera),
                    dot(&matrix[2], &camera),
                    1.0,
                ]);
            }
            Image::new(width, height, rgba)
        }
    }
}

fn camera_to_working<const CHANNELS: usize>(raw: &RawImage) -> Result<[[f32; CHANNELS]; 3]> {
    let (illuminant, mut values) = raw
        .color_matrix_find_first(PRIORITY_ILLUMINANTS)
        .ok_or_else(|| Error::decode("RAW has no usable camera color matrix"))?;

    if illuminant != Illuminant::D65 {
        let matrix = rawler::imgop::matrix::transform_1d::<3, 3>(&values)
            .ok_or_else(|| Error::decode("camera color matrix is not 3x3"))?;
        values = rawler::imgop::chromatic_adaption::adapt_bradford(
            &illuminant,
            &Illuminant::D65,
            &matrix,
        )
        .as_flattened()
        .to_vec();
    }

    let xyz_to_camera = rawler::imgop::matrix::transform_1d::<CHANNELS, 3>(&values)
        .ok_or_else(|| Error::decode("camera color matrix does not match the decoded layout"))?;
    if xyz_to_camera
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(Error::decode(
            "camera color matrix contains non-finite values",
        ));
    }

    let working_to_camera = rawler::imgop::matrix::normalize(rawler::imgop::matrix::multiply(
        &xyz_to_camera,
        &REC2020_TO_XYZ,
    ));
    let camera_to_working = rawler::imgop::matrix::pseudo_inverse(working_to_camera);
    if camera_to_working
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(Error::decode(
            "camera profile inversion produced non-finite values",
        ));
    }
    Ok(camera_to_working)
}

fn dot<const N: usize>(left: &[f32; N], right: &[f32; N]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn rawler_error(error: rawler::RawlerError) -> Error {
    Error::decode(format!("{DECODER_NAME}: {error}"))
}

fn apply_orientation(image: Image, orientation: Option<u16>) -> Result<Image> {
    let orientation = match orientation {
        Some(orientation @ 2..=8) => orientation,
        _ => return Ok(image),
    };

    let width = image.width();
    let height = image.height();
    let swap = (5..=8).contains(&orientation);
    let output_width = if swap { height } else { width };
    let output_height = if swap { width } else { height };
    let mut output = vec![0.0; image.pixels().len()];

    for y in 0..height {
        for x in 0..width {
            let (target_x, target_y) = match orientation {
                2 => (width - 1 - x, y),
                3 => (width - 1 - x, height - 1 - y),
                4 => (x, height - 1 - y),
                5 => (y, x),
                6 => (height - 1 - y, x),
                7 => (height - 1 - y, width - 1 - x),
                8 => (y, width - 1 - x),
                _ => unreachable!(),
            };
            let source_offset = (y as usize * width as usize + x as usize) * 4;
            let target_offset = (target_y as usize * output_width as usize + target_x as usize) * 4;
            output[target_offset..target_offset + 4]
                .copy_from_slice(&image.pixels()[source_offset..source_offset + 4]);
        }
    }

    Image::new(output_width, output_height, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered_image() -> Image {
        let mut pixels = Vec::new();
        for value in 1..=6 {
            pixels.extend_from_slice(&[value as f32, 0.0, 0.0, 1.0]);
        }
        Image::new(3, 2, pixels).unwrap()
    }

    fn reds(image: &Image) -> Vec<u8> {
        image
            .pixels()
            .chunks_exact(4)
            .map(|pixel| pixel[0] as u8)
            .collect()
    }

    #[test]
    fn orientation_applies_all_exif_transforms() {
        let cases: [(u16, u32, u32, [u8; 6]); 8] = [
            (1, 3, 2, [1, 2, 3, 4, 5, 6]),
            (2, 3, 2, [3, 2, 1, 6, 5, 4]),
            (3, 3, 2, [6, 5, 4, 3, 2, 1]),
            (4, 3, 2, [4, 5, 6, 1, 2, 3]),
            (5, 2, 3, [1, 4, 2, 5, 3, 6]),
            (6, 2, 3, [4, 1, 5, 2, 6, 3]),
            (7, 2, 3, [6, 3, 5, 2, 4, 1]),
            (8, 2, 3, [3, 6, 2, 5, 1, 4]),
        ];

        for (orientation, width, height, expected) in cases {
            let image = apply_orientation(numbered_image(), Some(orientation)).unwrap();
            assert_eq!((image.width(), image.height()), (width, height));
            assert_eq!(reds(&image), expected);
        }
    }
}
