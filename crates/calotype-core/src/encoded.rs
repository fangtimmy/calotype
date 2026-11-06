use std::io::Cursor;

use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageError, ImageFormat};
use moxcms::{ColorProfile, Matrix3d, ToneCurveEvaluator, ToneReprCurve};

use crate::raw::Photo;
use crate::source::Image;
use crate::{Error, Result};

pub(crate) const DECODER_NAME: &str = "image";
pub(crate) const DECODER_VERSION: &str = "0.25.10";

const COLORANT_TOLERANCE: f64 = 2.0e-3;
const TRANSFER_TOLERANCE: f32 = 2.0e-3;
const MAX_ENCODED_WORKING_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const TRANSFER_SAMPLES: [f32; 11] = [0.0, 0.001, 0.01, 0.04, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0];

struct TiffMetadata {
    icc_profile: Option<Vec<u8>>,
    associated_alpha: bool,
}

#[derive(Clone, Copy)]
enum EncodedColorSpace {
    Srgb,
    DisplayP3,
}

impl EncodedColorSpace {
    fn profile(self, embedded: bool) -> &'static str {
        match (self, embedded) {
            (Self::Srgb, false) => "builtin-srgb",
            (Self::Srgb, true) => "embedded-icc-srgb",
            (Self::DisplayP3, true) => "embedded-icc-display-p3",
            (Self::DisplayP3, false) => unreachable!("untagged Display P3 has no convention"),
        }
    }

    fn profile_object(self) -> ColorProfile {
        match self {
            Self::Srgb => ColorProfile::new_srgb(),
            Self::DisplayP3 => ColorProfile::new_display_p3(),
        }
    }

    fn linear_to_rec2020(self) -> Matrix3d {
        self.profile_object()
            .transform_matrix(&ColorProfile::new_bt2020())
    }
}

pub(crate) fn decode(bytes: &[u8], content_hash: String, format: ImageFormat) -> Result<Photo> {
    if format == ImageFormat::Png {
        validate_png_metadata(bytes)?;
    }
    let reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(Error::Io)?;
    let mut decoder = reader.into_decoder().map_err(image_error)?;
    let orientation = decoder.orientation().map_err(image_error)?;
    let (icc, associated_alpha) = if format == ImageFormat::Tiff {
        let metadata = tiff_metadata(bytes)?;
        (metadata.icc_profile, metadata.associated_alpha)
    } else {
        (
            decoder.icc_profile().map_err(|error| {
                Error::unsupported_profile(format!("invalid embedded ICC profile: {error}"))
            })?,
            false,
        )
    };
    let (width, height) = decoder.dimensions();
    let working_bytes = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(16);
    if working_bytes > MAX_ENCODED_WORKING_BYTES {
        return Err(Error::decode_limit(format!(
            "decoded {width}x{height} RGBA32Float image requires {working_bytes} bytes; limit is {MAX_ENCODED_WORKING_BYTES}"
        )));
    }
    let mut image = DynamicImage::from_decoder(decoder).map_err(image_error)?;
    image.apply_orientation(orientation);

    let (space, embedded) = resolve_color_space(icc.as_deref(), format)?;
    let working = to_working_image(image, space, associated_alpha)?;
    let orientation = match orientation {
        Orientation::NoTransforms => None,
        orientation => Some(u16::from(orientation.to_exif())),
    };

    Ok(Photo::from_encoded(
        working,
        content_hash,
        format_name(format),
        space.profile(embedded).to_string(),
        orientation,
    ))
}

fn tiff_metadata(bytes: &[u8]) -> Result<TiffMetadata> {
    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(bytes))
        .map_err(|error| Error::decode(format!("image: invalid TIFF metadata: {error}")))?;
    let icc_profile = match decoder.get_tag_u8_vec(tiff::tags::Tag::IccProfile) {
        Ok(profile) => Some(profile),
        Err(tiff::TiffError::FormatError(tiff::TiffFormatError::RequiredTagNotFound(_))) => None,
        Err(error) => {
            return Err(Error::unsupported_profile(format!(
                "invalid embedded ICC profile: {error}"
            )));
        }
    };
    let associated_alpha = match decoder.get_tag_u16_vec(tiff::tags::Tag::ExtraSamples) {
        Ok(extra_samples) => extra_samples.contains(&1),
        Err(tiff::TiffError::FormatError(tiff::TiffFormatError::RequiredTagNotFound(_))) => false,
        Err(error) => {
            return Err(Error::unsupported_format(format!(
                "invalid TIFF alpha metadata: {error}"
            )));
        }
    };
    Ok(TiffMetadata {
        icc_profile,
        associated_alpha,
    })
}

fn resolve_color_space(
    icc: Option<&[u8]>,
    format: ImageFormat,
) -> Result<(EncodedColorSpace, bool)> {
    let Some(icc) = icc else {
        return match format {
            ImageFormat::Jpeg | ImageFormat::Png => Ok((EncodedColorSpace::Srgb, false)),
            ImageFormat::Tiff => Err(Error::unsupported_profile(
                "untagged TIFF has no safe default color space; embed an sRGB or Display P3 ICC profile",
            )),
            _ => Err(Error::unsupported_profile(
                "encoded input requires an explicit supported color profile",
            )),
        };
    };
    let profile = ColorProfile::new_from_slice(icc)
        .map_err(|error| Error::unsupported_profile(format!("invalid ICC profile: {error}")))?;

    let space = if profile.color_space == moxcms::DataColorSpace::Rgb {
        if !profile.is_matrix_shaper() || !rgb_trc_matches_srgb(&profile) {
            return Err(unsupported_profile(
                &profile,
                "expected an sRGB transfer curve",
            ));
        }
        if matrices_match(
            &profile.colorant_matrix(),
            &ColorProfile::new_srgb().colorant_matrix(),
        ) {
            EncodedColorSpace::Srgb
        } else if matrices_match(
            &profile.colorant_matrix(),
            &ColorProfile::new_display_p3().colorant_matrix(),
        ) {
            EncodedColorSpace::DisplayP3
        } else {
            return Err(unsupported_profile(
                &profile,
                "expected sRGB or Display P3 primaries",
            ));
        }
    } else if profile.color_space == moxcms::DataColorSpace::Gray {
        if !gray_trc_matches_srgb(&profile) {
            return Err(unsupported_profile(
                &profile,
                "expected an sRGB transfer curve",
            ));
        }
        EncodedColorSpace::Srgb
    } else {
        return Err(unsupported_profile(
            &profile,
            "expected an RGB or grayscale ICC profile",
        ));
    };

    Ok((space, true))
}

fn validate_png_metadata(bytes: &[u8]) -> Result<()> {
    const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    const SRGB_GAMMA: u32 = 45_455;
    const SRGB_CHROMATICITIES: &[u32] = &[
        31_270, 32_900, 64_000, 33_000, 30_000, 60_000, 15_000, 6_000,
    ];
    if !bytes.starts_with(PNG_SIGNATURE) {
        return Ok(());
    }

    let mut offset = PNG_SIGNATURE.len();
    let mut gamma = None;
    let mut has_icc = false;
    let mut has_srgb = false;
    let mut chromaticities = None;
    while offset + 12 <= bytes.len() {
        let length = u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let kind = &bytes[offset + 4..offset + 8];
        let end = offset.checked_add(12 + length);
        let Some(end) = end.filter(|end| *end <= bytes.len()) else {
            break;
        };
        let data = &bytes[offset + 8..offset + 8 + length];
        match kind {
            b"acTL" => {
                return Err(Error::unsupported_format(
                    "animated PNG is not supported as a still image source",
                ));
            }
            b"iCCP" => has_icc = true,
            b"sRGB" => has_srgb = true,
            b"gAMA" if data.len() == 4 => {
                gamma = Some(u32::from_be_bytes(data.try_into().unwrap()));
            }
            b"cHRM" if data.len() == 32 => {
                chromaticities = Some(
                    data.chunks_exact(4)
                        .map(|value| u32::from_be_bytes(value.try_into().unwrap()))
                        .collect::<Vec<_>>(),
                );
            }
            b"IDAT" => break,
            _ => {}
        }
        offset = end;
    }

    if has_icc || has_srgb {
        return Ok(());
    }
    if gamma.is_some_and(|gamma| gamma != SRGB_GAMMA) {
        return Err(Error::unsupported_profile(
            "untagged PNG declares a non-sRGB gamma; embed an sRGB or Display P3 ICC profile",
        ));
    }
    if chromaticities
        .as_deref()
        .is_some_and(|chromaticities| chromaticities != SRGB_CHROMATICITIES)
    {
        return Err(Error::unsupported_profile(
            "untagged PNG declares non-sRGB chromaticities; embed an sRGB or Display P3 ICC profile",
        ));
    }
    Ok(())
}

fn unsupported_profile(profile: &ColorProfile, reason: &str) -> Error {
    let description = profile
        .description
        .as_ref()
        .map(|description| format!("{description:?}"))
        .unwrap_or_else(|| format!("{:?}", profile.color_space));
    Error::unsupported_profile(format!(
        "{description:?} is not supported: {reason}; supported input profiles are sRGB, Display P3, and grayscale sRGB"
    ))
}

fn rgb_trc_matches_srgb(profile: &ColorProfile) -> bool {
    let reference = ColorProfile::new_srgb();
    let Some(reference) = reference
        .red_trc
        .as_ref()
        .and_then(|curve| curve.make_linear_evaluator().ok())
    else {
        return false;
    };

    [&profile.red_trc, &profile.green_trc, &profile.blue_trc]
        .into_iter()
        .all(|curve| {
            curve
                .as_ref()
                .is_some_and(|curve| trc_matches(curve, reference.as_ref()))
        })
}

fn gray_trc_matches_srgb(profile: &ColorProfile) -> bool {
    let reference = ColorProfile::new_srgb();
    let Some(reference_curve) = reference.red_trc.as_ref() else {
        return false;
    };
    let Ok(reference) = reference_curve.make_linear_evaluator() else {
        return false;
    };
    profile
        .gray_trc
        .as_ref()
        .is_some_and(|curve| trc_matches(curve, reference.as_ref()))
}

fn trc_matches(curve: &ToneReprCurve, reference: &dyn ToneCurveEvaluator) -> bool {
    let Ok(candidate) = curve.make_linear_evaluator() else {
        return false;
    };
    TRANSFER_SAMPLES.into_iter().all(|sample| {
        (candidate.evaluate_value(sample) - reference.evaluate_value(sample)).abs()
            <= TRANSFER_TOLERANCE
    })
}

fn matrices_match(left: &Matrix3d, right: &Matrix3d) -> bool {
    left.v
        .into_iter()
        .flatten()
        .zip(right.v.into_iter().flatten())
        .all(|(left, right)| (left - right).abs() <= COLORANT_TOLERANCE)
}

fn to_working_image(
    image: DynamicImage,
    space: EncodedColorSpace,
    associated_alpha: bool,
) -> Result<Image> {
    let matrix = space.linear_to_rec2020();
    match image {
        DynamicImage::ImageLuma8(image) => {
            convert_u8_buffer(image, 1, true, associated_alpha, &matrix)
        }
        DynamicImage::ImageLumaA8(image) => {
            convert_u8_buffer(image, 2, true, associated_alpha, &matrix)
        }
        DynamicImage::ImageRgb8(image) => {
            convert_u8_buffer(image, 3, false, associated_alpha, &matrix)
        }
        DynamicImage::ImageRgba8(image) => {
            convert_u8_buffer(image, 4, false, associated_alpha, &matrix)
        }
        DynamicImage::ImageLuma16(image) => {
            convert_u16_buffer(image, 1, true, associated_alpha, &matrix)
        }
        DynamicImage::ImageLumaA16(image) => {
            convert_u16_buffer(image, 2, true, associated_alpha, &matrix)
        }
        DynamicImage::ImageRgb16(image) => {
            convert_u16_buffer(image, 3, false, associated_alpha, &matrix)
        }
        DynamicImage::ImageRgba16(image) => {
            convert_u16_buffer(image, 4, false, associated_alpha, &matrix)
        }
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => Err(
            Error::unsupported_format("32-bit floating-point encoded images are not supported"),
        ),
        _ => Err(Error::unsupported_format(
            "encoded image pixel layout is not supported",
        )),
    }
}

fn convert_u8_buffer<P>(
    image: image::ImageBuffer<P, Vec<u8>>,
    channels: usize,
    gray: bool,
    associated_alpha: bool,
    matrix: &Matrix3d,
) -> Result<Image>
where
    P: image::Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();
    convert_u8(
        image.into_raw(),
        width,
        height,
        channels,
        gray,
        associated_alpha,
        matrix,
    )
}

fn convert_u16_buffer<P>(
    image: image::ImageBuffer<P, Vec<u16>>,
    channels: usize,
    gray: bool,
    associated_alpha: bool,
    matrix: &Matrix3d,
) -> Result<Image>
where
    P: image::Pixel<Subpixel = u16>,
{
    let (width, height) = image.dimensions();
    convert_u16(
        image.into_raw(),
        width,
        height,
        channels,
        gray,
        associated_alpha,
        matrix,
    )
}

fn convert_u8(
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    channels: usize,
    gray: bool,
    associated_alpha: bool,
    matrix: &Matrix3d,
) -> Result<Image> {
    let mut rgba = Vec::with_capacity(pixels.len() / channels * 4);
    for pixel in pixels.chunks_exact(channels) {
        let has_alpha = channels == 2 || channels == 4;
        let alpha = if has_alpha {
            f32::from(pixel[pixel.len() - 1]) / 255.0
        } else {
            1.0
        };
        let linear = [
            srgb_decode(unassociate(
                f32::from(pixel[0]) / 255.0,
                alpha,
                associated_alpha,
            )),
            srgb_decode(if gray {
                unassociate(f32::from(pixel[0]) / 255.0, alpha, associated_alpha)
            } else {
                unassociate(f32::from(pixel[1]) / 255.0, alpha, associated_alpha)
            }),
            srgb_decode(if gray {
                unassociate(f32::from(pixel[0]) / 255.0, alpha, associated_alpha)
            } else {
                unassociate(f32::from(pixel[2]) / 255.0, alpha, associated_alpha)
            }),
        ];
        append_working_pixel(&mut rgba, linear, has_alpha, alpha, matrix);
    }
    Image::new(width, height, rgba)
}

fn convert_u16(
    pixels: Vec<u16>,
    width: u32,
    height: u32,
    channels: usize,
    gray: bool,
    associated_alpha: bool,
    matrix: &Matrix3d,
) -> Result<Image> {
    let mut rgba = Vec::with_capacity(pixels.len() / channels * 4);
    for pixel in pixels.chunks_exact(channels) {
        let has_alpha = channels == 2 || channels == 4;
        let alpha = if has_alpha {
            f32::from(pixel[pixel.len() - 1]) / 65535.0
        } else {
            1.0
        };
        let linear = [
            srgb_decode(unassociate(
                f32::from(pixel[0]) / 65535.0,
                alpha,
                associated_alpha,
            )),
            srgb_decode(if gray {
                unassociate(f32::from(pixel[0]) / 65535.0, alpha, associated_alpha)
            } else {
                unassociate(f32::from(pixel[1]) / 65535.0, alpha, associated_alpha)
            }),
            srgb_decode(if gray {
                unassociate(f32::from(pixel[0]) / 65535.0, alpha, associated_alpha)
            } else {
                unassociate(f32::from(pixel[2]) / 65535.0, alpha, associated_alpha)
            }),
        ];
        append_working_pixel(&mut rgba, linear, has_alpha, alpha, matrix);
    }
    Image::new(width, height, rgba)
}

fn unassociate(value: f32, alpha: f32, associated: bool) -> f32 {
    if associated && alpha > 0.0 {
        (value / alpha).min(1.0)
    } else if associated {
        0.0
    } else {
        value
    }
}

fn append_working_pixel(
    rgba: &mut Vec<f32>,
    linear: [f32; 3],
    has_alpha: bool,
    alpha: f32,
    matrix: &Matrix3d,
) {
    let linear = linear.map(f64::from);
    rgba.extend_from_slice(&[
        (matrix.v[0][0] * linear[0] + matrix.v[0][1] * linear[1] + matrix.v[0][2] * linear[2])
            as f32,
        (matrix.v[1][0] * linear[0] + matrix.v[1][1] * linear[1] + matrix.v[1][2] * linear[2])
            as f32,
        (matrix.v[2][0] * linear[0] + matrix.v[2][1] * linear[1] + matrix.v[2][2] * linear[2])
            as f32,
        if has_alpha { alpha } else { 1.0 },
    ]);
}

fn srgb_decode(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn format_name(format: ImageFormat) -> String {
    match format {
        ImageFormat::Jpeg => "JPEG".to_string(),
        ImageFormat::Png => "PNG".to_string(),
        ImageFormat::Tiff => "TIFF".to_string(),
        format => format!("{:?}", format),
    }
}

fn image_error(error: ImageError) -> Error {
    match error {
        ImageError::Unsupported(error) => Error::unsupported_format(error),
        error @ ImageError::Limits(_) => Error::decode_limit(format!(
            "{DECODER_NAME}: encoded image exceeds decoder allocation limits: {error}"
        )),
        error => Error::decode(format!("{DECODER_NAME}: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ExtendedColorType, ImageEncoder};
    use sha2::Digest;
    use std::io::Cursor;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

    fn encode_png(
        pixels: &[u8],
        width: u32,
        height: u32,
        color: ExtendedColorType,
        icc: Option<Vec<u8>>,
    ) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
        if let Some(icc) = icc {
            encoder.set_icc_profile(icc).unwrap();
        }
        encoder.write_image(pixels, width, height, color).unwrap();
        bytes.into_inner()
    }

    fn temp_path(extension: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "calotype-encoded-test-{}-{}.{}",
            std::process::id(),
            NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed),
            extension
        ))
    }

    fn encode_jpeg_with_orientation(orientation: u16) -> Vec<u8> {
        let pixels = [
            255_u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255,
        ];
        let mut bytes = Cursor::new(Vec::new());
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95)
            .write_image(&pixels, 3, 2, ExtendedColorType::Rgb8)
            .unwrap();
        let mut jpeg = bytes.into_inner();

        let mut exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0".to_vec();
        exif.extend_from_slice(&[0x12, 0x01, 3, 0, 1, 0, 0, 0]);
        exif.extend_from_slice(&orientation.to_le_bytes());
        exif.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        let mut segment = vec![0xff, 0xe1];
        segment.extend_from_slice(&((exif.len() + 2) as u16).to_be_bytes());
        segment.extend_from_slice(&exif);
        jpeg.splice(2..2, segment);
        jpeg
    }

    fn make_tiff_icc_profile_spec_compliant(bytes: &mut [u8]) {
        assert_eq!(&bytes[..4], b"II*\0");
        let ifd = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let entries = u16::from_le_bytes(bytes[ifd..ifd + 2].try_into().unwrap()) as usize;
        for index in 0..entries {
            let entry = ifd + 2 + index * 12;
            if u16::from_le_bytes(bytes[entry..entry + 2].try_into().unwrap()) == 34_675 {
                bytes[entry + 2..entry + 4].copy_from_slice(&7_u16.to_le_bytes());
                return;
            }
        }
        panic!("TIFF fixture has no ICC profile tag");
    }

    #[test]
    fn content_decoding_preserves_sixteen_bit_precision_and_alpha() {
        let pixels = [0_u16, 32768, 65535, 16384];
        let bytes = encode_png(
            bytemuck::cast_slice(&pixels),
            1,
            1,
            ExtendedColorType::Rgba16,
            None,
        );
        let photo = decode(&bytes, "sha256:test".to_string(), ImageFormat::Png).unwrap();
        let image = photo.image();
        assert_eq!(image.pixels().len(), 4);
        assert!(
            image.pixels()[1] > 0.207 && image.pixels()[1] < 0.209,
            "{:?}",
            image.pixels()
        );
        assert!((image.pixels()[3] - 0.25).abs() < 1.0e-5);
    }

    #[test]
    fn embedded_srgb_and_display_p3_profiles_are_recognized() {
        for (profile, expected_p3) in [
            (ColorProfile::new_srgb(), false),
            (ColorProfile::new_display_p3(), true),
        ] {
            let icc = profile.encode().unwrap();
            let (space, embedded) = resolve_color_space(Some(&icc), ImageFormat::Png).unwrap();
            assert!(embedded);
            assert_eq!(matches!(space, EncodedColorSpace::DisplayP3), expected_p3);
        }
    }

    #[test]
    fn unsupported_embedded_profile_fails_explicitly() {
        let icc = ColorProfile::new_adobe_rgb().encode().unwrap();
        let error = match resolve_color_space(Some(&icc), ImageFormat::Png) {
            Ok(_) => panic!("Adobe RGB must not be accepted"),
            Err(error) => error,
        };
        assert!(matches!(error, Error::UnsupportedProfile(_)));
    }

    #[test]
    fn embedded_profile_is_preserved_in_source_identity() {
        let icc = ColorProfile::new_display_p3().encode().unwrap();
        let bytes = encode_png(&[255, 0, 0, 255], 1, 1, ExtendedColorType::Rgba8, Some(icc));
        let photo = decode(&bytes, "sha256:test".to_string(), ImageFormat::Png).unwrap();
        assert_eq!(photo.color_profile(), "display-p3");
        assert_eq!(
            photo.source_identity().profile.kind,
            "embedded-icc-display-p3"
        );
        assert_eq!(photo.camera_make(), None);
    }

    #[test]
    fn grayscale_and_tiff_inputs_use_the_same_working_path() {
        let gray = encode_png(&[128], 1, 1, ExtendedColorType::L8, None);
        let photo = decode(&gray, "sha256:gray".to_string(), ImageFormat::Png).unwrap();
        let image = photo.image();
        assert!((image.pixels()[0] - image.pixels()[1]).abs() < 1.0e-6);
        assert!((image.pixels()[1] - image.pixels()[2]).abs() < 1.0e-6);
        assert!((image.pixels()[0] - 0.2158).abs() < 0.001);

        let mut tiff = Cursor::new(Vec::new());
        let mut encoder = image::codecs::tiff::TiffEncoder::new(&mut tiff);
        encoder
            .set_icc_profile(ColorProfile::new_srgb().encode().unwrap())
            .unwrap();
        encoder
            .write_image(&[255, 0, 0], 1, 1, ExtendedColorType::Rgb8)
            .unwrap();
        let mut tiff = tiff.into_inner();
        make_tiff_icc_profile_spec_compliant(&mut tiff);
        let photo = decode(&tiff, "sha256:tiff".to_string(), ImageFormat::Tiff).unwrap();
        assert_eq!(photo.format(), "TIFF");
        assert_eq!(photo.color_profile(), "srgb");
    }

    #[test]
    fn photo_open_falls_back_to_tagged_tiff_after_rawler_rejects_it() {
        let mut tiff = Cursor::new(Vec::new());
        let mut encoder = image::codecs::tiff::TiffEncoder::new(&mut tiff);
        encoder
            .set_icc_profile(ColorProfile::new_display_p3().encode().unwrap())
            .unwrap();
        encoder
            .write_image(&[255, 0, 0], 1, 1, ExtendedColorType::Rgb8)
            .unwrap();
        let mut tiff = tiff.into_inner();
        make_tiff_icc_profile_spec_compliant(&mut tiff);
        let path = temp_path("tiff");
        std::fs::write(&path, &tiff).unwrap();
        let photo = Photo::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(photo.format(), "TIFF");
        assert_eq!(photo.color_profile(), "display-p3");
        assert_eq!((photo.width(), photo.height()), (1, 1));
    }

    #[test]
    fn tiff_associated_alpha_is_unpremultiplied_before_transfer() {
        let mut tiff = Cursor::new(Vec::new());
        {
            let mut encoder = tiff::encoder::TiffEncoder::new(&mut tiff).unwrap();
            let mut image = encoder
                .new_image::<tiff::encoder::colortype::RGBA8>(1, 1)
                .unwrap();
            image
                .encoder()
                .write_tag(
                    tiff::tags::Tag::IccProfile,
                    ColorProfile::new_srgb().encode().unwrap().as_slice(),
                )
                .unwrap();
            image
                .encoder()
                .write_tag(tiff::tags::Tag::ExtraSamples, &[1_u16][..])
                .unwrap();
            image.write_data(&[128, 0, 0, 128]).unwrap();
        }
        let mut tiff = tiff.into_inner();
        make_tiff_icc_profile_spec_compliant(&mut tiff);
        let metadata = tiff_metadata(&tiff).unwrap();
        assert!(metadata.associated_alpha);

        let matrix = EncodedColorSpace::Srgb.linear_to_rec2020();
        let associated = decode(&tiff, "sha256:tiff-alpha".to_string(), ImageFormat::Tiff).unwrap();
        let straight = convert_u8(vec![128, 0, 0, 128], 1, 1, 4, false, false, &matrix).unwrap();
        assert!(
            associated.image().pixels()[0] > 0.62,
            "{:?}",
            associated.image().pixels()
        );
        assert!(straight.pixels()[0] < 0.14, "{:?}", straight.pixels());
        assert!((associated.image().pixels()[3] - 128.0 / 255.0).abs() < 1.0e-6);
    }

    #[test]
    fn encoded_orientation_and_extension_conflict_use_content() {
        let bytes = encode_jpeg_with_orientation(6);
        let path = temp_path("ARW");
        std::fs::write(&path, &bytes).unwrap();
        let photo = Photo::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(photo.format(), "JPEG");
        assert_eq!((photo.width(), photo.height()), (2, 3));
        assert_eq!(photo.orientation(), Some(6));
        assert_eq!(
            photo.source_hash(),
            format!("sha256:{:x}", sha2::Sha256::digest(&bytes))
        );
    }
}
