use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use image::{DynamicImage, ImageDecoder, ImageReader};
use sha2::{Digest, Sha256};

use crate::encoded::{DECODER_NAME, DECODER_VERSION};
use crate::{Error, Result};

pub const RASTER_MASK_FORMAT_VERSION: u32 = 1;
pub const MAX_RASTER_MASK_FILE_BYTES: usize = 256 * 1024 * 1024;
const MAX_RASTER_MASK_WORKING_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const RASTER_MASK_WORKING_BYTES_PER_PIXEL: u64 = 32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaskInterpretation {
    Grayscale,
    Alpha,
}

impl MaskInterpretation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Grayscale => "grayscale",
            Self::Alpha => "alpha",
        }
    }

    pub fn from_name(value: &str) -> Option<Self> {
        match value {
            "grayscale" => Some(Self::Grayscale),
            "alpha" => Some(Self::Alpha),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RasterMask {
    id: String,
    format: String,
    width: u32,
    height: u32,
    orientation: u16,
    interpretation: MaskInterpretation,
    coverage: Vec<f32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RasterMaskDescriptor {
    pub id: String,
    pub format_version: u32,
    pub format: String,
    pub decoder: String,
    pub decoder_version: String,
    pub width: u32,
    pub height: u32,
    pub orientation: u16,
    pub interpretation: MaskInterpretation,
}

impl RasterMask {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = std::fs::File::open(path)?;
        let mut bytes = Vec::new();
        file.by_ref()
            .take(MAX_RASTER_MASK_FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_RASTER_MASK_FILE_BYTES {
            return Err(Error::mask(format!(
                "raster mask file exceeds the {MAX_RASTER_MASK_FILE_BYTES}-byte limit"
            )));
        }
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_RASTER_MASK_FILE_BYTES {
            return Err(Error::mask(format!(
                "raster mask data exceeds the {MAX_RASTER_MASK_FILE_BYTES}-byte limit"
            )));
        }
        if bytes.is_empty() {
            return Err(Error::mask("raster mask data is empty"));
        }

        let reader = ImageReader::new(BufReader::new(Cursor::new(bytes)))
            .with_guessed_format()
            .map_err(|error| {
                Error::mask(format!("failed to inspect raster mask format: {error}"))
            })?;
        let format = reader
            .format()
            .ok_or_else(|| Error::mask("raster mask format is unsupported or ambiguous"))?;
        let mut decoder = reader
            .into_decoder()
            .map_err(|error| Error::mask(format!("failed to decode raster mask: {error}")))?;
        let decoded_dimensions = decoder.dimensions();
        let decoded_pixel_count = validate_decoded_dimensions(decoded_dimensions)?;
        let orientation = decoder
            .orientation()
            .map_err(|error| {
                Error::mask(format!("failed to read raster mask orientation: {error}"))
            })?
            .to_exif();
        let mut image = DynamicImage::from_decoder(decoder)
            .map_err(|error| Error::mask(format!("failed to decode raster mask: {error}")))?;
        image.apply_orientation(
            image::metadata::Orientation::from_exif(orientation)
                .unwrap_or(image::metadata::Orientation::NoTransforms),
        );

        let interpretation = if image.color().has_alpha() {
            MaskInterpretation::Alpha
        } else if !image.color().has_color() {
            MaskInterpretation::Grayscale
        } else {
            return Err(Error::mask(
                "raster mask must be grayscale, grayscale-alpha, or RGB/RGBA with an alpha channel",
            ));
        };

        let width = image.width();
        let height = image.height();
        let pixel_count = decoded_pixel_count;
        if u64::from(width) * u64::from(height) != pixel_count as u64 {
            return Err(Error::mask(
                "raster mask orientation changed the decoded pixel count",
            ));
        }
        let coverage = match interpretation {
            MaskInterpretation::Alpha => image
                .to_rgba32f()
                .pixels()
                .map(|pixel| pixel[3].clamp(0.0, 1.0))
                .collect::<Vec<_>>(),
            MaskInterpretation::Grayscale => image
                .to_luma32f()
                .pixels()
                .map(|pixel| pixel[0].clamp(0.0, 1.0))
                .collect::<Vec<_>>(),
        };
        if coverage.len() != pixel_count {
            return Err(Error::mask(
                "decoded raster mask coverage length is invalid",
            ));
        }

        let format = format!("{format:?}").to_ascii_uppercase();
        let id = semantic_id(
            bytes,
            width,
            height,
            orientation.into(),
            interpretation,
            &format,
        );
        Ok(Self {
            id,
            format,
            width,
            height,
            orientation: orientation.into(),
            interpretation,
            coverage,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn format(&self) -> &str {
        &self.format
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn orientation(&self) -> u16 {
        self.orientation
    }

    pub fn interpretation(&self) -> MaskInterpretation {
        self.interpretation
    }

    pub(crate) fn coverage(&self) -> &[f32] {
        &self.coverage
    }

    pub(crate) fn descriptor(&self) -> RasterMaskDescriptor {
        RasterMaskDescriptor {
            id: self.id.clone(),
            format_version: RASTER_MASK_FORMAT_VERSION,
            format: self.format.clone(),
            decoder: DECODER_NAME.to_string(),
            decoder_version: DECODER_VERSION.to_string(),
            width: self.width,
            height: self.height,
            orientation: self.orientation,
            interpretation: self.interpretation,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        width: u32,
        height: u32,
        interpretation: MaskInterpretation,
        coverage: Vec<f32>,
    ) -> Self {
        assert_eq!(coverage.len(), width as usize * height as usize);
        let mut identity = Vec::with_capacity(coverage.len() * 4);
        for value in &coverage {
            identity.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        let id = semantic_id(&identity, width, height, 1, interpretation, "TEST");
        Self {
            id,
            format: "TEST".to_string(),
            width,
            height,
            orientation: 1,
            interpretation,
            coverage,
        }
    }
}

fn validate_decoded_dimensions((width, height): (u32, u32)) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(Error::mask("raster mask dimensions must be positive"));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| Error::mask("raster mask dimensions overflow address space"))?;
    let working_bytes = pixels
        .checked_mul(RASTER_MASK_WORKING_BYTES_PER_PIXEL)
        .ok_or_else(|| Error::mask("raster mask working-set size overflow"))?;
    if working_bytes > MAX_RASTER_MASK_WORKING_BYTES {
        return Err(Error::mask(format!(
            "decoded {width}x{height} raster mask requires an estimated {working_bytes} bytes of working memory; limit is {MAX_RASTER_MASK_WORKING_BYTES}"
        )));
    }
    usize::try_from(pixels)
        .map_err(|_| Error::mask("raster mask dimensions overflow address space"))
}

fn semantic_id(
    bytes: &[u8],
    width: u32,
    height: u32,
    orientation: u16,
    interpretation: MaskInterpretation,
    format: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"calotype raster mask\0");
    hasher.update(RASTER_MASK_FORMAT_VERSION.to_le_bytes());
    hasher.update(width.to_le_bytes());
    hasher.update(height.to_le_bytes());
    hasher.update(orientation.to_le_bytes());
    hasher.update(interpretation.name().as_bytes());
    hasher.update(decoder_identity().as_bytes());
    hasher.update(format.as_bytes());
    hasher.update(b"\0");
    hasher.update(bytes);
    format!("sha256:{:x}", hasher.finalize())
}

fn decoder_identity() -> String {
    format!("{DECODER_NAME} {DECODER_VERSION}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(
        width: u32,
        height: u32,
        color_type: u8,
        rows: &[&[u8]],
        exif: Option<&[u8]>,
    ) -> Vec<u8> {
        fn chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
            let mut output = Vec::new();
            output.extend_from_slice(&(data.len() as u32).to_be_bytes());
            output.extend_from_slice(kind);
            output.extend_from_slice(data);
            output.extend_from_slice(&(crc32(&[kind, data].concat())).to_be_bytes());
            output
        }
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = u32::MAX;
            for byte in data {
                crc ^= u32::from(*byte);
                for _ in 0..8 {
                    crc = if crc & 1 != 0 {
                        (crc >> 1) ^ 0xedb8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            !crc
        }
        fn zlib_store(data: &[u8]) -> Vec<u8> {
            let mut output = vec![0x78, 0x01];
            for (index, chunk) in data.chunks(65_535).enumerate() {
                let last = index == data.len().div_ceil(65_535).saturating_sub(1);
                output.push(u8::from(last));
                let length = chunk.len() as u16;
                output.extend_from_slice(&length.to_le_bytes());
                output.extend_from_slice(&(!length).to_le_bytes());
                output.extend_from_slice(chunk);
            }
            let mut a = 1_u32;
            let mut b = 0_u32;
            for byte in data {
                a = (a + u32::from(*byte)) % 65_521;
                b = (b + a) % 65_521;
            }
            output.extend_from_slice(&((b << 16) | a).to_be_bytes());
            output
        }

        let mut header = Vec::new();
        header.extend_from_slice(&width.to_be_bytes());
        header.extend_from_slice(&height.to_be_bytes());
        header.extend_from_slice(&[8, color_type, 0, 0, 0]);
        let mut raw = Vec::new();
        for row in rows {
            raw.push(0);
            raw.extend_from_slice(row);
        }
        let mut chunks = vec![b"\x89PNG\r\n\x1a\n".to_vec(), chunk(b"IHDR", &header)];
        if let Some(exif) = exif {
            chunks.push(chunk(b"eXIf", exif));
        }
        chunks.push(chunk(b"IDAT", &zlib_store(&raw)));
        chunks.push(chunk(b"IEND", &[]));
        chunks.concat()
    }

    #[test]
    fn grayscale_and_alpha_masks_have_distinct_interpretations_and_ids() {
        let gray = RasterMask::from_bytes(&png(2, 1, 0, &[&[32, 224]], None)).unwrap();
        assert_eq!(gray.interpretation(), MaskInterpretation::Grayscale);
        assert_eq!(gray.coverage()[0], 32.0 / 255.0);
        assert!((gray.coverage()[1] - 224.0 / 255.0).abs() < 1.0e-6);

        let rgba =
            RasterMask::from_bytes(&png(2, 1, 6, &[&[200, 10, 10, 0, 10, 200, 10, 255]], None))
                .unwrap();
        assert_eq!(rgba.interpretation(), MaskInterpretation::Alpha);
        assert_eq!(rgba.coverage(), &[0.0, 1.0]);
        assert_ne!(gray.id(), rgba.id());
    }

    #[test]
    fn rgb_without_alpha_is_rejected() {
        let error = RasterMask::from_bytes(&png(1, 1, 2, &[&[12, 34, 56]], None)).unwrap_err();
        assert!(matches!(error, Error::Mask(message) if message.contains("alpha")));
    }

    #[test]
    fn same_mask_bytes_have_a_stable_content_id() {
        let bytes = png(2, 1, 0, &[&[32, 224]], None);
        let first = RasterMask::from_bytes(&bytes).unwrap();
        let second = RasterMask::from_bytes(&bytes).unwrap();
        assert_eq!(first.id(), second.id());
        assert!(!first.id().contains("png"));
    }

    #[test]
    fn exif_orientation_is_applied_before_coverage_extraction() {
        let exif = [
            b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 18, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mask = RasterMask::from_bytes(&png(2, 1, 0, &[&[32, 224]], Some(&exif))).unwrap();
        assert_eq!((mask.width(), mask.height()), (1, 2));
        assert_eq!(mask.orientation(), 6);
        assert!((mask.coverage()[0] - 32.0 / 255.0).abs() < 1.0e-6);
        assert!((mask.coverage()[1] - 224.0 / 255.0).abs() < 1.0e-6);
    }

    #[test]
    fn decoded_working_set_is_bounded_before_image_allocation() {
        assert!(validate_decoded_dimensions((0, 1)).is_err());
        let error = validate_decoded_dimensions((20_000, 20_000)).unwrap_err();
        assert!(matches!(error, Error::Mask(message) if message.contains("working memory")));
    }
}
