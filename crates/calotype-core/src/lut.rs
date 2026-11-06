use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::{ColorSpace, Error, Result};

pub const CUBE_FORMAT_VERSION: u32 = 1;
pub const MAX_CUBE_FILE_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_LUT_1D_SIZE: u32 = 65_536;
pub const MAX_LUT_3D_SIZE: u32 = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LutDimension {
    OneD,
    ThreeD,
}

impl LutDimension {
    pub fn name(self) -> &'static str {
        match self {
            Self::OneD => "1d",
            Self::ThreeD => "3d",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Lut {
    id: String,
    color_space: ColorSpace,
    dimension: LutDimension,
    size: u32,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    data: Vec<[f32; 3]>,
}

#[derive(Clone, Debug)]
pub(crate) struct LutDescriptor {
    pub id: String,
    pub format_version: u32,
    pub color_space: ColorSpace,
    pub dimension: LutDimension,
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
}

impl Lut {
    pub fn from_cube(path: impl AsRef<Path>, color_space: ColorSpace) -> Result<Self> {
        let mut file = std::fs::File::open(path)?;
        let mut bytes = Vec::new();
        file.by_ref()
            .take(MAX_CUBE_FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_CUBE_FILE_BYTES {
            return Err(Error::lut(format!(
                "LUT file exceeds the {MAX_CUBE_FILE_BYTES}-byte limit"
            )));
        }
        Self::from_cube_bytes(&bytes, color_space)
    }

    pub fn from_cube_bytes(bytes: &[u8], color_space: ColorSpace) -> Result<Self> {
        if bytes.len() > MAX_CUBE_FILE_BYTES {
            return Err(Error::lut(format!(
                "LUT data exceeds the {MAX_CUBE_FILE_BYTES}-byte limit"
            )));
        }
        let text = std::str::from_utf8(bytes)
            .map_err(|error| Error::lut(format!("LUT is not valid UTF-8: {error}")))?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);

        let mut dimension = None;
        let mut size = 0_u32;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut data = Vec::new();
        let mut saw_data = false;

        for (index, raw_line) in text.lines().enumerate() {
            let line_number = index + 1;
            let line = raw_line.split('#').next().unwrap_or_default().trim();
            if line.is_empty() {
                continue;
            }
            let mut fields = line.split_whitespace();
            let first = fields.next().expect("non-empty line has a field");
            match first.to_ascii_uppercase().as_str() {
                "TITLE" => {
                    if saw_data {
                        return Err(Error::lut(format!(
                            "LUT title must appear before table data (line {line_number})"
                        )));
                    }
                }
                "LUT_1D_SIZE" => {
                    if dimension.is_some() || saw_data {
                        return Err(Error::lut(format!(
                            "LUT dimension must be declared exactly once before data (line {line_number})"
                        )));
                    }
                    size = parse_size(fields, line_number)?;
                    if !(2..=MAX_LUT_1D_SIZE).contains(&size) {
                        return Err(Error::lut(format!(
                            "1D LUT size must be between 2 and {MAX_LUT_1D_SIZE} (line {line_number})"
                        )));
                    }
                    dimension = Some(LutDimension::OneD);
                    data.reserve_exact(size as usize);
                }
                "LUT_3D_SIZE" => {
                    if dimension.is_some() || saw_data {
                        return Err(Error::lut(format!(
                            "LUT dimension must be declared exactly once before data (line {line_number})"
                        )));
                    }
                    size = parse_size(fields, line_number)?;
                    if !(2..=MAX_LUT_3D_SIZE).contains(&size) {
                        return Err(Error::lut(format!(
                            "3D LUT size must be between 2 and {MAX_LUT_3D_SIZE} (line {line_number})"
                        )));
                    }
                    dimension = Some(LutDimension::ThreeD);
                    data.reserve_exact((size as usize).pow(3));
                }
                "DOMAIN_MIN" => {
                    if saw_data {
                        return Err(Error::lut(format!(
                            "LUT domain must appear before table data (line {line_number})"
                        )));
                    }
                    domain_min = parse_triplet(fields, line_number)?;
                }
                "DOMAIN_MAX" => {
                    if saw_data {
                        return Err(Error::lut(format!(
                            "LUT domain must appear before table data (line {line_number})"
                        )));
                    }
                    domain_max = parse_triplet(fields, line_number)?;
                }
                _ => {
                    let values = parse_triplet(std::iter::once(first).chain(fields), line_number)?;
                    if dimension.is_none() {
                        return Err(Error::lut(format!(
                            "LUT table data appears before a size declaration (line {line_number})"
                        )));
                    }
                    let expected = expected_entries(dimension.unwrap(), size);
                    if data.len() >= expected {
                        return Err(Error::lut(format!(
                            "LUT contains more than {expected} table entries (line {line_number})"
                        )));
                    }
                    data.push([values[0], values[1], values[2]]);
                    saw_data = true;
                }
            }
        }

        let dimension = dimension.ok_or_else(|| {
            Error::lut("LUT must declare LUT_1D_SIZE or LUT_3D_SIZE before table data")
        })?;
        let expected = expected_entries(dimension, size);
        if data.len() != expected {
            return Err(Error::lut(format!(
                "{} LUT declares {expected} entries but contains {}",
                dimension.name(),
                data.len()
            )));
        }
        for channel in 0..3 {
            if !domain_min[channel].is_finite()
                || !domain_max[channel].is_finite()
                || domain_max[channel] <= domain_min[channel]
            {
                return Err(Error::lut(format!(
                    "LUT domain channel {channel} must have finite max greater than min"
                )));
            }
        }

        Ok(Self {
            id: semantic_id(bytes, color_space),
            color_space,
            dimension,
            size,
            domain_min,
            domain_max,
            data,
        })
    }

    pub fn identity_1d(size: u32, color_space: ColorSpace) -> Result<Self> {
        if !(2..=MAX_LUT_1D_SIZE).contains(&size) {
            return Err(Error::lut(format!(
                "1D LUT size must be between 2 and {MAX_LUT_1D_SIZE}"
            )));
        }
        let data = (0..size)
            .map(|index| {
                let value = index as f32 / (size - 1) as f32;
                [value; 3]
            })
            .collect::<Vec<_>>();
        Self::from_data(
            color_space,
            LutDimension::OneD,
            size,
            [0.0; 3],
            [1.0; 3],
            data,
        )
    }

    pub fn identity_3d(size: u32, color_space: ColorSpace) -> Result<Self> {
        if !(2..=MAX_LUT_3D_SIZE).contains(&size) {
            return Err(Error::lut(format!(
                "3D LUT size must be between 2 and {MAX_LUT_3D_SIZE}"
            )));
        }
        let mut data = Vec::with_capacity((size as usize).pow(3));
        for blue in 0..size {
            for green in 0..size {
                for red in 0..size {
                    data.push([
                        red as f32 / (size - 1) as f32,
                        green as f32 / (size - 1) as f32,
                        blue as f32 / (size - 1) as f32,
                    ]);
                }
            }
        }
        Self::from_data(
            color_space,
            LutDimension::ThreeD,
            size,
            [0.0; 3],
            [1.0; 3],
            data,
        )
    }

    fn from_data(
        color_space: ColorSpace,
        dimension: LutDimension,
        size: u32,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        data: Vec<[f32; 3]>,
    ) -> Result<Self> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(color_space.name().as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(dimension.name().as_bytes());
        bytes.extend_from_slice(&size.to_le_bytes());
        for value in domain_min.into_iter().chain(domain_max) {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        for value in &data {
            for channel in value {
                bytes.extend_from_slice(&channel.to_bits().to_le_bytes());
            }
        }
        Ok(Self {
            id: semantic_id(&bytes, color_space),
            color_space,
            dimension,
            size,
            domain_min,
            domain_max,
            data,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    pub fn dimension(&self) -> LutDimension {
        self.dimension
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    pub fn data(&self) -> &[[f32; 3]] {
        &self.data
    }

    pub(crate) fn gpu_data(&self) -> Vec<[f32; 4]> {
        self.data
            .iter()
            .map(|value| [value[0], value[1], value[2], 1.0])
            .collect()
    }

    pub(crate) fn descriptor(&self) -> LutDescriptor {
        LutDescriptor {
            id: self.id.clone(),
            format_version: CUBE_FORMAT_VERSION,
            color_space: self.color_space,
            dimension: self.dimension,
            size: self.size,
            domain_min: self.domain_min,
            domain_max: self.domain_max,
        }
    }

    pub(crate) fn domain_min(&self) -> [f32; 3] {
        self.domain_min
    }

    pub(crate) fn domain_max(&self) -> [f32; 3] {
        self.domain_max
    }
}

fn parse_size<'a>(mut fields: impl Iterator<Item = &'a str>, line: usize) -> Result<u32> {
    let value = fields
        .next()
        .ok_or_else(|| Error::lut(format!("missing LUT size (line {line})")))?;
    if fields.next().is_some() {
        return Err(Error::lut(format!(
            "LUT size line has extra fields (line {line})"
        )));
    }
    value
        .parse::<u32>()
        .map_err(|_| Error::lut(format!("invalid LUT size {value:?} (line {line})")))
}

fn parse_triplet<'a>(fields: impl Iterator<Item = &'a str>, line: usize) -> Result<[f32; 3]> {
    let values = fields
        .map(|value| parse_finite(value, line))
        .collect::<Result<Vec<_>>>()?;
    if values.len() != 3 {
        return Err(Error::lut(format!(
            "expected three numeric components (line {line})"
        )));
    }
    Ok([values[0], values[1], values[2]])
}

fn parse_finite(value: &str, line: usize) -> Result<f32> {
    let parsed = value.parse::<f32>().map_err(|_| {
        Error::lut(format!(
            "invalid floating-point value {value:?} (line {line})"
        ))
    })?;
    if !parsed.is_finite() {
        return Err(Error::lut(format!(
            "non-finite floating-point value {value:?} (line {line})"
        )));
    }
    Ok(parsed)
}

fn expected_entries(dimension: LutDimension, size: u32) -> usize {
    match dimension {
        LutDimension::OneD => size as usize,
        LutDimension::ThreeD => (size as usize).pow(3),
    }
}

fn semantic_id(bytes: &[u8], color_space: ColorSpace) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"calotype LUT\0");
    hasher.update(CUBE_FORMAT_VERSION.to_le_bytes());
    hasher.update(color_space.name().as_bytes());
    hasher.update(b"\0");
    hasher.update(bytes);
    format!("sha256:{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUBE_1D: &str = r#"
TITLE "identity"
DOMAIN_MIN 0 0 0
DOMAIN_MAX 1 1 1
LUT_1D_SIZE 3
0.0 0.0 0.0
0.5 0.5 0.5
1.0 1.0 1.0
"#;

    #[test]
    fn parses_one_and_three_dimensional_cube_files() {
        let one = Lut::from_cube_bytes(CUBE_1D.as_bytes(), ColorSpace::Rec2020Linear).unwrap();
        assert_eq!(one.dimension(), LutDimension::OneD);
        assert_eq!(one.size(), 3);
        assert_eq!(one.data()[1], [0.5; 3]);

        let identity = Lut::identity_3d(2, ColorSpace::Rec2020Linear).unwrap();
        assert_eq!(identity.dimension(), LutDimension::ThreeD);
        assert_eq!(identity.size(), 2);
        assert_eq!(identity.data().len(), 8);
        assert_eq!(identity.data()[1], [1.0, 0.0, 0.0]);
    }

    #[test]
    fn rejects_malformed_or_unbounded_cube_data() {
        assert!(Lut::from_cube_bytes(b"LUT_1D_SIZE 1\n0 0 0\n", ColorSpace::Srgb).is_err());
        assert!(
            Lut::from_cube_bytes(b"LUT_1D_SIZE 2\n0 0 0\n", ColorSpace::Rec2020Linear).is_err()
        );
        assert!(
            Lut::from_cube_bytes(
                b"LUT_3D_SIZE 2\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n",
                ColorSpace::Rec2020Linear
            )
            .is_ok()
        );
        assert!(Lut::from_cube_bytes(
            b"LUT_3D_SIZE 2\nDOMAIN_MAX 1 1 1\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n",
            ColorSpace::Rec2020Linear
        )
        .is_ok());
        assert!(
            Lut::from_cube_bytes(
                b"LUT_1D_SIZE 2\n0 0 NaN\n1 1 1\n",
                ColorSpace::Rec2020Linear
            )
            .is_err()
        );
    }

    #[test]
    fn identity_is_stable_and_color_space_is_part_of_identity() {
        let first = Lut::identity_3d(4, ColorSpace::Rec2020Linear).unwrap();
        let second = Lut::identity_3d(4, ColorSpace::Rec2020Linear).unwrap();
        let other = Lut::identity_3d(4, ColorSpace::Srgb).unwrap();
        assert_eq!(first.id(), second.id());
        assert_ne!(first.id(), other.id());
    }
}
