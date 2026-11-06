use std::fmt;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{Error, Result};

#[cfg(test)]
static NEXT_IMAGE_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct Image {
    #[cfg(test)]
    id: u64,
    width: u32,
    height: u32,
    pixels: Vec<f32>,
}

impl Image {
    pub(crate) fn new(width: u32, height: u32, pixels: Vec<f32>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| Error::decode("decoded image dimensions overflow address space"))?;
        if pixels.len() != expected {
            return Err(Error::decode(format!(
                "decoded image has {} values; expected {expected}",
                pixels.len()
            )));
        }
        Ok(Self {
            #[cfg(test)]
            id: NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed),
            width,
            height,
            pixels,
        })
    }

    pub(crate) fn width(&self) -> u32 {
        self.width
    }

    #[cfg(test)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn height(&self) -> u32 {
        self.height
    }

    pub(crate) fn pixels(&self) -> &[f32] {
        &self.pixels
    }
}

impl fmt::Debug for Image {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Image")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
pub(crate) fn synthetic_pattern(width: u32, height: u32) -> Vec<u16> {
    synthetic_pattern_region(width, height, 0, 0, width, height)
}

pub(crate) fn synthetic_pattern_region(
    canvas_width: u32,
    canvas_height: u32,
    origin_x: u32,
    origin_y: u32,
    width: u32,
    height: u32,
) -> Vec<u16> {
    let mut pixels = vec![0_u16; width as usize * height as usize * 4];

    for y in 0..height {
        for x in 0..width {
            let u = ((origin_x + x) as f32 + 0.5) / canvas_width as f32;
            let v = ((origin_y + y) as f32 + 0.5) / canvas_height as f32;
            let rgb = pattern_color(u, v);
            let offset = ((y as usize * width as usize) + x as usize) * 4;

            pixels[offset] = unorm16(rgb[0]);
            pixels[offset + 1] = unorm16(rgb[1]);
            pixels[offset + 2] = unorm16(rgb[2]);
            pixels[offset + 3] = u16::MAX;
        }
    }

    pixels
}

fn pattern_color(u: f32, v: f32) -> [f32; 3] {
    if v < 0.2 {
        return [u, u, u];
    }

    if v < 0.42 {
        let bars = [
            [1.0, 0.05, 0.05],
            [0.05, 1.0, 0.05],
            [0.05, 0.05, 1.0],
            [0.05, 0.8, 0.8],
            [0.8, 0.05, 0.8],
            [0.8, 0.8, 0.05],
        ];
        return bars[((u * bars.len() as f32) as usize).min(bars.len() - 1)];
    }

    if v < 0.82 {
        let columns = 8;
        let rows = 4;
        let column = ((u * columns as f32) as usize).min(columns - 1);
        let row = (((v - 0.42) / 0.4 * rows as f32) as usize).min(rows - 1);
        let index = row * columns + column;
        let hue = index as f32 / (columns * rows) as f32;
        return hsv_to_rgb(
            hue,
            0.72,
            0.2 + 0.8 * (index % rows) as f32 / (rows - 1) as f32,
        );
    }

    let lift = (v - 0.82) / 0.18;
    [
        (1.0 - u) * (1.0 - lift) + 0.05 * u,
        u * (1.0 - lift) + 0.05 * lift,
        lift * 0.9 + 0.03,
    ]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = h * 6.0;
    let sector = h6.floor();
    let f = h6 - sector;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));

    match sector as i32 % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

fn unorm16(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * u16::MAX as f32).round() as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_has_expected_shape_and_alpha() {
        let pixels = synthetic_pattern(10, 8);
        assert_eq!(pixels.len(), 10 * 8 * 4);
        assert!(pixels.chunks_exact(4).all(|pixel| pixel[3] == u16::MAX));
    }

    #[test]
    fn images_have_unique_ids() {
        let first = Image::new(1, 1, vec![0.0; 4]).unwrap();
        let second = Image::new(1, 1, vec![0.0; 4]).unwrap();
        assert_ne!(first.id(), second.id());
    }
}
