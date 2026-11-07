//! Deterministic, bounded fuzz harnesses for untrusted-input boundaries.
//!
//! These tests are not an external fuzzer. They mutate small synthetic seeds
//! with a fixed PRNG and assert that every parser turns malformed input into an
//! error instead of panicking across the Rust/Python boundary. The renderer is
//! intentionally untouched: these tests only exercise parsing and probing.

use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{ColorSpace, Graph};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound.max(1) as u64) as usize
    }
}

fn mutate(rng: &mut Rng, seed: &[u8]) -> Vec<u8> {
    let mut bytes = seed.to_vec();
    if bytes.is_empty() {
        bytes.push(0);
    }
    let operations = rng.below(4) + 1;
    for _ in 0..operations {
        if bytes.is_empty() {
            bytes.push(0);
        }
        match rng.below(4) {
            0 => {
                let length = rng.below(bytes.len() + 1);
                bytes.truncate(length);
            }
            1 => {
                let index = rng.below(bytes.len());
                bytes[index] = rng.next() as u8;
            }
            2 => {
                let index = rng.below(bytes.len() + 1);
                bytes.insert(index, rng.next() as u8);
            }
            _ => {
                let index = rng.below(bytes.len());
                bytes[index] ^= 1 << rng.below(8);
            }
        }
    }
    bytes
}

fn assert_no_panic<R>(label: &str, f: impl FnOnce() -> R) {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    assert!(outcome.is_ok(), "{label} panicked on malformed input");
}

fn tiny_png() -> Vec<u8> {
    let mut bytes = Vec::new();
    image::DynamicImage::new_luma8(1, 1)
        .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
        .expect("test PNG encode");
    bytes
}

fn minimal_graph_json() -> Vec<u8> {
    let mut graph = Graph::new();
    let source = graph.synthetic_pattern(8, 8).unwrap();
    graph.output(source, ColorSpace::Srgb).unwrap();
    graph.canonical_bytes().unwrap()
}

fn minimal_cube() -> &'static [u8] {
    b"TITLE \"test\"\nLUT_1D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n0.0 0.0 0.0\n1.0 1.0 1.0\n"
}

#[test]
fn graph_json_never_panics_on_malformed_documents() {
    let seed = minimal_graph_json();
    let mut rng = Rng::new(0x1101);
    for index in 0..128 {
        let bytes = mutate(&mut rng, &seed);
        let label = format!("graph json variant {index}");
        assert_no_panic(&label, || {
            let _ = crate::graph_schema::from_bytes(&bytes, &[], &[], &[]);
        });
    }
}

#[test]
fn cube_lut_never_panics_on_malformed_tables() {
    let seed = minimal_cube();
    let mut rng = Rng::new(0x1102);
    for index in 0..128 {
        let bytes = mutate(&mut rng, seed);
        let label = format!("cube variant {index}");
        assert_no_panic(&label, || {
            let _ = crate::Lut::from_cube_bytes(&bytes, ColorSpace::Rec2020Linear);
        });
    }
}

#[test]
fn raster_mask_never_panics_on_malformed_images() {
    let seed = tiny_png();
    let mut rng = Rng::new(0x1103);
    for index in 0..128 {
        let bytes = mutate(&mut rng, &seed);
        let label = format!("raster mask variant {index}");
        assert_no_panic(&label, || {
            let _ = crate::RasterMask::from_bytes(&bytes);
        });
    }
}

#[test]
fn encoded_probe_never_panics_on_malformed_png() {
    let seed = tiny_png();
    let mut rng = Rng::new(0x1104);
    for index in 0..64 {
        let bytes = mutate(&mut rng, &seed);
        let label = format!("encoded png variant {index}");
        let hash = format!("sha256:{index:016x}");
        assert_no_panic(&label, || {
            let _ = crate::encoded::decode(&bytes, hash, image::ImageFormat::Png);
        });
    }
}

#[test]
fn file_probe_and_rawler_never_panic_on_garbage() {
    let mut rng = Rng::new(0x1105);
    for _ in 0..64 {
        let mut bytes = Vec::new();
        for _ in 0..rng.below(256) {
            bytes.push(rng.next() as u8);
        }
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "calotype-fuzz-{}-{counter}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        assert_no_panic("raw file probe", || {
            let _ = crate::Photo::open(&path);
        });
        let _ = std::fs::remove_file(&path);
    }
}
