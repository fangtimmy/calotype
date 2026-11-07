//! Core graph evaluation and GPU rendering.

// The workspace targets Rust 1.89, where this newer Clippy suggestion is not
// part of the accepted gate. Keep the existing slice checks unchanged for now.
#![allow(unknown_lints)]
#![allow(clippy::chunks_exact_to_as_chunks)]

mod color;
mod encoded;
mod error;
#[cfg(test)]
mod fuzz;
mod geometry;
mod graph;
mod graph_schema;
mod lut;
mod raster_mask;
mod raw;
#[cfg(test)]
mod references;
mod render;
mod source;

pub use error::{Error, Result};
pub use geometry::{CropSettings, RotateSettings, ScaleSettings};
pub use graph::{
    BUILTIN_COLOR_PROFILE, BUILTIN_COLOR_PROFILE_VERSION, BlackWhiteMixSettings,
    BlackWhitePointSettings, BlendMode, BrushMaskSettings, BrushStroke, ColorRangeMaskSettings,
    ColorSpace, ColorWheelSettings, DEFAULT_BLACK_WHITE_MIX_WEIGHTS, DitherMode,
    EdgeAwareDenoiseSettings, GamutMapping, GaussianBlurSettings, Graph, HUE_BAND_COUNT,
    HueBandSettings, LinearGradientMaskSettings, LocalContrastSettings, LuminanceRangeMaskSettings,
    MAX_EDGE_DENOISE_SIGMA, MAX_RGB_CURVE_POINTS, MAX_SPATIAL_SIGMA, MaskBlurSettings,
    MaskCombineOp, MaskId, NodeId, OklchAdjustSettings, OutputSettings, RadialMaskSettings,
    RgbCurveSettings, SelectiveColorSettings, ThreeWayGradeSettings, ToneZone,
};
pub use lut::{
    CUBE_FORMAT_VERSION, Lut, LutDimension, MAX_CUBE_FILE_BYTES, MAX_LUT_1D_SIZE, MAX_LUT_3D_SIZE,
};
pub use raster_mask::{
    MAX_RASTER_MASK_FILE_BYTES, MaskInterpretation, RASTER_MASK_FORMAT_VERSION, RasterMask,
};
pub use raw::Photo;
pub use render::{
    AdapterInfo, AnalysisDiagnostics, AnalysisOptions, AnalysisPatch, DEFAULT_ANALYSIS_BINS,
    DEFAULT_VECTORSCOPE_SIZE, DEFAULT_WAVEFORM_LEVELS, DEFAULT_WAVEFORM_WIDTH, Engine,
    ExecutionMode, Frame, FrameStats, GpuCapabilities, ImageAnalysis, MAX_ANALYSIS_BINS,
    MAX_ANALYSIS_ELEMENTS, MAX_ANALYSIS_PATCHES, MAX_VECTORSCOPE_SIZE, MAX_WAVEFORM_DIMENSION,
    MaskAnalysis, PatchStatistics, RenderDiagnostics, ResamplingPolicy, RgbFrame,
};
