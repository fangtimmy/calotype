//! Core graph evaluation and GPU rendering.

mod color;
mod encoded;
mod error;
mod graph;
mod graph_schema;
mod raw;
mod render;
mod source;

pub use error::{Error, Result};
pub use graph::{
    BlackWhitePointSettings, BrushMaskSettings, BrushStroke, ColorRangeMaskSettings, ColorSpace,
    ColorWheelSettings, Graph, LinearGradientMaskSettings, LuminanceRangeMaskSettings,
    MaskBlurSettings, MaskCombineOp, MaskId, NodeId, RadialMaskSettings, SelectiveColorSettings,
    ThreeWayGradeSettings,
};
pub use raw::Photo;
pub use render::{
    AdapterInfo, AnalysisDiagnostics, AnalysisOptions, AnalysisPatch, DEFAULT_ANALYSIS_BINS,
    DEFAULT_VECTORSCOPE_SIZE, DEFAULT_WAVEFORM_LEVELS, DEFAULT_WAVEFORM_WIDTH, Engine,
    ExecutionMode, Frame, FrameStats, GpuCapabilities, ImageAnalysis, MAX_ANALYSIS_BINS,
    MAX_ANALYSIS_ELEMENTS, MAX_ANALYSIS_PATCHES, MAX_VECTORSCOPE_SIZE, MAX_WAVEFORM_DIMENSION,
    MaskAnalysis, PatchStatistics, RenderDiagnostics, ResamplingPolicy, RgbFrame,
};
