use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::mem::size_of;
use std::path::Path;
use std::sync::{Mutex, mpsc};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use image::ImageEncoder;
use sha2::{Digest, Sha256};
use wgpu::util::DeviceExt;

use crate::color::{linear_to_linear, rec2020_luminance_weights, rec2020_to};
use crate::geometry::{Affine2, transformed_extent};
use crate::graph::{
    BlackWhiteMixSettings, BlendMode, BrushMaskSettings, ColorSpace, DitherMode,
    EdgeAwareDenoiseSettings, GamutMapping, GaussianBlurSettings, Graph, HUE_BAND_COUNT,
    HaloSemantics, HueBandSettings, LocalContrastSettings, MAX_RGB_CURVE_POINTS,
    MAX_TONE_CURVE_POINTS, MaskBlurSettings, MaskCombineOp, MaskId, Node, NodeId,
    OklchAdjustSettings, OutputSettings, RgbCurveSettings, ToneZone,
};
use crate::lut::{Lut, LutDimension};
use crate::source::synthetic_pattern_region;
use crate::{Error, Result};

const COPY_ROW_ALIGNMENT: u32 = 256;
const DEFAULT_TILE_SIZE: u32 = 1024;
const WORKGROUP_X: u32 = 8;
const WORKGROUP_Y: u32 = 8;
const CACHE_SCHEMA_VERSION: u32 = 3;
pub(crate) const COLOR_MATH_VERSION: &str = "calotype-color-math-v2";
const SHADER_MANIFEST: &str = "calotype-shaders-v9+calotype-color-math-v2";
pub const DEFAULT_MEMORY_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;
pub const DEFAULT_ANALYSIS_BINS: u32 = 256;
pub const DEFAULT_WAVEFORM_WIDTH: u32 = 256;
pub const DEFAULT_WAVEFORM_LEVELS: u32 = 256;
pub const DEFAULT_VECTORSCOPE_SIZE: u32 = 256;
pub const MAX_ANALYSIS_BINS: u32 = 1024;
pub const MAX_WAVEFORM_DIMENSION: u32 = 1024;
pub const MAX_VECTORSCOPE_SIZE: u32 = 1024;
pub const MAX_ANALYSIS_PATCHES: usize = 32;
pub const MAX_ANALYSIS_ELEMENTS: u64 = 1_048_576;
pub const ANALYSIS_PERCENTILES: [f64; 3] = [0.01, 0.5, 0.99];

#[derive(Clone, Debug)]
pub struct AdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuCapabilities {
    pub max_texture_dimension_2d: u32,
    pub max_storage_buffer_binding_size: u64,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub rgba32float_storage: bool,
    pub r32float_storage: bool,
    pub rgba8unorm_storage: bool,
    pub rgba32float_filterable: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResamplingPolicy {
    None,
    AreaAverage,
    Procedural,
    Mixed,
}

impl ResamplingPolicy {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::AreaAverage => "area-average",
            Self::Procedural => "procedural",
            Self::Mixed => "mixed",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RenderDiagnostics {
    pub definition_width: u32,
    pub definition_height: u32,
    pub execution_width: u32,
    pub execution_height: u32,
    pub resampling_policy: ResamplingPolicy,
    pub cache_hits: u32,
    pub cache_misses: u32,
    pub cache_evictions: u64,
    pub cache_used_bytes: u64,
    pub cache_budget_bytes: u64,
    pub cache_bypassed: bool,
    pub execution_mode: ExecutionMode,
    pub tile_width: u32,
    pub tile_height: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutionMode {
    FullFrame,
    Tiled,
}

impl ExecutionMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::FullFrame => "full-frame",
            Self::Tiled => "tiled",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct PixelRegion {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl PixelRegion {
    #[cfg(test)]
    fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    fn right(self) -> u32 {
        self.x + self.width
    }

    fn bottom(self) -> u32 {
        self.y + self.height
    }

    fn expand(self, halo: u32, canvas: (u32, u32)) -> Self {
        let x = self.x.saturating_sub(halo);
        let y = self.y.saturating_sub(halo);
        let right = self.right().saturating_add(halo).min(canvas.0);
        let bottom = self.bottom().saturating_add(halo).min(canvas.1);
        Self::new(x, y, right - x, bottom - y)
    }

    fn origin(self) -> [u32; 2] {
        [self.x, self.y]
    }
}

fn maximum_expanded_tile_extent(
    tile_width: u32,
    tile_height: u32,
    halo: u32,
    canvas: (u32, u32),
) -> (u32, u32) {
    (
        tile_width
            .saturating_add(halo.saturating_mul(2))
            .min(canvas.0),
        tile_height
            .saturating_add(halo.saturating_mul(2))
            .min(canvas.1),
    )
}

fn maximum_source_window_extent(
    source: (u32, u32),
    target: (u32, u32),
    target_extent: (u32, u32),
) -> (u32, u32) {
    if source == target {
        return target_extent;
    }

    // The mapped window can shift by less than one source pixel depending on
    // where a tile starts. Add that phase allowance to the extent upper bound.
    let width = (u64::from(target_extent.0) * u64::from(source.0))
        .div_ceil(u64::from(target.0))
        .saturating_add(1)
        .min(u64::from(source.0)) as u32;
    let height = (u64::from(target_extent.1) * u64::from(source.1))
        .div_ceil(u64::from(target.1))
        .saturating_add(1)
        .min(u64::from(source.1)) as u32;
    (width, height)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RenderSchedule {
    FullFrame,
    Tiled { tile_width: u32, tile_height: u32 },
}

impl RenderSchedule {
    fn mode(self) -> ExecutionMode {
        match self {
            Self::FullFrame => ExecutionMode::FullFrame,
            Self::Tiled { .. } => ExecutionMode::Tiled,
        }
    }

    fn tile_size(self, execution: (u32, u32)) -> (u32, u32) {
        match self {
            Self::FullFrame => execution,
            Self::Tiled {
                tile_width,
                tile_height,
            } => (tile_width, tile_height),
        }
    }

    fn regions(self, execution: (u32, u32)) -> Vec<PixelRegion> {
        let (tile_width, tile_height) = self.tile_size(execution);
        let mut regions = Vec::new();
        let mut y = 0;
        while y < execution.1 {
            let height = tile_height.min(execution.1 - y);
            let mut x = 0;
            while x < execution.0 {
                let width = tile_width.min(execution.0 - x);
                regions.push(PixelRegion::new(x, y, width, height));
                x += tile_width;
            }
            y += tile_height;
        }
        regions
    }
}

#[derive(Clone, Copy, Debug)]
struct RenderPlan {
    execution: (u32, u32),
    schedule: RenderSchedule,
    diagnostics: RenderDiagnostics,
}

impl RenderPlan {
    fn new(
        graph: &Graph,
        root: NodeId,
        long_edge: Option<u32>,
        capabilities: &GpuCapabilities,
        memory_budget_bytes: u64,
    ) -> Result<Self> {
        let definition = graph.image_dimensions(root)?;
        let execution = target_dimensions(definition.0, definition.1, long_edge)?;
        validate_render_dimensions(definition, execution)?;
        let resampling_policy = source_resampling_policy(graph, root, definition, execution)?;
        let schedule = choose_schedule(
            graph,
            root,
            definition,
            execution,
            capabilities,
            memory_budget_bytes,
        )?;
        let (tile_width, tile_height) = schedule.tile_size(execution);
        Ok(Self {
            execution,
            schedule,
            diagnostics: RenderDiagnostics {
                definition_width: definition.0,
                definition_height: definition.1,
                execution_width: execution.0,
                execution_height: execution.1,
                resampling_policy,
                cache_hits: 0,
                cache_misses: 0,
                cache_evictions: 0,
                cache_used_bytes: 0,
                cache_budget_bytes: 0,
                cache_bypassed: false,
                execution_mode: schedule.mode(),
                tile_width,
                tile_height,
            },
        })
    }

    fn regions(self) -> Vec<PixelRegion> {
        self.schedule.regions(self.execution)
    }
}

struct ImageAnalysisPlan {
    root: NodeId,
    target_kind: &'static str,
    color_space: ColorSpace,
    encoded: bool,
    output_settings: Option<OutputSettings>,
    definition: (u32, u32),
    execution: (u32, u32),
    resampling_policy: ResamplingPolicy,
    schedule: RenderSchedule,
}

impl ImageAnalysisPlan {
    fn new(
        graph: &Graph,
        node: NodeId,
        long_edge: Option<u32>,
        capabilities: &GpuCapabilities,
        memory_budget_bytes: u64,
    ) -> Result<Self> {
        let (root, target_kind, color_space, output_settings) = match graph.node(node)? {
            Node::Output { input, settings } => {
                (*input, "output", settings.color_space, Some(*settings))
            }
            node_value if node_value.is_image() => {
                (node, "image", graph.image_color_space(node)?, None)
            }
            _ => {
                return Err(Error::analysis(format!(
                    "node {node} is not an image or output node"
                )));
            }
        };
        let definition = graph.image_dimensions(root)?;
        let execution = analysis_target_dimensions(definition, long_edge)?;
        validate_render_dimensions(definition, execution)?;
        let resampling_policy = source_resampling_policy(graph, root, definition, execution)?;
        let encoded = color_space.is_encoded();
        let schedule = choose_schedule(
            graph,
            root,
            definition,
            execution,
            capabilities,
            memory_budget_bytes,
        )?;
        Ok(Self {
            root,
            target_kind,
            color_space,
            encoded,
            output_settings,
            definition,
            execution,
            resampling_policy,
            schedule,
        })
    }

    fn diagnostics(&self) -> AnalysisDiagnostics {
        AnalysisDiagnostics {
            definition_width: self.definition.0,
            definition_height: self.definition.1,
            execution_width: self.execution.0,
            execution_height: self.execution.1,
            resampling_policy: self.resampling_policy,
            analysis_space: if self.color_space.is_encoded() {
                format!("{}-encoded", self.color_space.name())
            } else {
                self.color_space.name().to_string()
            },
        }
    }
}

struct MaskAnalysisPlan {
    root: NodeId,
    mask: MaskId,
    definition: (u32, u32),
    execution: (u32, u32),
    resampling_policy: ResamplingPolicy,
    schedule: RenderSchedule,
}

impl MaskAnalysisPlan {
    fn new(
        graph: &Graph,
        mask: MaskId,
        long_edge: Option<u32>,
        capabilities: &GpuCapabilities,
        memory_budget_bytes: u64,
    ) -> Result<Self> {
        let root = mask.node_id();
        let definition = graph.mask_dimensions(mask)?;
        let execution = analysis_target_dimensions(definition, long_edge)?;
        validate_render_dimensions(definition, execution)?;
        let resampling_policy = source_resampling_policy(graph, root, definition, execution)?;
        let schedule = choose_schedule(
            graph,
            root,
            definition,
            execution,
            capabilities,
            memory_budget_bytes,
        )?;
        Ok(Self {
            root,
            mask,
            definition,
            execution,
            resampling_policy,
            schedule,
        })
    }

    fn diagnostics(&self) -> AnalysisDiagnostics {
        AnalysisDiagnostics {
            definition_width: self.definition.0,
            definition_height: self.definition.1,
            execution_width: self.execution.0,
            execution_height: self.execution.1,
            resampling_policy: self.resampling_policy,
            analysis_space: "mask-coverage".to_string(),
        }
    }
}

struct ScopeLayout {
    rgb_histogram: usize,
    luminance_histogram: usize,
    waveform: usize,
    vectorscope: usize,
    clipping: usize,
    non_finite: usize,
    waveform_len: usize,
    vectorscope_len: usize,
    total: usize,
}

impl ScopeLayout {
    fn new(options: &AnalysisOptions) -> Self {
        let bins = options.bins as usize;
        let waveform_len = options.waveform_width as usize * options.waveform_levels as usize;
        let vectorscope_len = options.vectorscope_size as usize * options.vectorscope_size as usize;
        let rgb_histogram = 0;
        let luminance_histogram = 3 * bins;
        let waveform = luminance_histogram + bins;
        let vectorscope = waveform + waveform_len;
        let clipping = vectorscope + vectorscope_len;
        let non_finite = clipping + 6;
        let total = non_finite + 1;
        Self {
            rgb_histogram,
            luminance_histogram,
            waveform,
            vectorscope,
            clipping,
            non_finite,
            waveform_len,
            vectorscope_len,
            total,
        }
    }
}

fn validate_analysis_options(options: &AnalysisOptions) -> Result<()> {
    if !(4..=MAX_ANALYSIS_BINS).contains(&options.bins) {
        return Err(Error::analysis(format!(
            "analysis bins must be between 4 and {MAX_ANALYSIS_BINS}"
        )));
    }
    for (name, value) in [
        ("waveform_width", options.waveform_width),
        ("waveform_levels", options.waveform_levels),
        ("vectorscope_size", options.vectorscope_size),
    ] {
        if !(2..=MAX_WAVEFORM_DIMENSION).contains(&value) {
            return Err(Error::analysis(format!(
                "{name} must be between 2 and {MAX_WAVEFORM_DIMENSION}"
            )));
        }
    }
    if options.patches.len() > MAX_ANALYSIS_PATCHES {
        return Err(Error::analysis(format!(
            "analysis supports at most {MAX_ANALYSIS_PATCHES} patches"
        )));
    }
    for (index, patch) in options.patches.iter().enumerate() {
        if ![patch.x, patch.y, patch.width, patch.height]
            .iter()
            .all(|value| value.is_finite())
        {
            return Err(Error::analysis(format!(
                "analysis patch {index} coordinates must be finite"
            )));
        }
        if patch.x < 0.0
            || patch.y < 0.0
            || patch.width <= 0.0
            || patch.height <= 0.0
            || patch.x + patch.width > 1.0 + 1.0e-6
            || patch.y + patch.height > 1.0 + 1.0e-6
        {
            return Err(Error::analysis(format!(
                "analysis patch {index} must be a positive normalized rectangle inside [0, 1]"
            )));
        }
    }

    let elements = u64::from(options.bins) * 4
        + u64::from(options.waveform_width) * u64::from(options.waveform_levels)
        + u64::from(options.vectorscope_size) * u64::from(options.vectorscope_size)
        + options.patches.len() as u64 * 13
        + 6;
    if elements > MAX_ANALYSIS_ELEMENTS {
        return Err(Error::analysis(format!(
            "analysis would return {elements} elements, above the {MAX_ANALYSIS_ELEMENTS}-element limit"
        )));
    }
    Ok(())
}

fn analysis_target_dimensions(
    definition: (u32, u32),
    long_edge: Option<u32>,
) -> Result<(u32, u32)> {
    if long_edge == Some(0) {
        return Err(Error::analysis("analysis long_edge must be positive"));
    }
    target_dimensions(definition.0, definition.1, long_edge)
        .map_err(|error| Error::analysis(error.to_string()))
}

fn validate_analysis_pixel_count(execution: (u32, u32)) -> Result<()> {
    let pixels = u64::from(execution.0) * u64::from(execution.1);
    if pixels > u64::from(u32::MAX) {
        return Err(Error::analysis(format!(
            "analysis execution {}x{} has {pixels} pixels, above the uint32 scope-counter limit {}",
            execution.0,
            execution.1,
            u32::MAX
        )));
    }
    Ok(())
}

fn patch_pixel_bounds(patch: &AnalysisPatch, width: u32, height: u32) -> [u32; 4] {
    let min_x = (patch.x * width as f32)
        .floor()
        .clamp(0.0, width.saturating_sub(1) as f32) as u32;
    let min_y = (patch.y * height as f32)
        .floor()
        .clamp(0.0, height.saturating_sub(1) as f32) as u32;
    let max_x = ((patch.x + patch.width) * width as f32)
        .ceil()
        .clamp((min_x + 1) as f32, width as f32) as u32;
    let max_y = ((patch.y + patch.height) * height as f32)
        .ceil()
        .clamp((min_y + 1) as f32, height as f32) as u32;
    [min_x, min_y, max_x, max_y]
}

fn percentile_values(histogram: &[u64], pixel_count: u64, bins: u32) -> [f64; 3] {
    ANALYSIS_PERCENTILES.map(|percentile| {
        let target = percentile * pixel_count as f64;
        let mut cumulative = 0_u64;
        for (index, count) in histogram.iter().enumerate() {
            cumulative += *count;
            if cumulative as f64 >= target {
                return (index as f64 + 0.5) / f64::from(bins);
            }
        }
        1.0 - 0.5 / f64::from(bins)
    })
}

fn luminance_weights(color_space: ColorSpace) -> [f32; 3] {
    match color_space {
        ColorSpace::Rec2020Linear => [0.262_7, 0.677_998, 0.059_302],
        ColorSpace::Srgb | ColorSpace::SrgbLinear => [0.212_673, 0.715_152, 0.072_175],
        ColorSpace::DisplayP3 | ColorSpace::DisplayP3Linear => [0.228_975, 0.691_739, 0.079_287],
    }
}

pub struct Engine {
    renderer: GpuRenderer,
}

impl Engine {
    pub fn new() -> Result<Self> {
        Self::with_memory_budget(DEFAULT_MEMORY_BUDGET_BYTES)
    }

    pub fn with_memory_budget(memory_budget_bytes: u64) -> Result<Self> {
        if memory_budget_bytes == 0 {
            return Err(Error::render("memory budget must be positive"));
        }
        Ok(Self {
            renderer: GpuRenderer::new(memory_budget_bytes)?,
        })
    }

    pub fn adapter_info(&self) -> &AdapterInfo {
        &self.renderer.adapter_info
    }

    pub fn capabilities(&self) -> &GpuCapabilities {
        &self.renderer.capabilities
    }

    pub fn memory_budget_bytes(&self) -> u64 {
        self.renderer
            .cache
            .lock()
            .map_or(0, |cache| cache.budget_bytes)
    }

    pub fn cache_used_bytes(&self) -> u64 {
        self.renderer
            .cache
            .lock()
            .map_or(0, |cache| cache.used_bytes)
    }

    pub fn render(&self, graph: &Graph, output: NodeId, long_edge: Option<u32>) -> Result<Frame> {
        self.render_with_cache(graph, output, long_edge, true)
    }

    pub fn render_with_cache(
        &self,
        graph: &Graph,
        output: NodeId,
        long_edge: Option<u32>,
        cache_enabled: bool,
    ) -> Result<Frame> {
        self.renderer
            .render(graph, output, long_edge, cache_enabled)
    }

    pub fn analyze_image(
        &self,
        graph: &Graph,
        node: NodeId,
        options: &AnalysisOptions,
        long_edge: Option<u32>,
    ) -> Result<ImageAnalysis> {
        self.renderer.analyze_image(graph, node, options, long_edge)
    }

    pub fn analyze_mask(
        &self,
        graph: &Graph,
        mask: MaskId,
        options: &AnalysisOptions,
        long_edge: Option<u32>,
    ) -> Result<MaskAnalysis> {
        self.renderer.analyze_mask(graph, mask, options, long_edge)
    }
}

pub struct Frame {
    width: u32,
    height: u32,
    color_space: ColorSpace,
    pixels: Vec<u8>,
    render_time_ms: f64,
    diagnostics: RenderDiagnostics,
}

#[derive(Clone, Copy, Debug)]
pub struct FrameStats {
    pub width: u32,
    pub height: u32,
    pub color_space: ColorSpace,
    pub channel_min: [u8; 3],
    pub channel_max: [u8; 3],
    pub mean_luminance: f64,
    pub low_clipping_percent: f64,
    pub high_clipping_percent: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct AnalysisPatch {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Clone, Debug)]
pub struct AnalysisOptions {
    pub bins: u32,
    pub waveform_width: u32,
    pub waveform_levels: u32,
    pub vectorscope_size: u32,
    pub patches: Vec<AnalysisPatch>,
}

impl Default for AnalysisOptions {
    fn default() -> Self {
        Self {
            bins: DEFAULT_ANALYSIS_BINS,
            waveform_width: DEFAULT_WAVEFORM_WIDTH,
            waveform_levels: DEFAULT_WAVEFORM_LEVELS,
            vectorscope_size: DEFAULT_VECTORSCOPE_SIZE,
            patches: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct AnalysisDiagnostics {
    pub definition_width: u32,
    pub definition_height: u32,
    pub execution_width: u32,
    pub execution_height: u32,
    pub resampling_policy: ResamplingPolicy,
    pub analysis_space: String,
}

#[derive(Clone, Debug)]
pub struct PatchStatistics {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub pixel_count: u64,
    pub rgb_mean: [f64; 3],
    pub rgb_min: [f64; 3],
    pub rgb_max: [f64; 3],
    pub luminance_mean: f64,
    pub luminance_min: f64,
    pub luminance_max: f64,
}

#[derive(Clone, Debug)]
pub struct ImageAnalysis {
    pub target_kind: &'static str,
    pub diagnostics: AnalysisDiagnostics,
    pub bins: u32,
    pub pixel_count: u64,
    pub rgb_histogram: Vec<u64>,
    pub luminance_histogram: Vec<u64>,
    pub low_clipping_counts: [u64; 3],
    pub high_clipping_counts: [u64; 3],
    pub low_clipping_percent: [f64; 3],
    pub high_clipping_percent: [f64; 3],
    pub percentile_levels: [f64; 3],
    pub rgb_percentiles: [[f64; 3]; 3],
    pub luminance_percentiles: [f64; 3],
    pub waveform_width: u32,
    pub waveform_levels: u32,
    pub waveform: Vec<u64>,
    pub vectorscope_size: u32,
    pub vectorscope: Vec<u64>,
    pub patches: Vec<PatchStatistics>,
    pub analysis_time_ms: f64,
}

#[derive(Clone, Debug)]
pub struct MaskAnalysis {
    pub diagnostics: AnalysisDiagnostics,
    pub bins: u32,
    pub pixel_count: u64,
    pub coverage_min: f64,
    pub coverage_max: f64,
    pub coverage_mean: f64,
    pub coverage_histogram: Vec<u64>,
    pub analysis_time_ms: f64,
}

#[derive(Clone, Debug)]
pub struct RgbFrame {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl Frame {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    pub fn render_time_ms(&self) -> f64 {
        self.render_time_ms
    }

    pub fn diagnostics(&self) -> RenderDiagnostics {
        self.diagnostics
    }

    pub fn stats(&self) -> FrameStats {
        let weights = rec2020_luminance_weights(self.color_space);
        let luminance_lut: [[f32; 256]; 3] =
            weights.map(|weight| std::array::from_fn(|value| weight * srgb_decode(value as u8)));
        let mut channel_min = [u8::MAX; 3];
        let mut channel_max = [0_u8; 3];
        let mut luminance_sum = 0.0_f64;
        let mut low_clipping = 0_u64;
        let mut high_clipping = 0_u64;
        let mut pixel_count = 0_u64;

        for pixel in self.pixels.chunks_exact(4) {
            pixel_count += 1;
            luminance_sum += (luminance_lut[0][pixel[0] as usize]
                + luminance_lut[1][pixel[1] as usize]
                + luminance_lut[2][pixel[2] as usize]) as f64;

            for channel in 0..3 {
                let value = pixel[channel];
                channel_min[channel] = channel_min[channel].min(value);
                channel_max[channel] = channel_max[channel].max(value);
                low_clipping += u64::from(value == 0);
                high_clipping += u64::from(value == u8::MAX);
            }
        }

        let channel_samples = pixel_count * 3;
        FrameStats {
            width: self.width,
            height: self.height,
            color_space: self.color_space,
            channel_min,
            channel_max,
            mean_luminance: luminance_sum / pixel_count as f64,
            low_clipping_percent: low_clipping as f64 / channel_samples as f64 * 100.0,
            high_clipping_percent: high_clipping as f64 / channel_samples as f64 * 100.0,
        }
    }

    pub fn to_rgb8(&self, max_edge: Option<u32>) -> Result<RgbFrame> {
        let (width, height) = target_dimensions(self.width, self.height, max_edge)?;
        let pixels = if (width, height) == (self.width, self.height) {
            self.pixels
                .chunks_exact(4)
                .flat_map(|pixel| pixel[..3].iter().copied())
                .collect()
        } else {
            resample_rgb8(&self.pixels, self.width, self.height, width, height)
        };
        Ok(RgbFrame {
            width,
            height,
            pixels,
        })
    }

    pub fn save(&self, path: impl AsRef<Path>, quality: u8) -> Result<()> {
        let path = path.as_ref();
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase);

        match extension.as_deref() {
            Some("png") => {
                let file = std::io::BufWriter::new(std::fs::File::create(path)?);
                let mut encoder = image::codecs::png::PngEncoder::new(file);
                encoder
                    .set_icc_profile(self.icc_profile()?)
                    .map_err(|error| Error::render(format!("PNG ICC profile failed: {error}")))?;
                encoder.write_image(
                    &self.pixels,
                    self.width,
                    self.height,
                    image::ExtendedColorType::Rgba8,
                )?;
            }
            Some("jpg" | "jpeg") => {
                let mut rgb = Vec::with_capacity(self.width as usize * self.height as usize * 3);
                for pixel in self.pixels.chunks_exact(4) {
                    rgb.extend_from_slice(&pixel[..3]);
                }

                let file = std::fs::File::create(path)?;
                let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(
                    std::io::BufWriter::new(file),
                    quality.clamp(1, 100),
                );
                encoder
                    .set_icc_profile(self.icc_profile()?)
                    .map_err(|error| Error::render(format!("JPEG ICC profile failed: {error}")))?;
                encoder.encode(
                    &rgb,
                    self.width,
                    self.height,
                    image::ExtendedColorType::Rgb8,
                )?;
            }
            _ => {
                return Err(Error::render(
                    "unsupported output extension; use .png, .jpg, or .jpeg",
                ));
            }
        }

        Ok(())
    }

    fn icc_profile(&self) -> Result<Vec<u8>> {
        encode_icc_profile(self.color_space)
    }
}

impl RgbFrame {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}

#[derive(Clone)]
struct PatchAccumulator {
    count: u64,
    sum: [f64; 4],
    minimum: [f64; 4],
    maximum: [f64; 4],
}

impl Default for PatchAccumulator {
    fn default() -> Self {
        Self {
            count: 0,
            sum: [0.0; 4],
            minimum: [f64::INFINITY; 4],
            maximum: [f64::NEG_INFINITY; 4],
        }
    }
}

impl PatchAccumulator {
    const STRIDE: usize = 13;

    fn add_partials(&mut self, partials: &[u32]) {
        for partial in partials.chunks_exact(Self::STRIDE) {
            let sample_count = u64::from(partial[0]);
            if sample_count == 0 {
                continue;
            }
            self.count += sample_count;
            for value in 0..4 {
                self.sum[value] += f64::from(f32::from_bits(partial[value + 1]));
                self.minimum[value] =
                    self.minimum[value].min(f64::from(f32::from_bits(partial[value + 5])));
                self.maximum[value] =
                    self.maximum[value].max(f64::from(f32::from_bits(partial[value + 9])));
            }
        }
    }

    fn finish(self, index: usize, patch: &AnalysisPatch) -> Result<PatchStatistics> {
        if self.count == 0 {
            return Err(Error::analysis(format!(
                "analysis patch {index} selected no pixels"
            )));
        }
        Ok(PatchStatistics {
            x: patch.x,
            y: patch.y,
            width: patch.width,
            height: patch.height,
            pixel_count: self.count,
            rgb_mean: [
                self.sum[0] / self.count as f64,
                self.sum[1] / self.count as f64,
                self.sum[2] / self.count as f64,
            ],
            rgb_min: [self.minimum[0], self.minimum[1], self.minimum[2]],
            rgb_max: [self.maximum[0], self.maximum[1], self.maximum[2]],
            luminance_mean: self.sum[3] / self.count as f64,
            luminance_min: self.minimum[3],
            luminance_max: self.maximum[3],
        })
    }
}

struct MaskTileTotals {
    count: u64,
    sum: f64,
    minimum: f64,
    maximum: f64,
    histogram: Vec<u32>,
}

struct GpuRenderer {
    _instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: AdapterInfo,
    capabilities: GpuCapabilities,
    downsample: Kernel,
    exposure: Kernel,
    color_matrix: Kernel,
    contrast: Kernel,
    log_tone_curve: Kernel,
    black_white_point: Kernel,
    tone_zone: Kernel,
    rgb_curve: Kernel,
    oklch_adjust: Kernel,
    hue_bands: Kernel,
    black_white_mix: Kernel,
    gaussian_blur: Kernel,
    local_contrast: Kernel,
    edge_aware_denoise: Kernel,
    image_geometry: Kernel,
    three_way_grade: Kernel,
    selective_color: Kernel,
    luminance_range_mask: Kernel,
    linear_gradient_mask: Kernel,
    radial_mask: Kernel,
    color_range_mask: Kernel,
    brush_mask: Kernel,
    mask_blur: Kernel,
    mask_resample: Kernel,
    mask_geometry: Kernel,
    mask_combine: Kernel,
    blend: Kernel,
    lut: Kernel,
    color_convert: Kernel,
    opacity: Kernel,
    composite: Kernel,
    masked_exposure: Kernel,
    output: Kernel,
    scope: Kernel,
    patch_stats: Kernel,
    mask_analysis: Kernel,
    cache: Mutex<RenderCache>,
    gpu_luts: Mutex<HashMap<String, GpuLut>>,
    #[cfg(test)]
    allocations: Mutex<Vec<TextureAllocation>>,
    #[cfg(test)]
    readbacks: Mutex<Vec<ReadbackAllocation>>,
}

#[cfg(test)]
#[derive(Clone, Debug)]
struct TextureAllocation {
    label: String,
    width: u32,
    height: u32,
}

#[cfg(test)]
#[derive(Clone, Debug)]
struct ReadbackAllocation {
    label: String,
    bytes: u64,
}

struct GpuLut {
    buffer: wgpu::Buffer,
    dimension: LutDimension,
    size: u32,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
}

impl GpuCapabilities {
    fn query(adapter: &wgpu::Adapter) -> Result<Self> {
        let limits = adapter.limits();
        let rgba32float = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba32Float);
        let r32float = adapter.get_texture_format_features(wgpu::TextureFormat::R32Float);
        let rgba8unorm = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba8Unorm);
        require_format_usages(
            "Rgba32Float",
            rgba32float,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST,
        )?;
        require_format_usages(
            "R32Float",
            r32float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        )?;
        require_format_usages("Rgba8Unorm", rgba8unorm, required_rgba8unorm_usages())?;
        let capabilities = Self {
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: limits.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: limits.max_compute_workgroup_size_z,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            rgba32float_storage: rgba32float
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING),
            r32float_storage: r32float
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING),
            rgba8unorm_storage: rgba8unorm
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING),
            rgba32float_filterable: rgba32float
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE),
        };
        capabilities.validate_required()?;
        Ok(capabilities)
    }

    fn validate_required(&self) -> Result<()> {
        if self.max_texture_dimension_2d == 0 {
            return Err(Error::capability(
                "adapter reports a zero 2D texture dimension limit",
            ));
        }
        if self.max_compute_workgroup_size_x < WORKGROUP_X
            || self.max_compute_workgroup_size_y < WORKGROUP_Y
            || self.max_compute_workgroup_size_z < 1
            || self.max_compute_invocations_per_workgroup < WORKGROUP_X * WORKGROUP_Y
        {
            return Err(Error::capability(format!(
                "adapter compute workgroup limits are insufficient for the {WORKGROUP_X}x{WORKGROUP_Y} shader workgroup"
            )));
        }
        if self.max_compute_workgroups_per_dimension == 0 {
            return Err(Error::capability(
                "adapter does not support compute dispatch groups",
            ));
        }
        if !self.rgba32float_storage {
            return Err(Error::capability(
                "adapter does not support Rgba32Float storage textures required for scene-linear image processing",
            ));
        }
        if !self.r32float_storage {
            return Err(Error::capability(
                "adapter does not support R32Float storage textures required for typed masks",
            ));
        }
        if !self.rgba8unorm_storage {
            return Err(Error::capability(
                "adapter does not support Rgba8Unorm storage textures required for output encoding",
            ));
        }
        Ok(())
    }

    fn dispatch_fits(&self, width: u32, height: u32) -> bool {
        let (dispatch_x, dispatch_y) = workgroups(width, height, WORKGROUP_X, WORKGROUP_Y);
        dispatch_x <= self.max_compute_workgroups_per_dimension
            && dispatch_y <= self.max_compute_workgroups_per_dimension
    }

    fn texture_fits(&self, width: u32, height: u32) -> bool {
        width <= self.max_texture_dimension_2d && height <= self.max_texture_dimension_2d
    }
}

fn required_rgba8unorm_usages() -> wgpu::TextureUsages {
    wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::STORAGE_BINDING
        | wgpu::TextureUsages::COPY_SRC
}

fn require_format_usages(
    format: &str,
    features: wgpu::TextureFormatFeatures,
    required: wgpu::TextureUsages,
) -> Result<()> {
    let missing = required.difference(features.allowed_usages);
    if missing.is_empty() {
        Ok(())
    } else {
        Err(Error::capability(format!(
            "adapter does not support required {format} texture usages: {missing:?}"
        )))
    }
}

impl GpuRenderer {
    fn new(memory_budget_bytes: u64) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|error| Error::render(format!("no suitable GPU adapter: {error}")))?;

        let info = adapter.get_info();
        let adapter_info = AdapterInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: if info.driver_info.is_empty() {
                info.driver
            } else {
                info.driver_info
            },
        };
        let capabilities = GpuCapabilities::query(&adapter)?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("calotype device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|error| {
            Error::capability(format!(
                "failed to create a GPU device with the adapter's reported limits: {error}"
            ))
        })?;

        let downsample = Kernel::downsample(&device);
        let exposure = Kernel::exposure(&device);
        let color_matrix = Kernel::color_matrix(&device);
        let contrast = Kernel::contrast(&device);
        let log_tone_curve = Kernel::log_tone_curve(&device);
        let black_white_point = Kernel::black_white_point(&device);
        let tone_zone = Kernel::tone_zone(&device);
        let rgb_curve = Kernel::rgb_curve(&device);
        let oklch_adjust = Kernel::oklch_adjust(&device);
        let hue_bands = Kernel::hue_bands(&device);
        let black_white_mix = Kernel::black_white_mix(&device);
        let gaussian_blur = Kernel::gaussian_blur(&device);
        let local_contrast = Kernel::local_contrast(&device);
        let edge_aware_denoise = Kernel::edge_aware_denoise(&device);
        let image_geometry = Kernel::image_geometry(&device);
        let three_way_grade = Kernel::three_way_grade(&device);
        let selective_color = Kernel::selective_color(&device);
        let luminance_range_mask = Kernel::luminance_range_mask(&device);
        let linear_gradient_mask = Kernel::linear_gradient_mask(&device);
        let radial_mask = Kernel::radial_mask(&device);
        let color_range_mask = Kernel::color_range_mask(&device);
        let brush_mask = Kernel::brush_mask(&device);
        let mask_blur = Kernel::mask_blur(&device);
        let mask_resample = Kernel::mask_resample(&device);
        let mask_geometry = Kernel::mask_geometry(&device);
        let mask_combine = Kernel::mask_combine(&device);
        let blend = Kernel::blend(&device);
        let lut = Kernel::lut(&device);
        let color_convert = Kernel::color_convert(&device);
        let opacity = Kernel::opacity(&device);
        let composite = Kernel::composite(&device);
        let masked_exposure = Kernel::masked_exposure(&device);
        let output = Kernel::output(&device);
        let scope = Kernel::scope(&device);
        let patch_stats = Kernel::patch_stats(&device);
        let mask_analysis = Kernel::mask_analysis(&device);

        Ok(Self {
            _instance: instance,
            device,
            queue,
            adapter_info,
            capabilities,
            downsample,
            exposure,
            color_matrix,
            contrast,
            log_tone_curve,
            black_white_point,
            tone_zone,
            rgb_curve,
            oklch_adjust,
            hue_bands,
            black_white_mix,
            gaussian_blur,
            local_contrast,
            edge_aware_denoise,
            image_geometry,
            three_way_grade,
            selective_color,
            luminance_range_mask,
            linear_gradient_mask,
            radial_mask,
            color_range_mask,
            brush_mask,
            mask_blur,
            mask_resample,
            mask_geometry,
            mask_combine,
            blend,
            lut,
            color_convert,
            opacity,
            composite,
            masked_exposure,
            output,
            scope,
            patch_stats,
            mask_analysis,
            cache: Mutex::new(RenderCache::new(memory_budget_bytes)),
            gpu_luts: Mutex::new(HashMap::new()),
            #[cfg(test)]
            allocations: Mutex::new(Vec::new()),
            #[cfg(test)]
            readbacks: Mutex::new(Vec::new()),
        })
    }

    fn render(
        &self,
        graph: &Graph,
        output: NodeId,
        long_edge: Option<u32>,
        cache_enabled: bool,
    ) -> Result<Frame> {
        let started = Instant::now();
        let (input, output_settings) = graph.output_settings(output)?;
        let memory_budget_bytes = self
            .cache
            .lock()
            .map_err(|_| Error::render("render cache lock is poisoned"))?
            .budget_bytes;
        let plan = RenderPlan::new(
            graph,
            input,
            long_edge,
            &self.capabilities,
            memory_budget_bytes,
        )?;
        let (width, height) = plan.execution;
        let mut pixels = vec![0_u8; width as usize * height as usize * 4];
        let mut cache_hits = 0_u32;
        let mut cache_misses = 0_u32;
        let mut cache_evictions = 0_u64;
        let mut cache_diagnostics = None;

        for region in plan.regions() {
            let mut context = RenderContext::new(
                graph,
                input,
                plan.execution,
                region,
                plan.schedule,
                &self.cache,
                cache_enabled,
            )?;
            let output_image = match context.lookup(output, CacheKind::Encoded, region)? {
                Some(CachedResource::Encoded(image)) => image,
                Some(_) => {
                    return Err(Error::render(
                        "encoded output cache returned a non-encoded resource",
                    ));
                }
                None => {
                    let input_image = self.evaluate_image(&mut context, input, region)?;
                    if (input_image.origin, input_image.width, input_image.height)
                        != (region.origin(), region.width, region.height)
                    {
                        return Err(Error::render(format!(
                            "graph produced origin {:?} at {}x{}; expected origin {:?} at {}x{}",
                            input_image.origin,
                            input_image.width,
                            input_image.height,
                            region.origin(),
                            region.width,
                            region.height
                        )));
                    }
                    let image = self.encode_output(
                        &input_image,
                        output_settings,
                        region,
                        "encoded output",
                    )?;
                    let key = context.cache_key(output, CacheKind::Encoded, region)?;
                    context.store(
                        &key,
                        CachedResource::Encoded(image.clone()),
                        texture_bytes(region.width, region.height, 4)?,
                    )?;
                    image
                }
            };

            self.read_encoded_tile(&output_image, region, width, &mut pixels)?;
            let diagnostics = context.cache_diagnostics();
            cache_hits = cache_hits.saturating_add(diagnostics.cache_hits);
            cache_misses = cache_misses.saturating_add(diagnostics.cache_misses);
            cache_evictions = cache_evictions.saturating_add(diagnostics.cache_evictions);
            cache_diagnostics = Some(diagnostics);
        }

        let cache_diagnostics = cache_diagnostics.ok_or_else(|| {
            Error::render("render plan produced no tiles for a positive-size image")
        })?;
        let diagnostics = plan.diagnostics.with_cache(CacheDiagnostics {
            cache_hits,
            cache_misses,
            cache_evictions,
            cache_used_bytes: cache_diagnostics.cache_used_bytes,
            cache_budget_bytes: cache_diagnostics.cache_budget_bytes,
            cache_bypassed: cache_diagnostics.cache_bypassed,
        });

        Ok(Frame {
            width,
            height,
            color_space: output_settings.color_space,
            pixels,
            render_time_ms: started.elapsed().as_secs_f64() * 1000.0,
            diagnostics,
        })
    }

    fn read_encoded_tile(
        &self,
        image: &GpuImage,
        region: PixelRegion,
        frame_width: u32,
        pixels: &mut [u8],
    ) -> Result<()> {
        if (image.origin, image.width, image.height)
            != (region.origin(), region.width, region.height)
        {
            return Err(Error::render(format!(
                "encoded output tile has origin {:?} at {}x{}; expected origin {:?} at {}x{}",
                image.origin,
                image.width,
                image.height,
                region.origin(),
                region.width,
                region.height
            )));
        }
        let padded_bytes_per_row = region
            .width
            .checked_mul(4)
            .map(|row| row.div_ceil(COPY_ROW_ALIGNMENT) * COPY_ROW_ALIGNMENT)
            .ok_or_else(|| Error::render("output row size overflow"))?;
        let buffer_size = u64::from(padded_bytes_per_row) * u64::from(region.height);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output tile readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("output tile readback"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &image.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(region.height),
                },
            },
            extent(region.width, region.height),
        );
        let submission = self.queue.submit(Some(encoder.finish()));
        #[cfg(test)]
        self.record_readback("encoded output", buffer_size);

        let slice = readback.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|error| Error::render(format!("GPU readback poll failed: {error}")))?;
        receiver
            .recv()
            .map_err(|error| Error::render(format!("GPU readback callback failed: {error}")))?
            .map_err(|error| Error::render(format!("GPU buffer mapping failed: {error}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| Error::render(format!("mapped range unavailable: {error}")))?;
        let tile_row_bytes = region.width as usize * 4;
        let frame_row_bytes = frame_width as usize * 4;
        for row in 0..region.height as usize {
            let source_start = row * padded_bytes_per_row as usize;
            let target_start = (region.y as usize + row) * frame_row_bytes + region.x as usize * 4;
            pixels[target_start..target_start + tile_row_bytes]
                .copy_from_slice(&mapped[source_start..source_start + tile_row_bytes]);
        }
        drop(mapped);
        readback.unmap();
        Ok(())
    }

    fn analyze_image(
        &self,
        graph: &Graph,
        node: NodeId,
        options: &AnalysisOptions,
        long_edge: Option<u32>,
    ) -> Result<ImageAnalysis> {
        let started = Instant::now();
        validate_analysis_options(options)?;
        let memory_budget_bytes = self
            .cache
            .lock()
            .map_err(|_| Error::render("render cache lock is poisoned"))?
            .budget_bytes;
        let plan = ImageAnalysisPlan::new(
            graph,
            node,
            long_edge,
            &self.capabilities,
            memory_budget_bytes,
        )?;
        let (width, height) = plan.execution;
        validate_analysis_pixel_count(plan.execution)?;
        self.validate_analysis_buffers(options)?;
        let luma_weights = luminance_weights(plan.color_space);
        let chroma_scale = [
            1.0 / (2.0 * (1.0 - luma_weights[2])),
            1.0 / (2.0 * (1.0 - luma_weights[0])),
        ];
        let layout = ScopeLayout::new(options);
        let mut counters = vec![0_u64; layout.total];
        let mut patch_totals = vec![PatchAccumulator::default(); options.patches.len()];
        for region in plan.schedule.regions(plan.execution) {
            let mut context = RenderContext::new(
                graph,
                plan.root,
                plan.execution,
                region,
                plan.schedule,
                &self.cache,
                true,
            )?;
            let image = self.evaluate_image(&mut context, plan.root, region)?;
            if (image.origin, image.width, image.height)
                != (region.origin(), region.width, region.height)
            {
                return Err(Error::render(format!(
                    "analysis tile produced origin {:?} at {}x{}; expected origin {:?} at {}x{}",
                    image.origin,
                    image.width,
                    image.height,
                    region.origin(),
                    region.width,
                    region.height
                )));
            }

            // The storage conversion is the output quantization contract.
            let analysis_image = if let Some(settings) = plan.output_settings {
                self.encode_output(&image, settings, region, "analysis output encoding")?
            } else {
                image
            };
            let params = AnalysisParams {
                bins: options.bins,
                waveform_width: options.waveform_width,
                waveform_levels: options.waveform_levels,
                vectorscope_size: options.vectorscope_size,
                width,
                height,
                encoded: u32::from(plan.encoded),
                patch_index: 0,
                luma: [luma_weights[0], luma_weights[1], luma_weights[2], 0.0],
                chroma_scale: [chroma_scale[0], chroma_scale[1], 0.0, 0.0],
                rect_min: [0, 0],
                rect_max: [0, 0],
                rect_groups_x: 0,
                _padding: [0; 3],
                tile_origin: region.origin(),
                _trailing_padding: [0; 2],
            };
            let tile_counters = self.reduce_scope_tile(&analysis_image, &params, layout.total)?;
            for (total, value) in counters.iter_mut().zip(tile_counters) {
                *total += u64::from(value);
            }
            self.accumulate_patch_tile(
                &analysis_image,
                options,
                &params,
                region,
                &mut patch_totals,
            )?;
        }
        let non_finite = counters[layout.non_finite];
        if non_finite != 0 {
            return Err(Error::analysis(format!(
                "image-node analysis encountered {non_finite} non-finite samples; use an Output node to inspect deterministic clamped output storage"
            )));
        }
        let patches = patch_totals
            .into_iter()
            .enumerate()
            .map(|(index, totals)| totals.finish(index, &options.patches[index]))
            .collect::<Result<Vec<_>>>()?;

        let histogram_start = layout.rgb_histogram;
        let luminance_start = layout.luminance_histogram;
        let waveform_start = layout.waveform;
        let vectorscope_start = layout.vectorscope;
        let clipping_start = layout.clipping;
        let bins = options.bins as usize;
        let rgb_histogram = counters[histogram_start..histogram_start + 3 * bins].to_vec();
        let luminance_histogram = counters[luminance_start..luminance_start + bins].to_vec();
        let pixel_count = u64::from(width) * u64::from(height);
        let low_clipping_counts = std::array::from_fn(|channel| counters[clipping_start + channel]);
        let high_clipping_counts =
            std::array::from_fn(|channel| counters[clipping_start + 3 + channel]);
        let low_clipping_percent =
            low_clipping_counts.map(|count| count as f64 / pixel_count as f64 * 100.0);
        let high_clipping_percent =
            high_clipping_counts.map(|count| count as f64 / pixel_count as f64 * 100.0);
        let rgb_percentiles = std::array::from_fn(|channel| {
            let histogram = counters
                [histogram_start + channel * bins..histogram_start + (channel + 1) * bins]
                .to_vec();
            percentile_values(&histogram, pixel_count, options.bins)
        });
        let luminance_percentiles = percentile_values(
            &counters[luminance_start..luminance_start + bins],
            pixel_count,
            options.bins,
        );

        Ok(ImageAnalysis {
            target_kind: plan.target_kind,
            diagnostics: plan.diagnostics(),
            bins: options.bins,
            pixel_count,
            rgb_histogram,
            luminance_histogram,
            low_clipping_counts,
            high_clipping_counts,
            low_clipping_percent,
            high_clipping_percent,
            percentile_levels: ANALYSIS_PERCENTILES,
            rgb_percentiles,
            luminance_percentiles,
            waveform_width: options.waveform_width,
            waveform_levels: options.waveform_levels,
            waveform: counters[waveform_start..waveform_start + layout.waveform_len].to_vec(),
            vectorscope_size: options.vectorscope_size,
            vectorscope: counters[vectorscope_start..vectorscope_start + layout.vectorscope_len]
                .to_vec(),
            patches,
            analysis_time_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn analyze_mask(
        &self,
        graph: &Graph,
        mask: MaskId,
        options: &AnalysisOptions,
        long_edge: Option<u32>,
    ) -> Result<MaskAnalysis> {
        let started = Instant::now();
        validate_analysis_options(options)?;
        if !options.patches.is_empty() {
            return Err(Error::analysis(
                "patch analysis is only available for image and output nodes",
            ));
        }
        let memory_budget_bytes = self
            .cache
            .lock()
            .map_err(|_| Error::render("render cache lock is poisoned"))?
            .budget_bytes;
        let plan = MaskAnalysisPlan::new(
            graph,
            mask,
            long_edge,
            &self.capabilities,
            memory_budget_bytes,
        )?;
        let (width, height) = plan.execution;
        validate_analysis_pixel_count(plan.execution)?;
        self.validate_analysis_buffers(options)?;
        let bins = options.bins;
        let pixel_count = u64::from(width) * u64::from(height);
        let mut histogram = vec![0_u64; bins as usize];
        let mut count = 0_u64;
        let mut sum = 0.0_f64;
        let mut minimum = f64::INFINITY;
        let mut maximum = f64::NEG_INFINITY;
        for region in plan.schedule.regions(plan.execution) {
            let mut context = RenderContext::new(
                graph,
                plan.root,
                plan.execution,
                region,
                plan.schedule,
                &self.cache,
                true,
            )?;
            let (mask_image, invert) =
                self.evaluate_mask_operand(&mut context, plan.mask, region)?;
            if (mask_image.origin, mask_image.width, mask_image.height)
                != (region.origin(), region.width, region.height)
            {
                return Err(Error::render(format!(
                    "mask analysis tile produced origin {:?} at {}x{}; expected origin {:?} at {}x{}",
                    mask_image.origin,
                    mask_image.width,
                    mask_image.height,
                    region.origin(),
                    region.width,
                    region.height
                )));
            }
            let tile = self.reduce_mask_tile(&mask_image, bins, invert)?;
            count += tile.count;
            sum += tile.sum;
            minimum = minimum.min(tile.minimum);
            maximum = maximum.max(tile.maximum);
            for (total, value) in histogram.iter_mut().zip(tile.histogram) {
                *total += u64::from(value);
            }
        }
        if count != pixel_count {
            return Err(Error::render(format!(
                "mask coverage reduction counted {count} pixels; expected {pixel_count}"
            )));
        }

        Ok(MaskAnalysis {
            diagnostics: plan.diagnostics(),
            bins,
            pixel_count,
            coverage_min: minimum,
            coverage_max: maximum,
            coverage_mean: sum / pixel_count as f64,
            coverage_histogram: histogram,
            analysis_time_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn reduce_mask_tile(
        &self,
        mask_image: &GpuMask,
        bins: u32,
        invert: bool,
    ) -> Result<MaskTileTotals> {
        let (groups_x, groups_y) = workgroups(mask_image.width, mask_image.height, 64, 64);
        let partial_count = u64::from(groups_x) * u64::from(groups_y);
        let partial_elements = partial_count
            .checked_mul(4)
            .ok_or_else(|| Error::render("mask partial buffer size overflow"))?;
        let partial_bytes = partial_elements
            .checked_mul(size_of::<u32>() as u64)
            .ok_or_else(|| Error::render("mask partial buffer byte size overflow"))?;
        if partial_bytes > self.capabilities.max_storage_buffer_binding_size {
            return Err(Error::capability(format!(
                "mask analysis requires a {partial_bytes}-byte partial buffer, above the adapter limit {}",
                self.capabilities.max_storage_buffer_binding_size
            )));
        }
        let counters = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mask coverage counters"),
                contents: bytemuck::cast_slice(&vec![0_u32; bins as usize]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let partials = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mask coverage partials"),
            size: partial_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = MaskAnalysisParams {
            bins,
            invert: u32::from(invert),
            groups_x,
            _padding: 0,
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mask analysis parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = mask_image
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mask analysis bind group"),
            layout: &self.mask_analysis.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: param_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: counters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: partials.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mask coverage reduction"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mask coverage reduction"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.mask_analysis.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        let histogram =
            self.read_buffer_u32(&counters, u64::from(bins), "mask coverage counters")?;
        let partials =
            self.read_buffer_u32(&partials, partial_elements, "mask coverage partials")?;
        let mut count = 0_u64;
        let mut sum = 0.0_f64;
        let mut minimum = f64::INFINITY;
        let mut maximum = f64::NEG_INFINITY;
        for partial in partials.chunks_exact(4) {
            let partial_samples = u64::from(partial[0]);
            if partial_samples == 0 {
                continue;
            }
            count += partial_samples;
            sum += f64::from(f32::from_bits(partial[1]));
            minimum = minimum.min(f64::from(f32::from_bits(partial[2])));
            maximum = maximum.max(f64::from(f32::from_bits(partial[3])));
        }
        Ok(MaskTileTotals {
            count,
            sum,
            minimum,
            maximum,
            histogram,
        })
    }

    fn reduce_scope_tile(
        &self,
        image: &GpuImage,
        params: &AnalysisParams,
        counter_count: usize,
    ) -> Result<Vec<u32>> {
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("analysis parameters"),
                contents: bytemuck::bytes_of(params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let counters = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scope counters"),
                contents: &vec![0_u8; counter_count * size_of::<u32>()],
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let source_view = image
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scope bind group"),
            layout: &self.scope.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: param_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: counters.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.scope,
            &bind_group,
            image.width,
            image.height,
            "scope reduction",
        );
        self.read_buffer_u32(&counters, counter_count as u64, "scope counters")
    }

    fn accumulate_patch_tile(
        &self,
        image: &GpuImage,
        options: &AnalysisOptions,
        base_params: &AnalysisParams,
        region: PixelRegion,
        totals: &mut [PatchAccumulator],
    ) -> Result<()> {
        if options.patches.is_empty() {
            return Ok(());
        }
        let source_view = image
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        for (index, patch) in options.patches.iter().enumerate() {
            let [min_x, min_y, max_x, max_y] =
                patch_pixel_bounds(patch, base_params.width, base_params.height);
            let min_x = min_x.max(region.x);
            let min_y = min_y.max(region.y);
            let max_x = max_x.min(region.right());
            let max_y = max_y.min(region.bottom());
            if min_x >= max_x || min_y >= max_y {
                continue;
            }
            let (groups_x, groups_y) = workgroups(max_x - min_x, max_y - min_y, 64, 64);
            let partial_count = u64::from(groups_x) * u64::from(groups_y);
            let partial_elements = partial_count * PatchAccumulator::STRIDE as u64;
            let partial_bytes = partial_elements * size_of::<u32>() as u64;
            if partial_bytes > self.capabilities.max_storage_buffer_binding_size {
                return Err(Error::capability(format!(
                    "analysis patch {index} requires a {partial_bytes}-byte partial buffer, above the adapter limit {}",
                    self.capabilities.max_storage_buffer_binding_size
                )));
            }
            let mut params = *base_params;
            params.patch_index = 0;
            params.rect_min = [min_x, min_y];
            params.rect_max = [max_x, max_y];
            params.rect_groups_x = groups_x;
            let partial_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("patch statistics partials"),
                size: partial_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let param_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("patch analysis parameters"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("patch analysis bind group"),
                layout: &self.patch_stats.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&source_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: param_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: partial_buffer.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("patch analysis encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("patch statistics"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.patch_stats.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            }
            self.queue.submit(Some(encoder.finish()));
            let partials = self.read_buffer_u32(
                &partial_buffer,
                partial_elements,
                "patch statistics partials",
            )?;
            totals[index].add_partials(&partials);
        }
        Ok(())
    }

    fn validate_analysis_buffers(&self, options: &AnalysisOptions) -> Result<()> {
        let layout = ScopeLayout::new(options);
        let bytes = layout.total as u64 * size_of::<u32>() as u64;
        if bytes > self.capabilities.max_storage_buffer_binding_size {
            return Err(Error::capability(format!(
                "analysis requires a {bytes}-byte storage buffer, above the adapter limit {}",
                self.capabilities.max_storage_buffer_binding_size
            )));
        }
        Ok(())
    }

    fn read_buffer_u32(
        &self,
        source: &wgpu::Buffer,
        element_count: u64,
        label: &str,
    ) -> Result<Vec<u32>> {
        let bytes = element_count
            .checked_mul(size_of::<u32>() as u64)
            .ok_or_else(|| Error::render(format!("{label} readback size overflow")))?;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes);
        let submission = self.queue.submit(Some(encoder.finish()));
        #[cfg(test)]
        self.record_readback(label, bytes);

        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|error| Error::render(format!("{label} poll failed: {error}")))?;
        receiver
            .recv()
            .map_err(|error| Error::render(format!("{label} callback failed: {error}")))?
            .map_err(|error| Error::render(format!("{label} mapping failed: {error}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| Error::render(format!("{label} mapped range unavailable: {error}")))?;
        let values = mapped
            .chunks_exact(4)
            .map(|bytes| u32::from_ne_bytes(bytes.try_into().expect("four-byte chunk")))
            .collect();
        drop(mapped);
        staging.unmap();
        Ok(values)
    }

    fn evaluate_image(
        &self,
        context: &mut RenderContext<'_>,
        node: NodeId,
        region: PixelRegion,
    ) -> Result<GpuImage> {
        if let Some(cached) = context.image_cache.get(&(node, region)) {
            return Ok(cached.clone());
        }

        let graph = context.graph;
        let node_execution = context.image_execution(node)?;
        let source_at_execution = match graph.node(node)? {
            Node::Decoded { image, .. } => (image.width(), image.height()) == node_execution,
            _ => false,
        };
        if !source_at_execution {
            match context.lookup(node, CacheKind::Image, region)? {
                Some(CachedResource::Image(image)) => {
                    context.image_cache.insert((node, region), image.clone());
                    return Ok(image);
                }
                Some(_) => {
                    return Err(Error::render(
                        "image node cache returned an incompatible resource",
                    ));
                }
                None => {}
            }
        }

        let image = match graph.node(node)? {
            Node::Synthetic { .. } => {
                let pixels = synthetic_pattern_region(
                    node_execution.0,
                    node_execution.1,
                    region.x,
                    region.y,
                    region.width,
                    region.height,
                );
                self.upload_source(region, node_execution, &pixels)
            }
            Node::Decoded { image, .. } => {
                let source_region = source_region_for_target(
                    (image.width(), image.height()),
                    node_execution,
                    region,
                );
                let source = self.evaluate_decoded_source(context, node, image, source_region)?;
                if (image.width(), image.height()) == node_execution {
                    Ok(source)
                } else {
                    self.apply_area_downsample(&source, region, node_execution)
                }
            }
            Node::Exposure { input, ev } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_exposure(&source, *ev)
            }
            Node::WhiteBalance {
                input,
                temperature,
                tint,
            } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_color_matrix(
                    &source,
                    crate::color::white_balance_matrix(*temperature, *tint),
                )
            }
            Node::Saturation { input, amount } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_color_matrix(&source, crate::color::saturation_matrix(*amount))
            }
            Node::Contrast { input, amount } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_contrast(&source, *amount)
            }
            Node::LogToneCurve { input, points } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_log_tone_curve(&source, points)
            }
            Node::BlackWhitePoint { input, settings } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_black_white_point(&source, *settings)
            }
            Node::ToneZone {
                input,
                zone,
                amount,
            } => {
                let source = self.evaluate_image(context, *input, region)?;
                if *amount == 0.0 {
                    context.image_cache.insert((node, region), source.clone());
                    return Ok(source);
                }
                self.apply_tone_zone(&source, *zone, *amount)
            }
            Node::RgbCurve { input, settings } => {
                let source = self.evaluate_image(context, *input, region)?;
                if settings.is_identity() {
                    context.image_cache.insert((node, region), source.clone());
                    return Ok(source);
                }
                self.apply_rgb_curve(&source, settings)
            }
            Node::OklchAdjust { input, settings } => {
                let source = self.evaluate_image(context, *input, region)?;
                if settings.is_identity() {
                    context.image_cache.insert((node, region), source.clone());
                    return Ok(source);
                }
                self.apply_oklch_adjust(&source, *settings)
            }
            Node::HueBands { input, bands } => {
                let source = self.evaluate_image(context, *input, region)?;
                if bands.iter().all(|band| band.is_identity()) {
                    context.image_cache.insert((node, region), source.clone());
                    return Ok(source);
                }
                self.apply_hue_bands(&source, bands)
            }
            Node::BlackWhiteMix { input, settings } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_black_white_mix(&source, *settings)
            }
            Node::GaussianBlur { input, settings } => {
                if settings.is_identity() {
                    let source = self.evaluate_image(context, *input, region)?;
                    context.image_cache.insert((node, region), source.clone());
                    return Ok(source);
                }
                let radius = settings.radius(node_execution);
                let input_region = region.expand(radius, node_execution);
                let source = self.evaluate_image(context, *input, input_region)?;
                Ok(self.apply_gaussian_blur(&source, *settings, region, node_execution)?)
            }
            Node::LocalContrast { input, settings } => {
                if settings.is_identity() {
                    let source = self.evaluate_image(context, *input, region)?;
                    context.image_cache.insert((node, region), source.clone());
                    return Ok(source);
                }
                let radius = settings.radius(node_execution);
                let input_region = region.expand(radius, node_execution);
                let source = self.evaluate_image(context, *input, input_region)?;
                let blurred = self.apply_gaussian_blur(
                    &source,
                    GaussianBlurSettings {
                        sigma: settings.sigma,
                    },
                    region,
                    node_execution,
                )?;
                Ok(self.apply_local_contrast(
                    &source,
                    &blurred,
                    *settings,
                    region,
                    node_execution,
                )?)
            }
            Node::EdgeAwareDenoise { input, settings } => {
                if settings.is_identity() {
                    let source = self.evaluate_image(context, *input, region)?;
                    context.image_cache.insert((node, region), source.clone());
                    return Ok(source);
                }
                let radius = settings.radius(node_execution);
                let input_region = region.expand(radius, node_execution);
                let source = self.evaluate_image(context, *input, input_region)?;
                Ok(self.apply_edge_aware_denoise(&source, *settings, region, node_execution)?)
            }
            Node::Crop { input, .. } | Node::Rotate { input, .. } | Node::Scale { input, .. } => {
                let mut source_node = *input;
                let mut affine = graph.frame_affine_from_parent(node)?;
                let mut transparent_outside = matches!(graph.node(node)?, Node::Rotate { .. });
                while matches!(
                    graph.node(source_node)?,
                    Node::Crop { .. } | Node::Rotate { .. } | Node::Scale { .. }
                ) {
                    affine = graph.frame_affine_from_parent(source_node)?.then(affine);
                    transparent_outside |= matches!(graph.node(source_node)?, Node::Rotate { .. });
                    source_node = match graph.node(source_node)? {
                        Node::Crop { input, .. }
                        | Node::Rotate { input, .. }
                        | Node::Scale { input, .. } => *input,
                        _ => unreachable!("geometry node was matched above"),
                    };
                }
                let source_definition = graph.image_dimensions(source_node)?;
                let source_execution = context.image_execution(source_node)?;
                let destination_definition = graph.image_dimensions(node)?;
                let inverse = affine.invert()?;
                let source_region = geometry_source_region(
                    source_definition,
                    destination_definition,
                    source_execution,
                    node_execution,
                    region,
                    inverse,
                );
                let source = self.evaluate_image(context, source_node, source_region)?;
                self.apply_image_geometry(
                    &source,
                    ImageGeometryRequest {
                        output_region: region,
                        source_definition,
                        destination_definition,
                        destination_execution: node_execution,
                        inverse,
                        transparent_outside,
                    },
                )
            }
            Node::ThreeWayGrade { input, settings } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_three_way_grade(&source, *settings)
            }
            Node::Blend {
                base,
                adjusted,
                mask,
            } => {
                if let Node::Exposure { input, ev } = graph.node(*adjusted)?
                    && *input == *base
                {
                    let base_image = self.evaluate_image(context, *base, region)?;
                    let (mask_image, invert_mask) =
                        self.evaluate_mask_operand(context, *mask, region)?;
                    self.apply_masked_exposure(&base_image, &mask_image, *ev, invert_mask)
                } else {
                    let base_image = self.evaluate_image(context, *base, region)?;
                    let adjusted_image = self.evaluate_image(context, *adjusted, region)?;
                    let (mask_image, invert_mask) =
                        self.evaluate_mask_operand(context, *mask, region)?;
                    self.apply_blend(&base_image, &adjusted_image, &mask_image, invert_mask)
                }
            }
            Node::SelectiveColor { input, settings } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_selective_color(&source, *settings)
            }
            Node::Lut1d { input, lut } | Node::Lut3d { input, lut } => {
                let source = self.evaluate_image(context, *input, region)?;
                let lut = graph.lut_resource(*lut)?;
                self.apply_lut(&source, lut)
            }
            Node::ColorConvert {
                input,
                source: source_space,
                destination,
            } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_color_conversion(&source, *source_space, *destination)
            }
            Node::Opacity { input, opacity } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_opacity(&source, graph.scalar_value(*opacity)?)
            }
            Node::Composite {
                base,
                top,
                mode,
                opacity,
            } => {
                let base = self.evaluate_image(context, *base, region)?;
                let top = self.evaluate_image(context, *top, region)?;
                self.apply_composite(&base, &top, *mode, graph.scalar_value(*opacity)?)
            }
            Node::Scalar { .. } | Node::LutResource { .. } => Err(Error::render(
                "resource node cannot be evaluated as an image",
            )),
            Node::LuminanceRangeMask { .. }
            | Node::LinearGradientMask { .. }
            | Node::RadialMask { .. }
            | Node::ColorRangeMask { .. }
            | Node::BrushMask { .. }
            | Node::RasterMask { .. }
            | Node::MaskTransform { .. }
            | Node::MaskBlur { .. }
            | Node::MaskInvert { .. }
            | Node::MaskCombine { .. } => {
                Err(Error::render("mask node cannot be evaluated as an image"))
            }
            Node::Output { .. } => {
                Err(Error::render("output node cannot be evaluated as an image"))
            }
        }?;

        context.image_cache.insert((node, region), image.clone());
        // At native size the source entry already owns this texture. Avoid
        // counting the same GPU allocation twice under different cache keys.
        if !source_at_execution {
            let key = context.cache_key(node, CacheKind::Image, region)?;
            context.store(
                &key,
                CachedResource::Image(image.clone()),
                texture_bytes(image.width, image.height, 16)?,
            )?;
        }
        Ok(image)
    }

    fn evaluate_decoded_source(
        &self,
        context: &mut RenderContext<'_>,
        node: NodeId,
        image: &std::sync::Arc<crate::source::Image>,
        source_region: PixelRegion,
    ) -> Result<GpuImage> {
        if let Some(cached) = context.source_cache.get(&(node, source_region)) {
            return Ok(cached.clone());
        }
        match context.lookup(node, CacheKind::Source, source_region)? {
            Some(CachedResource::Source(source)) => {
                context
                    .source_cache
                    .insert((node, source_region), source.clone());
                return Ok(source);
            }
            Some(_) => {
                return Err(Error::render(
                    "decoded source cache returned an incompatible resource",
                ));
            }
            None => {}
        }

        let source = self.upload_decoded_source_region(image, source_region)?;
        context
            .source_cache
            .insert((node, source_region), source.clone());
        let key = context.cache_key(node, CacheKind::Source, source_region)?;
        context.store(
            &key,
            CachedResource::Source(source.clone()),
            texture_bytes(source.width, source.height, 16)?,
        )?;
        Ok(source)
    }

    fn evaluate_mask(
        &self,
        context: &mut RenderContext<'_>,
        mask: MaskId,
        region: PixelRegion,
    ) -> Result<GpuMask> {
        let node = mask.node_id();
        let node_execution = context.mask_execution(mask)?;
        if let Some(cached) = context.mask_cache.get(&(node, region)) {
            return Ok(cached.clone());
        }
        match context.lookup(node, CacheKind::Mask, region)? {
            Some(CachedResource::Mask(mask)) => {
                context.mask_cache.insert((node, region), mask.clone());
                return Ok(mask);
            }
            Some(_) => {
                return Err(Error::render(
                    "mask node cache returned an incompatible resource",
                ));
            }
            None => {}
        }
        let image = match context.graph.node(node)? {
            Node::LuminanceRangeMask { input, settings } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_luminance_range_mask(&source, *settings)?
            }
            Node::LinearGradientMask { settings, .. } => {
                self.apply_linear_gradient_mask(region, node_execution, *settings)
            }
            Node::RadialMask { settings, .. } => {
                self.apply_radial_mask(region, node_execution, *settings)
            }
            Node::ColorRangeMask { input, settings } => {
                let source = self.evaluate_image(context, *input, region)?;
                self.apply_color_range_mask(&source, *settings)
            }
            Node::BrushMask { settings, .. } => {
                self.apply_brush_mask(region, node_execution, settings)
            }
            Node::RasterMask { mask, .. } => {
                let mask_dimensions = (mask.width(), mask.height());
                if mask_dimensions == node_execution {
                    self.upload_raster_mask_region(mask, region, node_execution)
                } else {
                    let source_region =
                        source_region_for_target(mask_dimensions, node_execution, region);
                    let source =
                        self.upload_raster_mask_region(mask, source_region, mask_dimensions);
                    self.apply_mask_resample(&source, region, node_execution)
                }
            }
            Node::MaskTransform { input, target } => {
                let source_definition = context.graph.mask_dimensions(*input)?;
                let target_definition = context.graph.image_dimensions(*target)?;
                let source_execution = context.mask_execution(*input)?;
                let source_frame = context.graph.mask_frame(*input)?;
                let target_frame = context.graph.image_frame(*target);
                let inverse = context
                    .graph
                    .frame_affine(source_frame, target_frame)?
                    .invert()?;
                let source_region = geometry_source_region(
                    source_definition,
                    target_definition,
                    source_execution,
                    node_execution,
                    region,
                    inverse,
                );
                let source = self.evaluate_mask(context, *input, source_region)?;
                self.apply_mask_geometry(
                    &source,
                    region,
                    source_definition,
                    target_definition,
                    node_execution,
                    inverse,
                )?
            }
            Node::MaskBlur { input, settings } => {
                let radius = settings.radius(node_execution);
                if radius == 0 {
                    let (input, invert_input) =
                        self.evaluate_mask_operand(context, *input, region)?;
                    if !invert_input {
                        context.mask_cache.insert((node, region), input.clone());
                        // The upstream cache entry owns this texture.
                        return Ok(input);
                    }
                    self.apply_mask_blur(&input, *settings, invert_input, region, node_execution)
                } else {
                    let input_region = region.expand(radius, node_execution);
                    let (input, invert_input) =
                        self.evaluate_mask_operand(context, *input, input_region)?;
                    self.apply_mask_blur(&input, *settings, invert_input, region, node_execution)
                }
            }
            Node::MaskInvert { .. } => {
                return Err(Error::render(
                    "mask inversion must be consumed by a blend or mask combination",
                ));
            }
            Node::MaskCombine {
                left,
                right,
                operation,
            } => {
                let (left, invert_left) = self.evaluate_mask_operand(context, *left, region)?;
                let (right, invert_right) = self.evaluate_mask_operand(context, *right, region)?;
                self.apply_mask_combine(&left, &right, *operation, invert_left, invert_right)
            }
            _ => return Err(Error::render("node is not a mask node")),
        };
        context.mask_cache.insert((node, region), image.clone());
        let key = context.cache_key(node, CacheKind::Mask, region)?;
        context.store(
            &key,
            CachedResource::Mask(image.clone()),
            texture_bytes(image.width, image.height, 4)?,
        )?;
        Ok(image)
    }

    fn evaluate_mask_operand(
        &self,
        context: &mut RenderContext<'_>,
        mask: MaskId,
        region: PixelRegion,
    ) -> Result<(GpuMask, bool)> {
        let mut mask = mask;
        let mut inverted = false;
        while let Node::MaskInvert { input } = context.graph.node(mask.node_id())? {
            mask = *input;
            inverted = !inverted;
        }
        Ok((self.evaluate_mask(context, mask, region)?, inverted))
    }

    fn upload_source(
        &self,
        region: PixelRegion,
        canvas: (u32, u32),
        pixels: &[u16],
    ) -> Result<GpuImage> {
        let pixels: Vec<f32> = pixels
            .iter()
            .map(|value| *value as f32 / u16::MAX as f32)
            .collect();
        self.upload_float_tile(canvas, region, &pixels, "synthetic source")
    }

    fn upload_float_tile(
        &self,
        canvas: (u32, u32),
        region: PixelRegion,
        pixels: &[f32],
        label: &str,
    ) -> Result<GpuImage> {
        #[cfg(test)]
        self.record_allocation(label, region.width, region.height);
        let row_bytes = region
            .width
            .checked_mul(16)
            .ok_or_else(|| Error::render("source row size overflow"))?;
        let padded_row_bytes = row_bytes.div_ceil(COPY_ROW_ALIGNMENT) * COPY_ROW_ALIGNMENT;
        let upload_data = if padded_row_bytes == row_bytes {
            Cow::Borrowed(bytemuck::cast_slice(pixels))
        } else {
            let mut padded = vec![0_u8; padded_row_bytes as usize * region.height as usize];
            let source = bytemuck::cast_slice::<f32, u8>(pixels);
            for row in 0..region.height as usize {
                let source_start = row * row_bytes as usize;
                let target_start = row * padded_row_bytes as usize;
                padded[target_start..target_start + row_bytes as usize]
                    .copy_from_slice(&source[source_start..source_start + row_bytes as usize]);
            }
            Cow::Owned(padded)
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: extent(region.width, region.height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &upload_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row_bytes),
                rows_per_image: Some(region.height),
            },
            extent(region.width, region.height),
        );
        Ok(GpuImage {
            texture,
            width: region.width,
            height: region.height,
            origin: region.origin(),
            canvas,
        })
    }

    fn upload_decoded_source_region(
        &self,
        image: &crate::source::Image,
        region: PixelRegion,
    ) -> Result<GpuImage> {
        #[cfg(test)]
        self.record_allocation("decoded source", region.width, region.height);
        let canvas = (image.width(), image.height());
        let row_bytes = region
            .width
            .checked_mul(16)
            .ok_or_else(|| Error::render("source row size overflow"))?;
        let padded_row_bytes = row_bytes.div_ceil(COPY_ROW_ALIGNMENT) * COPY_ROW_ALIGNMENT;
        let mut padded = vec![0_u8; padded_row_bytes as usize * region.height as usize];
        let source = bytemuck::cast_slice::<f32, u8>(image.pixels());
        for row in 0..region.height as usize {
            let source_start =
                ((region.y as usize + row) * canvas.0 as usize + region.x as usize) * 16;
            let target_start = row * padded_row_bytes as usize;
            padded[target_start..target_start + row_bytes as usize]
                .copy_from_slice(&source[source_start..source_start + row_bytes as usize]);
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("decoded source"),
            size: extent(region.width, region.height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row_bytes),
                rows_per_image: Some(region.height),
            },
            extent(region.width, region.height),
        );
        Ok(GpuImage {
            texture,
            width: region.width,
            height: region.height,
            origin: region.origin(),
            canvas,
        })
    }

    fn apply_area_downsample(
        &self,
        source: &GpuImage,
        target: PixelRegion,
        target_canvas: (u32, u32),
    ) -> Result<GpuImage> {
        let destination = self.create_float_texture(target, target_canvas, "preview downsample");
        let params = DownsampleParams {
            source_origin: source.origin,
            source_size: [source.canvas.0, source.canvas.1],
            target_origin: target.origin(),
            target_size: [target_canvas.0, target_canvas.1],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("preview downsample parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("preview downsample bind group"),
            layout: &self.downsample.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.downsample,
            &bind_group,
            target.width,
            target.height,
            "preview downsample",
        );
        Ok(destination)
    }

    fn apply_exposure(&self, source: &GpuImage, ev: f32) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "exposure");
        let params = ExposureParams {
            ev,
            _padding: [0.0; 3],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("exposure parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("exposure bind group"),
            layout: &self.exposure.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.exposure,
            &bind_group,
            source.width,
            source.height,
            "exposure",
        );
        Ok(destination)
    }

    fn apply_color_matrix(&self, source: &GpuImage, matrix: [[f32; 3]; 3]) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "color matrix");
        let params = ColorMatrixParams {
            row_0: [matrix[0][0], matrix[0][1], matrix[0][2], 0.0],
            row_1: [matrix[1][0], matrix[1][1], matrix[1][2], 0.0],
            row_2: [matrix[2][0], matrix[2][1], matrix[2][2], 0.0],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("color matrix parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("color matrix bind group"),
            layout: &self.color_matrix.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.color_matrix,
            &bind_group,
            source.width,
            source.height,
            "color matrix",
        );
        Ok(destination)
    }

    fn apply_contrast(&self, source: &GpuImage, amount: f32) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "contrast");
        let params = ContrastParams {
            amount,
            _padding: [0.0; 3],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("contrast parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("contrast bind group"),
            layout: &self.contrast.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.contrast,
            &bind_group,
            source.width,
            source.height,
            "contrast",
        );
        Ok(destination)
    }

    fn apply_log_tone_curve(&self, source: &GpuImage, points: &[(f32, f32)]) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "log tone curve");
        let mut params = ToneCurveParams {
            points: [[0.0; 4]; MAX_TONE_CURVE_POINTS],
            count: points.len() as u32,
            _padding: [0; 3],
        };
        for (target, point) in params.points.iter_mut().zip(points) {
            *target = [point.0, point.1, 0.0, 0.0];
        }
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("log tone curve parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("log tone curve bind group"),
            layout: &self.log_tone_curve.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.log_tone_curve,
            &bind_group,
            source.width,
            source.height,
            "log tone curve",
        );
        Ok(destination)
    }

    fn apply_black_white_point(
        &self,
        source: &GpuImage,
        settings: crate::BlackWhitePointSettings,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "black and white point");
        let params = BlackWhitePointParams {
            black_point: settings.black_point,
            white_point: settings.white_point,
            _padding: [0.0; 2],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("black and white point parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("black and white point bind group"),
            layout: &self.black_white_point.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.black_white_point,
            &bind_group,
            source.width,
            source.height,
            "black and white point",
        );
        Ok(destination)
    }

    fn apply_tone_zone(&self, source: &GpuImage, zone: ToneZone, amount: f32) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "tone zone");
        let params = ToneZoneParams {
            amount,
            zone: zone.shader_id(),
            _padding: [0.0; 2],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tone zone parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tone zone bind group"),
            layout: &self.tone_zone.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.tone_zone,
            &bind_group,
            source.width,
            source.height,
            "tone zone",
        );
        Ok(destination)
    }

    fn apply_rgb_curve(&self, source: &GpuImage, settings: &RgbCurveSettings) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "RGB curve");
        let params = RgbCurveParams::from(settings);
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("RGB curve parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RGB curve bind group"),
            layout: &self.rgb_curve.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.rgb_curve,
            &bind_group,
            source.width,
            source.height,
            "RGB curve",
        );
        Ok(destination)
    }

    fn apply_oklch_adjust(
        &self,
        source: &GpuImage,
        settings: OklchAdjustSettings,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "OKLCh adjustment");
        let params = OklchAdjustParams {
            hue_shift: settings.hue_shift,
            chroma_scale: settings.chroma_scale,
            lightness_offset: settings.lightness_offset,
            _padding: 0.0,
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("OKLCh adjustment parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("OKLCh adjustment bind group"),
            layout: &self.oklch_adjust.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.oklch_adjust,
            &bind_group,
            source.width,
            source.height,
            "OKLCh adjustment",
        );
        Ok(destination)
    }

    fn apply_hue_bands(
        &self,
        source: &GpuImage,
        bands: &[HueBandSettings; HUE_BAND_COUNT],
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "hue bands");
        let params = HueBandsParams {
            bands: bands.map(|band| HueBandParams {
                hue_shift: band.hue_shift,
                chroma_scale: band.chroma_scale,
                lightness_offset: band.lightness_offset,
                _padding: 0.0,
            }),
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hue bands parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hue bands bind group"),
            layout: &self.hue_bands.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.hue_bands,
            &bind_group,
            source.width,
            source.height,
            "hue bands",
        );
        Ok(destination)
    }

    fn apply_black_white_mix(
        &self,
        source: &GpuImage,
        settings: BlackWhiteMixSettings,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "black-white mix");
        let params = BlackWhiteMixParams {
            weights: [
                settings.weights[0],
                settings.weights[1],
                settings.weights[2],
                0.0,
            ],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("black-white mix parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("black-white mix bind group"),
            layout: &self.black_white_mix.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.black_white_mix,
            &bind_group,
            source.width,
            source.height,
            "black-white mix",
        );
        Ok(destination)
    }

    fn apply_gaussian_blur(
        &self,
        source: &GpuImage,
        settings: GaussianBlurSettings,
        output_region: PixelRegion,
        canvas: (u32, u32),
    ) -> Result<GpuImage> {
        let sigma_pixels = settings.sigma * canvas.0.min(canvas.1) as f32;
        let (radius, weights) = gaussian_mask_kernel(sigma_pixels);
        if radius == 0 {
            return Ok(source.clone());
        }
        let weight_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gaussian blur kernel"),
                contents: bytemuck::cast_slice(&weights),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let horizontal_y = output_region.y.saturating_sub(radius);
        let horizontal_bottom = output_region.bottom().saturating_add(radius).min(canvas.1);
        let horizontal_region = PixelRegion::new(
            output_region.x,
            horizontal_y,
            output_region.width,
            horizontal_bottom - horizontal_y,
        );
        let intermediate =
            self.create_float_texture(horizontal_region, canvas, "gaussian blur horizontal");
        self.apply_gaussian_blur_pass(
            source,
            &intermediate,
            [1, 0],
            radius,
            &weight_buffer,
            "gaussian blur horizontal",
        );
        let destination =
            self.create_float_texture(output_region, canvas, "gaussian blur vertical");
        self.apply_gaussian_blur_pass(
            &intermediate,
            &destination,
            [0, 1],
            radius,
            &weight_buffer,
            "gaussian blur vertical",
        );
        Ok(destination)
    }

    fn apply_gaussian_blur_pass(
        &self,
        source: &GpuImage,
        destination: &GpuImage,
        step: [i32; 2],
        radius: u32,
        weight_buffer: &wgpu::Buffer,
        label: &str,
    ) {
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let params = GaussianBlurParams {
            radius,
            _padding: 0,
            step,
            source_origin: source.origin,
            destination_origin: destination.origin,
            destination_size: [destination.width, destination.height],
            canvas_size: [destination.canvas.0, destination.canvas.1],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gaussian blur parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaussian blur bind group"),
            layout: &self.gaussian_blur.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weight_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gaussian_blur.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let (x, y) = workgroups(
                destination.width,
                destination.height,
                WORKGROUP_X,
                WORKGROUP_Y,
            );
            pass.dispatch_workgroups(x, y, 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn apply_local_contrast(
        &self,
        source: &GpuImage,
        blurred: &GpuImage,
        settings: LocalContrastSettings,
        output_region: PixelRegion,
        canvas: (u32, u32),
    ) -> Result<GpuImage> {
        let destination = self.create_float_texture(output_region, canvas, "local contrast");
        let params = LocalContrastParams {
            amount: settings.amount,
            _padding: [0.0; 3],
            source_origin: source.origin,
            blurred_origin: blurred.origin,
            destination_origin: destination.origin,
            _padding_2: [0; 2],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("local contrast parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let blurred_view = blurred
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("local contrast bind group"),
            layout: &self.local_contrast.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&blurred_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.local_contrast,
            &bind_group,
            destination.width,
            destination.height,
            "local contrast",
        );
        Ok(destination)
    }

    fn apply_edge_aware_denoise(
        &self,
        source: &GpuImage,
        settings: EdgeAwareDenoiseSettings,
        output_region: PixelRegion,
        canvas: (u32, u32),
    ) -> Result<GpuImage> {
        let destination = self.create_float_texture(output_region, canvas, "edge-aware denoise");
        let sigma_pixels = settings.sigma * canvas.0.min(canvas.1) as f32;
        let params = EdgeAwareDenoiseParams {
            radius: settings.radius((canvas.0, canvas.1)),
            amount: settings.amount,
            spatial_sigma: sigma_pixels.max(1.0e-6),
            range_sigma: 0.1,
            source_origin: source.origin,
            destination_origin: destination.origin,
            destination_size: [destination.width, destination.height],
            canvas_size: [canvas.0, canvas.1],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("edge-aware denoise parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("edge-aware denoise bind group"),
            layout: &self.edge_aware_denoise.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.edge_aware_denoise,
            &bind_group,
            destination.width,
            destination.height,
            "edge-aware denoise",
        );
        Ok(destination)
    }

    fn apply_image_geometry(
        &self,
        source: &GpuImage,
        request: ImageGeometryRequest,
    ) -> Result<GpuImage> {
        let destination = self.create_float_texture(
            request.output_region,
            request.destination_execution,
            "image geometry",
        );
        let params = ImageGeometryParams {
            inverse_row_0: [
                request.inverse.m00 as f32,
                request.inverse.m01 as f32,
                request.inverse.m02 as f32,
                0.0,
            ],
            inverse_row_1: [
                request.inverse.m10 as f32,
                request.inverse.m11 as f32,
                request.inverse.m12 as f32,
                0.0,
            ],
            source_origin: source.origin,
            destination_origin: destination.origin,
            source_definition_size: [request.source_definition.0, request.source_definition.1],
            destination_definition_size: [
                request.destination_definition.0,
                request.destination_definition.1,
            ],
            source_execution_size: [source.canvas.0, source.canvas.1],
            destination_execution_size: [
                request.destination_execution.0,
                request.destination_execution.1,
            ],
            border_mode: u32::from(request.transparent_outside),
            _padding: [0; 3],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("image geometry parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("image geometry bind group"),
            layout: &self.image_geometry.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.image_geometry,
            &bind_group,
            destination.width,
            destination.height,
            "image geometry",
        );
        Ok(destination)
    }

    fn apply_mask_geometry(
        &self,
        source: &GpuMask,
        output_region: PixelRegion,
        source_definition: (u32, u32),
        destination_definition: (u32, u32),
        destination_execution: (u32, u32),
        inverse: Affine2,
    ) -> Result<GpuMask> {
        let destination =
            self.create_mask_texture(output_region, destination_execution, "mask geometry");
        let params = MaskGeometryParams {
            inverse_row_0: [
                inverse.m00 as f32,
                inverse.m01 as f32,
                inverse.m02 as f32,
                0.0,
            ],
            inverse_row_1: [
                inverse.m10 as f32,
                inverse.m11 as f32,
                inverse.m12 as f32,
                0.0,
            ],
            source_origin: source.origin,
            destination_origin: destination.origin,
            source_definition_size: [source_definition.0, source_definition.1],
            destination_definition_size: [destination_definition.0, destination_definition.1],
            source_execution_size: [source.canvas.0, source.canvas.1],
            destination_execution_size: [destination_execution.0, destination_execution.1],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mask geometry parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mask geometry bind group"),
            layout: &self.mask_geometry.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.mask_geometry,
            &bind_group,
            destination.width,
            destination.height,
            "mask geometry",
        );
        Ok(destination)
    }

    fn apply_three_way_grade(
        &self,
        source: &GpuImage,
        settings: crate::ThreeWayGradeSettings,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "three-way grade");
        let params = ThreeWayGradeParams {
            shadows_hue: settings.shadows.hue,
            shadows_strength: settings.shadows.strength,
            midtones_hue: settings.midtones.hue,
            midtones_strength: settings.midtones.strength,
            highlights_hue: settings.highlights.hue,
            highlights_strength: settings.highlights.strength,
            _padding: [0.0; 2],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("three-way grade parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("three-way grade bind group"),
            layout: &self.three_way_grade.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.three_way_grade,
            &bind_group,
            source.width,
            source.height,
            "three-way grade",
        );
        Ok(destination)
    }

    fn apply_luminance_range_mask(
        &self,
        source: &GpuImage,
        settings: crate::LuminanceRangeMaskSettings,
    ) -> Result<GpuMask> {
        let destination =
            self.create_mask_like(source.region(), source.canvas, "luminance range mask");
        let params = LuminanceRangeMaskParams {
            low_ev: settings.low_ev,
            high_ev: settings.high_ev,
            feather_ev: settings.feather_ev,
            _padding: 0.0,
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("luminance range mask parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("luminance range mask bind group"),
            layout: &self.luminance_range_mask.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.luminance_range_mask,
            &bind_group,
            source.width,
            source.height,
            "luminance range mask",
        );
        Ok(destination)
    }

    fn apply_linear_gradient_mask(
        &self,
        region: PixelRegion,
        canvas: (u32, u32),
        settings: crate::LinearGradientMaskSettings,
    ) -> GpuMask {
        let destination = self.create_mask_texture(region, canvas, "linear gradient mask");
        let params = LinearGradientMaskParams {
            start: [settings.start_x, settings.start_y],
            end: [settings.end_x, settings.end_y],
            origin: region.origin(),
            canvas_size: [canvas.0, canvas.1],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("linear gradient mask parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("linear gradient mask bind group"),
            layout: &self.linear_gradient_mask.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.linear_gradient_mask,
            &bind_group,
            region.width,
            region.height,
            "linear gradient mask",
        );
        destination
    }

    fn apply_radial_mask(
        &self,
        region: PixelRegion,
        canvas: (u32, u32),
        settings: crate::RadialMaskSettings,
    ) -> GpuMask {
        let destination = self.create_mask_texture(region, canvas, "radial mask");
        let params = RadialMaskParams {
            center: [settings.center_x, settings.center_y],
            radii: [settings.radius_x, settings.radius_y],
            feather: settings.feather,
            _alignment: 0.0,
            origin: region.origin(),
            canvas_size: [canvas.0, canvas.1],
            _padding: [0.0; 2],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("radial mask parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radial mask bind group"),
            layout: &self.radial_mask.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.radial_mask,
            &bind_group,
            region.width,
            region.height,
            "radial mask",
        );
        destination
    }

    fn apply_color_range_mask(
        &self,
        source: &GpuImage,
        settings: crate::ColorRangeMaskSettings,
    ) -> GpuMask {
        let destination = self.create_mask_like(source.region(), source.canvas, "color range mask");
        let params = ColorRangeMaskParams {
            hue_center_degrees: settings.hue,
            hue_range_degrees: settings.hue_range,
            hue_feather_degrees: settings.hue_feather,
            low_ev: settings.low_ev,
            high_ev: settings.high_ev,
            feather_ev: settings.feather_ev,
            chroma_min: settings.chroma_min,
            chroma_max: settings.chroma_max,
            chroma_feather: settings.chroma_feather,
            _padding: [0.0; 3],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("color range mask parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("color range mask bind group"),
            layout: &self.color_range_mask.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.color_range_mask,
            &bind_group,
            source.width,
            source.height,
            "color range mask",
        );
        destination
    }

    fn apply_brush_mask(
        &self,
        region: PixelRegion,
        canvas: (u32, u32),
        settings: &BrushMaskSettings,
    ) -> GpuMask {
        let destination = self.create_mask_texture(region, canvas, "brush mask");
        let min_dimension = canvas.0.min(canvas.1) as f32;
        let x_scale = canvas.0 as f32 / min_dimension;
        let y_scale = canvas.1 as f32 / min_dimension;
        let mut gpu_points = Vec::new();
        let mut gpu_strokes = Vec::with_capacity(settings.strokes.len());

        for stroke in &settings.strokes {
            let point_offset = gpu_points.len() as u32;
            let mut bbox_min = [f32::INFINITY; 2];
            let mut bbox_max = [f32::NEG_INFINITY; 2];
            for [x, y] in &stroke.points {
                let point = [x * x_scale, y * y_scale];
                bbox_min[0] = bbox_min[0].min(point[0]);
                bbox_min[1] = bbox_min[1].min(point[1]);
                bbox_max[0] = bbox_max[0].max(point[0]);
                bbox_max[1] = bbox_max[1].max(point[1]);
                gpu_points.push(point);
            }
            bbox_min[0] -= stroke.radius;
            bbox_min[1] -= stroke.radius;
            bbox_max[0] += stroke.radius;
            bbox_max[1] += stroke.radius;
            gpu_strokes.push(BrushStrokeData {
                point_offset,
                point_count: stroke.points.len() as u32,
                radius: stroke.radius,
                hardness: stroke.hardness,
                flow: stroke.flow,
                erase: u32::from(stroke.erase),
                bbox_min,
                bbox_max,
            });
        }

        let index = if gpu_points.len() >= 32 {
            build_brush_index(&gpu_points, &gpu_strokes, min_dimension, canvas)
        } else {
            None
        };
        let (tile_offsets, tile_strokes, segments, use_index) = match index {
            Some(index) => (index.tile_offsets, index.tile_strokes, index.segments, 1),
            None => (vec![0, 0], Vec::new(), Vec::new(), 0),
        };
        let tile_size = BRUSH_TILE_SIZE;
        let tiles_x = canvas.0.div_ceil(tile_size);
        let params = BrushMaskParams {
            stroke_count: gpu_strokes.len() as u32,
            min_dimension,
            origin: region.origin(),
            canvas_size: [canvas.0, canvas.1],
            tile_size,
            tiles_x,
            use_index,
            _padding: 0,
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("brush mask parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let empty_stroke = BrushStrokeData::zeroed();
        let empty_point = [0.0f32, 0.0];
        let stroke_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("brush mask strokes"),
                contents: if gpu_strokes.is_empty() {
                    bytemuck::bytes_of(&empty_stroke)
                } else {
                    bytemuck::cast_slice(&gpu_strokes)
                },
                usage: wgpu::BufferUsages::STORAGE,
            });
        let point_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("brush mask points"),
                contents: if gpu_points.is_empty() {
                    bytemuck::bytes_of(&empty_point)
                } else {
                    bytemuck::cast_slice(&gpu_points)
                },
                usage: wgpu::BufferUsages::STORAGE,
            });
        let empty_tile_offset = 0_u32;
        let empty_tile_stroke = BrushTileStrokeData::zeroed();
        let empty_segment = BrushSegmentData::zeroed();
        let tile_offset_buffer =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("brush mask tile offsets"),
                    contents: if tile_offsets.is_empty() {
                        bytemuck::bytes_of(&empty_tile_offset)
                    } else {
                        bytemuck::cast_slice(&tile_offsets)
                    },
                    usage: wgpu::BufferUsages::STORAGE,
                });
        let tile_stroke_buffer =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("brush mask tile strokes"),
                    contents: if tile_strokes.is_empty() {
                        bytemuck::bytes_of(&empty_tile_stroke)
                    } else {
                        bytemuck::cast_slice(&tile_strokes)
                    },
                    usage: wgpu::BufferUsages::STORAGE,
                });
        let segment_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("brush mask segments"),
                contents: if segments.is_empty() {
                    bytemuck::bytes_of(&empty_segment)
                } else {
                    bytemuck::cast_slice(&segments)
                },
                usage: wgpu::BufferUsages::STORAGE,
            });
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("brush mask bind group"),
            layout: &self.brush_mask.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: param_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: stroke_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: point_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: tile_offset_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: tile_stroke_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: segment_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.brush_mask,
            &bind_group,
            region.width,
            region.height,
            "brush mask",
        );
        destination
    }

    fn upload_raster_mask_region(
        &self,
        mask: &crate::RasterMask,
        region: PixelRegion,
        canvas: (u32, u32),
    ) -> GpuMask {
        #[cfg(test)]
        self.record_allocation("raster mask", region.width, region.height);
        let row_bytes = region.width * 4;
        let padded_row_bytes = row_bytes.div_ceil(COPY_ROW_ALIGNMENT) * COPY_ROW_ALIGNMENT;
        let source = bytemuck::cast_slice::<f32, u8>(mask.coverage());
        let mut padded = vec![0_u8; padded_row_bytes as usize * region.height as usize];
        for row in 0..region.height as usize {
            let source_start =
                ((region.y as usize + row) * mask.width() as usize + region.x as usize) * 4;
            let target_start = row * padded_row_bytes as usize;
            padded[target_start..target_start + row_bytes as usize]
                .copy_from_slice(&source[source_start..source_start + row_bytes as usize]);
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raster mask"),
            size: extent(region.width, region.height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row_bytes),
                rows_per_image: Some(region.height),
            },
            extent(region.width, region.height),
        );
        GpuMask {
            texture,
            width: region.width,
            height: region.height,
            origin: region.origin(),
            canvas,
        }
    }

    fn apply_mask_resample(
        &self,
        source: &GpuMask,
        output_region: PixelRegion,
        target_canvas: (u32, u32),
    ) -> GpuMask {
        let destination =
            self.create_mask_texture(output_region, target_canvas, "raster mask resample");
        let params = MaskResampleParams {
            source_origin: source.origin,
            source_size: [source.canvas.0, source.canvas.1],
            destination_origin: destination.origin,
            destination_size: [destination.canvas.0, destination.canvas.1],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raster mask resample parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raster mask resample bind group"),
            layout: &self.mask_resample.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.mask_resample,
            &bind_group,
            destination.width,
            destination.height,
            "raster mask resample",
        );
        destination
    }

    fn apply_mask_blur(
        &self,
        source: &GpuMask,
        settings: MaskBlurSettings,
        invert_input: bool,
        output_region: PixelRegion,
        canvas: (u32, u32),
    ) -> GpuMask {
        let sigma_pixels = settings.sigma * canvas.0.min(canvas.1) as f32;
        let (radius, weights) = gaussian_mask_kernel(sigma_pixels);
        let weight_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mask blur kernel"),
                contents: bytemuck::cast_slice(&weights),
                usage: wgpu::BufferUsages::STORAGE,
            });

        if radius == 0 {
            let destination = self.create_mask_texture(output_region, canvas, "mask blur");
            self.apply_mask_blur_pass(
                source,
                &destination,
                [0, 0],
                invert_input,
                radius,
                &weight_buffer,
                "mask blur identity",
            );
            return destination;
        }

        let horizontal_y = output_region.y.saturating_sub(radius);
        let horizontal_bottom = output_region.bottom().saturating_add(radius).min(canvas.1);
        let horizontal_region = PixelRegion::new(
            output_region.x,
            horizontal_y,
            output_region.width,
            horizontal_bottom - horizontal_y,
        );
        let intermediate =
            self.create_mask_texture(horizontal_region, canvas, "mask blur horizontal");
        self.apply_mask_blur_pass(
            source,
            &intermediate,
            [1, 0],
            false,
            radius,
            &weight_buffer,
            "mask blur horizontal",
        );
        let destination = self.create_mask_texture(output_region, canvas, "mask blur vertical");
        self.apply_mask_blur_pass(
            &intermediate,
            &destination,
            [0, 1],
            invert_input,
            radius,
            &weight_buffer,
            "mask blur vertical",
        );
        destination
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_mask_blur_pass(
        &self,
        source: &GpuMask,
        destination: &GpuMask,
        step: [i32; 2],
        invert_mask: bool,
        radius: u32,
        weight_buffer: &wgpu::Buffer,
        label: &str,
    ) {
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let params = MaskBlurParams {
            radius,
            invert_mask: u32::from(invert_mask),
            step,
            source_origin: source.origin,
            destination_origin: destination.origin,
            destination_size: [destination.width, destination.height],
            canvas_size: [destination.canvas.0, destination.canvas.1],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mask blur parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mask blur bind group"),
            layout: &self.mask_blur.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weight_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.mask_blur.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let (x, y) = workgroups(
                destination.width,
                destination.height,
                WORKGROUP_X,
                WORKGROUP_Y,
            );
            pass.dispatch_workgroups(x, y, 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn apply_mask_combine(
        &self,
        left: &GpuMask,
        right: &GpuMask,
        operation: MaskCombineOp,
        invert_left: bool,
        invert_right: bool,
    ) -> GpuMask {
        let destination = self.create_mask_like(left.region(), left.canvas, "mask combine");
        let params = MaskCombineParams {
            operation: operation.shader_id(),
            invert_left: u32::from(invert_left),
            invert_right: u32::from(invert_right),
            _padding: 0,
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mask combine parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let left_view = left
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let right_view = right
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mask combine bind group"),
            layout: &self.mask_combine.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&left_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&right_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.mask_combine,
            &bind_group,
            left.width,
            left.height,
            "mask combine",
        );
        destination
    }

    fn apply_blend(
        &self,
        base: &GpuImage,
        adjusted: &GpuImage,
        mask: &GpuMask,
        invert_mask: bool,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(base, "masked blend");
        let params = BlendParams {
            invert_mask: u32::from(invert_mask),
            _padding: [0; 3],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("masked blend parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let base_view = base
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let adjusted_view = adjusted
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mask_view = mask
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("masked blend bind group"),
            layout: &self.blend.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&adjusted_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.blend,
            &bind_group,
            base.width,
            base.height,
            "masked blend",
        );
        Ok(destination)
    }

    fn apply_lut(&self, source: &GpuImage, lut: &Lut) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "LUT");
        let mut gpu_luts = self
            .gpu_luts
            .lock()
            .map_err(|_| Error::render("GPU LUT cache lock is poisoned"))?;
        if !gpu_luts.contains_key(lut.id()) {
            let data = lut.gpu_data();
            let byte_len = u64::try_from(std::mem::size_of_val(data.as_slice()))
                .map_err(|_| Error::render("LUT byte size overflow"))?;
            if byte_len > self.capabilities.max_storage_buffer_binding_size {
                return Err(Error::capability(format!(
                    "LUT {} needs {byte_len} bytes but the adapter storage-buffer limit is {}",
                    lut.id(),
                    self.capabilities.max_storage_buffer_binding_size
                )));
            }
            let buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("LUT storage"),
                    contents: bytemuck::cast_slice(&data),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            gpu_luts.insert(
                lut.id().to_string(),
                GpuLut {
                    buffer,
                    dimension: lut.dimension(),
                    size: lut.size(),
                    domain_min: lut.domain_min(),
                    domain_max: lut.domain_max(),
                },
            );
        }
        let gpu_lut = gpu_luts
            .get(lut.id())
            .ok_or_else(|| Error::render("LUT was not inserted into the GPU cache"))?;
        let params = LutParams {
            dimension: u32::from(gpu_lut.dimension == LutDimension::ThreeD),
            size: gpu_lut.size,
            _padding: [0; 2],
            domain_min: [
                gpu_lut.domain_min[0],
                gpu_lut.domain_min[1],
                gpu_lut.domain_min[2],
                0.0,
            ],
            domain_max: [
                gpu_lut.domain_max[0],
                gpu_lut.domain_max[1],
                gpu_lut.domain_max[2],
                0.0,
            ],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("LUT parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("LUT bind group"),
            layout: &self.lut.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu_lut.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(&self.lut, &bind_group, source.width, source.height, "LUT");
        Ok(destination)
    }

    fn apply_color_conversion(
        &self,
        source: &GpuImage,
        source_space: ColorSpace,
        destination_space: ColorSpace,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "color conversion");
        let matrix = linear_to_linear(source_space, destination_space);
        let params = ColorConvertParams {
            matrix: matrix_rows(matrix),
            decode: u32::from(source_space.is_encoded()),
            encode: u32::from(destination_space.is_encoded()),
            _padding: [0; 2],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("color conversion parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("color conversion bind group"),
            layout: &self.color_convert.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.color_convert,
            &bind_group,
            source.width,
            source.height,
            "color conversion",
        );
        Ok(destination)
    }

    fn apply_opacity(&self, source: &GpuImage, opacity: f32) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "opacity");
        let params = OpacityParams {
            opacity,
            _padding: [0.0; 3],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("opacity parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("opacity bind group"),
            layout: &self.opacity.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.opacity,
            &bind_group,
            source.width,
            source.height,
            "opacity",
        );
        Ok(destination)
    }

    fn apply_composite(
        &self,
        base: &GpuImage,
        top: &GpuImage,
        mode: BlendMode,
        opacity: f32,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(base, "composite");
        let params = CompositeParams {
            mode: mode.shader_id(),
            _padding: [0; 3],
        };
        let opacity = OpacityParams {
            opacity,
            _padding: [0.0; 3],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("composite parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let opacity_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("composite opacity parameters"),
                contents: bytemuck::bytes_of(&opacity),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let base_view = base
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let top_view = top
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite bind group"),
            layout: &self.composite.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&top_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: opacity_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.composite,
            &bind_group,
            base.width,
            base.height,
            "composite",
        );
        Ok(destination)
    }

    fn apply_masked_exposure(
        &self,
        source: &GpuImage,
        mask: &GpuMask,
        ev: f32,
        invert_mask: bool,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "masked exposure");
        let params = MaskedExposureParams {
            ev,
            invert_mask: u32::from(invert_mask),
            _padding: [0; 2],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("masked exposure parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mask_view = mask
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("masked exposure bind group"),
            layout: &self.masked_exposure.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.masked_exposure,
            &bind_group,
            source.width,
            source.height,
            "masked exposure",
        );
        Ok(destination)
    }

    fn apply_selective_color(
        &self,
        source: &GpuImage,
        settings: crate::SelectiveColorSettings,
    ) -> Result<GpuImage> {
        let destination = self.create_float_like(source, "selective color");
        let params = SelectiveColorUniform {
            hue_center_degrees: settings.hue,
            hue_range_degrees: settings.hue_range,
            feather_degrees: settings.feather,
            hue_shift_degrees: settings.hue_shift,
            saturation_shift: settings.saturation_shift,
            lightness_shift: settings.lightness_shift,
            _padding: [0.0; 2],
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("selective color parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("selective color bind group"),
            layout: &self.selective_color.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.selective_color,
            &bind_group,
            source.width,
            source.height,
            "selective color",
        );
        Ok(destination)
    }

    fn dispatch(
        &self,
        kernel: &Kernel,
        bind_group: &wgpu::BindGroup,
        width: u32,
        height: u32,
        label: &str,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            let (x, y) = workgroups(width, height, WORKGROUP_X, WORKGROUP_Y);
            pass.dispatch_workgroups(x, y, 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn create_float_texture(
        &self,
        region: PixelRegion,
        canvas: (u32, u32),
        label: &str,
    ) -> GpuImage {
        #[cfg(test)]
        self.record_allocation(label, region.width, region.height);
        #[cfg(test)]
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        #[cfg(not(test))]
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: extent(region.width, region.height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage,
            view_formats: &[],
        });
        GpuImage {
            texture,
            width: region.width,
            height: region.height,
            origin: region.origin(),
            canvas,
        }
    }

    fn create_float_like(&self, source: &GpuImage, label: &str) -> GpuImage {
        self.create_float_texture(source.region(), source.canvas, label)
    }

    fn create_mask_texture(&self, region: PixelRegion, canvas: (u32, u32), label: &str) -> GpuMask {
        #[cfg(test)]
        self.record_allocation(label, region.width, region.height);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: extent(region.width, region.height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        GpuMask {
            texture,
            width: region.width,
            height: region.height,
            origin: region.origin(),
            canvas,
        }
    }

    fn create_mask_like(&self, region: PixelRegion, canvas: (u32, u32), label: &str) -> GpuMask {
        self.create_mask_texture(region, canvas, label)
    }

    fn encode_output(
        &self,
        source: &GpuImage,
        settings: OutputSettings,
        region: PixelRegion,
        label: &str,
    ) -> Result<GpuImage> {
        let destination = self.create_output_texture(source.region(), source.canvas, label);
        let destination_view = destination
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let matrix = rec2020_to(settings.color_space);
        let params = OutputParams {
            matrix_0: [matrix[0][0], matrix[0][1], matrix[0][2], 0.0],
            matrix_1: [matrix[1][0], matrix[1][1], matrix[1][2], 0.0],
            matrix_2: [matrix[2][0], matrix[2][1], matrix[2][2], 0.0],
            origin: [region.x, region.y],
            gamut_mapping: match settings.gamut_mapping {
                GamutMapping::Clip => 0,
                GamutMapping::Compress => 1,
            },
            dither: match settings.dither {
                DitherMode::None => 0,
                DitherMode::Ordered8x8 => 1,
            },
        };
        let param_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("output parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let source_view = source
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("output bind group"),
            layout: &self.output.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&destination_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buffer.as_entire_binding(),
                },
            ],
        });
        self.dispatch(
            &self.output,
            &bind_group,
            source.width,
            source.height,
            label,
        );
        Ok(destination)
    }

    fn create_output_texture(
        &self,
        region: PixelRegion,
        canvas: (u32, u32),
        label: &str,
    ) -> GpuImage {
        #[cfg(test)]
        self.record_allocation(label, region.width, region.height);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: extent(region.width, region.height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        GpuImage {
            texture,
            width: region.width,
            height: region.height,
            origin: region.origin(),
            canvas,
        }
    }

    #[cfg(test)]
    fn record_allocation(&self, label: &str, width: u32, height: u32) {
        self.allocations
            .lock()
            .expect("allocation log lock is not poisoned")
            .push(TextureAllocation {
                label: label.to_string(),
                width,
                height,
            });
    }

    #[cfg(test)]
    fn take_allocations(&self) -> Vec<TextureAllocation> {
        std::mem::take(
            &mut *self
                .allocations
                .lock()
                .expect("allocation log lock is not poisoned"),
        )
    }

    #[cfg(test)]
    fn record_readback(&self, label: &str, bytes: u64) {
        self.readbacks
            .lock()
            .expect("readback log lock is not poisoned")
            .push(ReadbackAllocation {
                label: label.to_string(),
                bytes,
            });
    }

    #[cfg(test)]
    fn take_readbacks(&self) -> Vec<ReadbackAllocation> {
        std::mem::take(
            &mut *self
                .readbacks
                .lock()
                .expect("readback log lock is not poisoned"),
        )
    }
}

#[derive(Clone)]
struct GpuImage {
    texture: wgpu::Texture,
    width: u32,
    height: u32,
    origin: [u32; 2],
    canvas: (u32, u32),
}

impl GpuImage {
    fn region(&self) -> PixelRegion {
        PixelRegion::new(self.origin[0], self.origin[1], self.width, self.height)
    }
}

#[derive(Clone)]
struct GpuMask {
    texture: wgpu::Texture,
    width: u32,
    height: u32,
    origin: [u32; 2],
    canvas: (u32, u32),
}

impl GpuMask {
    fn region(&self) -> PixelRegion {
        PixelRegion::new(self.origin[0], self.origin[1], self.width, self.height)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CacheKind {
    Source,
    Image,
    Mask,
    Encoded,
}

impl CacheKind {
    fn name(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Image => "image",
            Self::Mask => "mask",
            Self::Encoded => "encoded",
        }
    }
}

#[derive(Clone)]
enum CachedResource {
    Source(GpuImage),
    Image(GpuImage),
    Mask(GpuMask),
    Encoded(GpuImage),
}

impl CachedResource {
    fn kind(&self) -> CacheKind {
        match self {
            Self::Source(_) => CacheKind::Source,
            Self::Image(_) => CacheKind::Image,
            Self::Mask(_) => CacheKind::Mask,
            Self::Encoded(_) => CacheKind::Encoded,
        }
    }
}

struct CacheEntry {
    resource: CachedResource,
    bytes: u64,
    last_used: u64,
    pins: u32,
}

struct RenderCache {
    budget_bytes: u64,
    used_bytes: u64,
    clock: u64,
    entries: HashMap<String, CacheEntry>,
}

impl RenderCache {
    fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            clock: 0,
            entries: HashMap::new(),
        }
    }

    fn lookup(&mut self, key: &str, kind: CacheKind) -> Result<Option<CachedResource>> {
        self.clock = self.clock.saturating_add(1);
        let Some(entry) = self.entries.get_mut(key) else {
            return Ok(None);
        };
        if entry.resource.kind() != kind {
            return Err(Error::render(format!(
                "render cache key has kind {}; expected {}",
                entry.resource.kind().name(),
                kind.name()
            )));
        }
        entry.pins = entry
            .pins
            .checked_add(1)
            .ok_or_else(|| Error::render("render cache pin count overflow"))?;
        entry.last_used = self.clock;
        Ok(Some(entry.resource.clone()))
    }

    fn insert(&mut self, key: String, resource: CachedResource, bytes: u64) -> (u64, bool) {
        if bytes > self.budget_bytes {
            return (0, false);
        }

        if self.entries.get(&key).is_some_and(|entry| entry.pins > 0) {
            return (0, false);
        }

        let previous_bytes = self.entries.get(&key).map_or(0, |entry| entry.bytes);
        let bytes_over_budget = self
            .used_bytes
            .saturating_sub(previous_bytes)
            .saturating_add(bytes)
            .saturating_sub(self.budget_bytes);

        let mut victims: Vec<_> = self
            .entries
            .iter()
            .filter(|(candidate, entry)| candidate.as_str() != key.as_str() && entry.pins == 0)
            .map(|(candidate, entry)| (entry.last_used, candidate.clone(), entry.bytes))
            .collect();
        victims.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
        let mut freed_bytes = 0_u64;
        let mut evicted_keys = Vec::new();
        for (_, victim, victim_bytes) in victims {
            if freed_bytes >= bytes_over_budget {
                break;
            }
            freed_bytes = freed_bytes.saturating_add(victim_bytes);
            evicted_keys.push(victim);
        }
        if freed_bytes < bytes_over_budget {
            return (0, false);
        }

        if self.entries.remove(&key).is_some() {
            self.used_bytes = self.used_bytes.saturating_sub(previous_bytes);
        }
        for victim in &evicted_keys {
            if let Some(entry) = self.entries.remove(victim) {
                self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
            }
        }

        self.clock = self.clock.saturating_add(1);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(
            key,
            CacheEntry {
                resource,
                bytes,
                last_used: self.clock,
                pins: 1,
            },
        );
        (evicted_keys.len() as u64, true)
    }

    fn unpin(&mut self, key: &str) {
        let Some(entry) = self.entries.get_mut(key) else {
            return;
        };
        entry.pins = entry.pins.saturating_sub(1);
    }
}

struct RenderContext<'a> {
    graph: &'a Graph,
    definition: (u32, u32),
    execution: (u32, u32),
    schedule: RenderSchedule,
    source_cache: HashMap<(NodeId, PixelRegion), GpuImage>,
    image_cache: HashMap<(NodeId, PixelRegion), GpuImage>,
    mask_cache: HashMap<(NodeId, PixelRegion), GpuMask>,
    node_keys: HashMap<NodeId, String>,
    render_cache: &'a Mutex<RenderCache>,
    shader_manifest: &'static str,
    cache_enabled: bool,
    pinned_keys: Vec<String>,
    cache_hits: u32,
    cache_misses: u32,
    cache_evictions: u64,
}

impl<'a> RenderContext<'a> {
    fn new(
        graph: &'a Graph,
        root: NodeId,
        execution: (u32, u32),
        _region: PixelRegion,
        schedule: RenderSchedule,
        render_cache: &'a Mutex<RenderCache>,
        cache_enabled: bool,
    ) -> Result<Self> {
        let definition = if graph.node(root)?.is_image() {
            graph.image_dimensions(root)?
        } else {
            graph.mask_dimensions(MaskId::from_node_id(root))?
        };
        Ok(Self {
            graph,
            definition,
            execution,
            schedule,
            source_cache: HashMap::new(),
            image_cache: HashMap::new(),
            mask_cache: HashMap::new(),
            node_keys: HashMap::new(),
            render_cache,
            shader_manifest: shader_manifest_hash(),
            cache_enabled,
            pinned_keys: Vec::new(),
            cache_hits: 0,
            cache_misses: 0,
            cache_evictions: 0,
        })
    }

    fn execution_for_dimensions(&self, definition: (u32, u32)) -> Result<(u32, u32)> {
        if self.definition == self.execution {
            return Ok(definition);
        }
        Ok((
            scale_dimension(definition.0, self.execution.0, self.definition.0),
            scale_dimension(definition.1, self.execution.1, self.definition.1),
        ))
    }

    fn image_execution(&self, node: NodeId) -> Result<(u32, u32)> {
        self.execution_for_dimensions(self.graph.image_dimensions(node)?)
    }

    fn mask_execution(&self, mask: MaskId) -> Result<(u32, u32)> {
        self.execution_for_dimensions(self.graph.mask_dimensions(mask)?)
    }

    fn cache_key(&mut self, node: NodeId, kind: CacheKind, region: PixelRegion) -> Result<String> {
        let node_hash = if let Some(hash) = self.node_keys.get(&node) {
            hash.clone()
        } else {
            let hash = self.graph.node_hash(node)?;
            self.node_keys.insert(node, hash.clone());
            hash
        };
        let (execution, canvas, mode, tile_width, tile_height) = if kind == CacheKind::Source {
            let Node::Decoded { image, .. } = self.graph.node(node)? else {
                return Err(Error::render(
                    "source cache key requested for a non-source node",
                ));
            };
            let canvas = (image.width(), image.height());
            match self.schedule {
                RenderSchedule::FullFrame => {
                    (None, canvas, ExecutionMode::FullFrame, canvas.0, canvas.1)
                }
                RenderSchedule::Tiled {
                    tile_width,
                    tile_height,
                } => (None, canvas, ExecutionMode::Tiled, tile_width, tile_height),
            }
        } else {
            let execution = match kind {
                CacheKind::Image => self.image_execution(node)?,
                CacheKind::Mask => self.mask_execution(MaskId::from_node_id(node))?,
                CacheKind::Encoded => self.execution,
                CacheKind::Source => unreachable!("source handled above"),
            };
            let (tile_width, tile_height) = self.schedule.tile_size(self.execution);
            (
                Some(execution),
                execution,
                self.schedule.mode(),
                tile_width,
                tile_height,
            )
        };
        Ok(cache_key(
            kind,
            &node_hash,
            execution,
            self.shader_manifest,
            TilingContract {
                mode,
                tile_width,
                tile_height,
                canvas,
                region,
            },
        ))
    }

    fn lookup(
        &mut self,
        node: NodeId,
        kind: CacheKind,
        region: PixelRegion,
    ) -> Result<Option<CachedResource>> {
        if !self.cache_enabled {
            return Ok(None);
        }
        let key = self.cache_key(node, kind, region)?;
        let mut cache = self
            .render_cache
            .lock()
            .map_err(|_| Error::render("render cache lock is poisoned"))?;
        let resource = cache.lookup(&key, kind)?;
        drop(cache);
        if resource.is_some() {
            self.cache_hits = self.cache_hits.saturating_add(1);
            self.pinned_keys.push(key);
        } else {
            self.cache_misses = self.cache_misses.saturating_add(1);
        }
        Ok(resource)
    }

    fn store(&mut self, key: &str, resource: CachedResource, bytes: u64) -> Result<()> {
        if !self.cache_enabled {
            return Ok(());
        }
        let mut cache = self
            .render_cache
            .lock()
            .map_err(|_| Error::render("render cache lock is poisoned"))?;
        let (evictions, inserted) = cache.insert(key.to_string(), resource, bytes);
        drop(cache);
        self.cache_evictions = self.cache_evictions.saturating_add(evictions);
        if inserted {
            self.pinned_keys.push(key.to_string());
        }
        Ok(())
    }

    fn cache_diagnostics(&self) -> CacheDiagnostics {
        let (used_bytes, budget_bytes) = self
            .render_cache
            .lock()
            .map_or((0, 0), |cache| (cache.used_bytes, cache.budget_bytes));
        CacheDiagnostics {
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            cache_evictions: self.cache_evictions,
            cache_used_bytes: used_bytes,
            cache_budget_bytes: budget_bytes,
            cache_bypassed: !self.cache_enabled,
        }
    }
}

impl Drop for RenderContext<'_> {
    fn drop(&mut self) {
        let Ok(mut cache) = self.render_cache.lock() else {
            return;
        };
        for key in &self.pinned_keys {
            cache.unpin(key);
        }
    }
}

#[derive(Clone, Copy)]
struct CacheDiagnostics {
    cache_hits: u32,
    cache_misses: u32,
    cache_evictions: u64,
    cache_used_bytes: u64,
    cache_budget_bytes: u64,
    cache_bypassed: bool,
}

impl RenderDiagnostics {
    fn with_cache(mut self, diagnostics: CacheDiagnostics) -> Self {
        self.cache_hits = diagnostics.cache_hits;
        self.cache_misses = diagnostics.cache_misses;
        self.cache_evictions = diagnostics.cache_evictions;
        self.cache_used_bytes = diagnostics.cache_used_bytes;
        self.cache_budget_bytes = diagnostics.cache_budget_bytes;
        self.cache_bypassed = diagnostics.cache_bypassed;
        self
    }
}

fn shader_manifest_hash() -> &'static str {
    debug_assert!(SHADER_MANIFEST.contains(COLOR_MATH_VERSION));
    SHADER_MANIFEST
}

fn cache_key(
    kind: CacheKind,
    node_hash: &str,
    execution: Option<(u32, u32)>,
    shader_manifest: &str,
    tiling: TilingContract,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"calotype render cache\0");
    hasher.update(CACHE_SCHEMA_VERSION.to_le_bytes());
    hasher.update(kind.name().as_bytes());
    hasher.update(b"\0");
    hasher.update(node_hash.as_bytes());
    hasher.update(b"\0");
    if let Some((width, height)) = execution {
        hasher.update(b"dimensions\0");
        hasher.update(width.to_le_bytes());
        hasher.update(height.to_le_bytes());
    } else {
        hasher.update(b"dimensionless\0");
    }
    hasher.update(tiling.mode.name().as_bytes());
    hasher.update(tiling.tile_width.to_le_bytes());
    hasher.update(tiling.tile_height.to_le_bytes());
    hasher.update(tiling.canvas.0.to_le_bytes());
    hasher.update(tiling.canvas.1.to_le_bytes());
    hasher.update(tiling.region.x.to_le_bytes());
    hasher.update(tiling.region.y.to_le_bytes());
    hasher.update(tiling.region.width.to_le_bytes());
    hasher.update(tiling.region.height.to_le_bytes());
    hasher.update(shader_manifest.as_bytes());
    format!("sha256:{:x}", hasher.finalize())
}

#[derive(Clone, Copy)]
struct TilingContract {
    mode: ExecutionMode,
    tile_width: u32,
    tile_height: u32,
    canvas: (u32, u32),
    region: PixelRegion,
}

fn texture_bytes(width: u32, height: u32, bytes_per_pixel: u64) -> Result<u64> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(bytes_per_pixel))
        .ok_or_else(|| Error::render("render cache texture size overflow"))
}

fn validate_render_dimensions(definition: (u32, u32), execution: (u32, u32)) -> Result<()> {
    for (label, (width, height)) in [("source", definition), ("render execution", execution)] {
        if width == 0 || height == 0 {
            return Err(Error::render(format!(
                "{label} dimensions must be positive, got {width}x{height}"
            )));
        }
        let bytes = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| Error::render(format!("{label} dimensions overflow")))?;
        if bytes > usize::MAX as u64 {
            return Err(Error::image_too_large(format!(
                "{label} dimensions {width}x{height} exceed the host address space"
            )));
        }
    }
    Ok(())
}

fn choose_schedule(
    graph: &Graph,
    root: NodeId,
    definition: (u32, u32),
    execution: (u32, u32),
    capabilities: &GpuCapabilities,
    memory_budget_bytes: u64,
) -> Result<RenderSchedule> {
    let halo = cumulative_halo(graph, root, execution)?;
    let full_texture_fits = capabilities.texture_fits(definition.0, definition.1)
        && capabilities.texture_fits(execution.0, execution.1);
    let full_dispatch_fits = capabilities.dispatch_fits(execution.0, execution.1);
    let full_estimate =
        estimate_full_frame_bytes(graph, root, definition, execution, capabilities)?;
    if full_texture_fits && full_dispatch_fits && full_estimate <= memory_budget_bytes {
        return Ok(RenderSchedule::FullFrame);
    }

    let max_workgroup_span = capabilities
        .max_compute_workgroups_per_dimension
        .saturating_mul(WORKGROUP_X);
    let texture_core_width = capabilities
        .max_texture_dimension_2d
        .saturating_sub(halo.saturating_mul(2));
    let texture_core_height = capabilities
        .max_texture_dimension_2d
        .saturating_sub(halo.saturating_mul(2));
    if texture_core_width == 0 || texture_core_height == 0 {
        return Err(Error::image_too_large(format!(
            "mask blur halo {halo} leaves no usable tile within the adapter maximum texture dimension {}",
            capabilities.max_texture_dimension_2d
        )));
    }

    let mut tile_width = DEFAULT_TILE_SIZE
        .min(execution.0)
        .min(texture_core_width)
        .min(max_workgroup_span.max(WORKGROUP_X));
    let mut tile_height = DEFAULT_TILE_SIZE
        .min(execution.1)
        .min(texture_core_height)
        .min(max_workgroup_span.max(WORKGROUP_Y));

    while tile_width > 0 && tile_height > 0 {
        let tile_extent = (tile_width, tile_height);
        let expanded_extent =
            maximum_expanded_tile_extent(tile_width, tile_height, halo, execution);
        let textures_fit = capabilities.texture_fits(expanded_extent.0, expanded_extent.1)
            && capabilities.dispatch_fits(expanded_extent.0, expanded_extent.1);
        let sources_fit = decoded_sources_fit_tile(
            graph,
            root,
            definition,
            execution,
            expanded_extent,
            capabilities.max_texture_dimension_2d,
        )?;
        let required_extents_fit = {
            let mut extents = RequiredExtents::default();
            collect_required_extents(
                graph,
                root,
                tile_extent,
                definition,
                execution,
                &mut extents,
            )?;
            estimate_required_bytes(
                graph,
                definition,
                execution,
                &extents,
                tile_extent,
                capabilities,
            )? != u64::MAX
        };
        let estimate = estimate_tiled_bytes(
            graph,
            root,
            definition,
            execution,
            tile_extent,
            expanded_extent,
            capabilities,
        )?;
        if textures_fit && sources_fit && required_extents_fit && estimate <= memory_budget_bytes {
            return Ok(RenderSchedule::Tiled {
                tile_width,
                tile_height,
            });
        }

        let dispatch_fits = capabilities.dispatch_fits(expanded_extent.0, expanded_extent.1);
        let width_violates = expanded_extent.0 > capabilities.max_texture_dimension_2d
            || !dispatch_fits
            || !sources_fit
            || !required_extents_fit
            || estimate > memory_budget_bytes;
        let height_violates = expanded_extent.1 > capabilities.max_texture_dimension_2d
            || !dispatch_fits
            || !sources_fit
            || !required_extents_fit
            || estimate > memory_budget_bytes;
        let next_width = if width_violates {
            (tile_width / 2).max(1)
        } else {
            tile_width
        };
        let next_height = if height_violates {
            (tile_height / 2).max(1)
        } else {
            tile_height
        };
        if next_width == tile_width && next_height == tile_height {
            break;
        }
        if width_violates {
            tile_width = next_width;
        }
        if height_violates {
            tile_height = next_height;
        }
    }

    let expanded_extent = maximum_expanded_tile_extent(1, 1, halo, execution);
    let estimate = estimate_tiled_bytes(
        graph,
        root,
        definition,
        execution,
        (1, 1),
        expanded_extent,
        capabilities,
    )?;
    Err(Error::image_too_large(format!(
        "the {memory_budget_bytes}-byte memory budget or adapter limits cannot hold a 1x1 tile with its {expanded_extent:?} expanded working set estimated at {estimate} bytes"
    )))
}

fn cumulative_halo(graph: &Graph, node: NodeId, execution: (u32, u32)) -> Result<u32> {
    let value = graph.node(node)?;
    if value.resolution_semantics() == crate::graph::ResolutionSemantics::OutputEncoding {
        return Err(Error::render(
            "render plans must be rooted at an image or mask node, not an output encoder",
        ));
    }
    let own = match value.halo_semantics(execution) {
        HaloSemantics::None => 0,
        HaloSemantics::Pixels(radius) => radius,
    };
    let mut child_halo = 0;
    match graph.node(node)? {
        Node::Synthetic { .. }
        | Node::Decoded { .. }
        | Node::Scalar { .. }
        | Node::LutResource { .. }
        | Node::Output { .. } => {}
        Node::Exposure { input, .. }
        | Node::WhiteBalance { input, .. }
        | Node::Saturation { input, .. }
        | Node::Contrast { input, .. }
        | Node::LogToneCurve { input, .. }
        | Node::BlackWhitePoint { input, .. }
        | Node::ToneZone { input, .. }
        | Node::RgbCurve { input, .. }
        | Node::OklchAdjust { input, .. }
        | Node::HueBands { input, .. }
        | Node::BlackWhiteMix { input, .. }
        | Node::GaussianBlur { input, .. }
        | Node::LocalContrast { input, .. }
        | Node::EdgeAwareDenoise { input, .. }
        | Node::Crop { input, .. }
        | Node::Rotate { input, .. }
        | Node::Scale { input, .. }
        | Node::ThreeWayGrade { input, .. }
        | Node::SelectiveColor { input, .. }
        | Node::Lut1d { input, .. }
        | Node::Lut3d { input, .. }
        | Node::ColorConvert { input, .. }
        | Node::Opacity { input, .. }
        | Node::LuminanceRangeMask { input, .. }
        | Node::LinearGradientMask { input, .. }
        | Node::RadialMask { input, .. }
        | Node::ColorRangeMask { input, .. }
        | Node::BrushMask { input, .. } => {
            child_halo = cumulative_halo(graph, *input, execution)?;
        }
        Node::Blend {
            base,
            adjusted,
            mask,
        } => {
            child_halo = cumulative_halo(graph, *base, execution)?
                .max(cumulative_halo(graph, *adjusted, execution)?)
                .max(cumulative_halo(graph, mask.node_id(), execution)?);
        }
        Node::Composite { base, top, .. } => {
            child_halo = cumulative_halo(graph, *base, execution)?
                .max(cumulative_halo(graph, *top, execution)?);
        }
        Node::MaskBlur { input, .. } => {
            child_halo = cumulative_halo(graph, input.node_id(), execution)?;
        }
        Node::RasterMask { .. } => {}
        Node::MaskTransform { input, .. } => {
            child_halo = cumulative_halo(graph, input.node_id(), execution)?;
        }
        Node::MaskInvert { input } => {
            child_halo = cumulative_halo(graph, input.node_id(), execution)?;
        }
        Node::MaskCombine { left, right, .. } => {
            child_halo = cumulative_halo(graph, left.node_id(), execution)?.max(cumulative_halo(
                graph,
                right.node_id(),
                execution,
            )?);
        }
    }
    Ok(own.saturating_add(child_halo))
}

#[derive(Default)]
struct RequiredExtents {
    images: HashMap<NodeId, (u32, u32)>,
    masks: HashMap<NodeId, (u32, u32)>,
}

fn execution_dimensions_for_definition(
    definition: (u32, u32),
    root_definition: (u32, u32),
    root_execution: (u32, u32),
) -> Result<(u32, u32)> {
    if definition == root_definition {
        return Ok(root_execution);
    }
    Ok((
        scale_dimension(definition.0, root_execution.0, root_definition.0),
        scale_dimension(definition.1, root_execution.1, root_definition.1),
    ))
}

fn collect_required_extents(
    graph: &Graph,
    node: NodeId,
    consumer_extent: (u32, u32),
    root_definition: (u32, u32),
    root_execution: (u32, u32),
    extents: &mut RequiredExtents,
) -> Result<()> {
    let value = graph.node(node)?;
    let definition = if value.is_image() {
        graph.image_dimensions(node)?
    } else if matches!(
        value,
        Node::LuminanceRangeMask { .. }
            | Node::LinearGradientMask { .. }
            | Node::RadialMask { .. }
            | Node::ColorRangeMask { .. }
            | Node::BrushMask { .. }
            | Node::RasterMask { .. }
            | Node::MaskTransform { .. }
            | Node::MaskBlur { .. }
            | Node::MaskInvert { .. }
            | Node::MaskCombine { .. }
    ) {
        graph.mask_dimensions(MaskId::from_node_id(node))?
    } else {
        return Ok(());
    };
    let execution =
        execution_dimensions_for_definition(definition, root_definition, root_execution)?;
    let required = (
        consumer_extent.0.min(execution.0).max(1),
        consumer_extent.1.min(execution.1).max(1),
    );
    let map = if value.is_image() {
        &mut extents.images
    } else {
        &mut extents.masks
    };
    let changed = match map.get(&node) {
        Some(previous) => required.0 > previous.0 || required.1 > previous.1,
        None => true,
    };
    let entry = map.entry(node).or_insert(required);
    entry.0 = entry.0.max(required.0);
    entry.1 = entry.1.max(required.1);
    if !changed {
        return Ok(());
    }

    match value {
        Node::Synthetic { .. }
        | Node::Decoded { .. }
        | Node::Scalar { .. }
        | Node::LutResource { .. }
        | Node::LinearGradientMask { .. }
        | Node::RadialMask { .. }
        | Node::BrushMask { .. }
        | Node::RasterMask { .. }
        | Node::Output { .. } => {}
        Node::Exposure { input, .. }
        | Node::WhiteBalance { input, .. }
        | Node::Saturation { input, .. }
        | Node::Contrast { input, .. }
        | Node::LogToneCurve { input, .. }
        | Node::BlackWhitePoint { input, .. }
        | Node::ToneZone { input, .. }
        | Node::RgbCurve { input, .. }
        | Node::OklchAdjust { input, .. }
        | Node::HueBands { input, .. }
        | Node::BlackWhiteMix { input, .. }
        | Node::ThreeWayGrade { input, .. }
        | Node::SelectiveColor { input, .. }
        | Node::Lut1d { input, .. }
        | Node::Lut3d { input, .. }
        | Node::ColorConvert { input, .. }
        | Node::Opacity { input, .. }
        | Node::LuminanceRangeMask { input, .. }
        | Node::ColorRangeMask { input, .. } => {
            collect_required_extents(
                graph,
                *input,
                required,
                root_definition,
                root_execution,
                extents,
            )?;
        }
        Node::GaussianBlur { input, settings } => {
            let radius = settings.radius(execution);
            let input_extent =
                maximum_expanded_tile_extent(required.0, required.1, radius, execution);
            collect_required_extents(
                graph,
                *input,
                input_extent,
                root_definition,
                root_execution,
                extents,
            )?;
        }
        Node::LocalContrast { input, settings } => {
            let radius = settings.radius(execution);
            let input_extent =
                maximum_expanded_tile_extent(required.0, required.1, radius, execution);
            collect_required_extents(
                graph,
                *input,
                input_extent,
                root_definition,
                root_execution,
                extents,
            )?;
        }
        Node::EdgeAwareDenoise { input, settings } => {
            let radius = settings.radius(execution);
            let input_extent =
                maximum_expanded_tile_extent(required.0, required.1, radius, execution);
            collect_required_extents(
                graph,
                *input,
                input_extent,
                root_definition,
                root_execution,
                extents,
            )?;
        }
        Node::Crop { input, .. } | Node::Rotate { input, .. } | Node::Scale { input, .. } => {
            let source_definition = graph.image_dimensions(*input)?;
            let source_execution = execution_dimensions_for_definition(
                source_definition,
                root_definition,
                root_execution,
            )?;
            let inverse = graph.frame_affine_from_parent(node)?.invert()?;
            let source_extent = transformed_required_extent(
                required,
                definition,
                execution,
                source_definition,
                source_execution,
                inverse,
            );
            collect_required_extents(
                graph,
                *input,
                source_extent,
                root_definition,
                root_execution,
                extents,
            )?;
        }
        Node::Blend {
            base,
            adjusted,
            mask,
        } => {
            for input in [*base, *adjusted, mask.node_id()] {
                collect_required_extents(
                    graph,
                    input,
                    required,
                    root_definition,
                    root_execution,
                    extents,
                )?;
            }
        }
        Node::Composite { base, top, .. } => {
            for input in [*base, *top] {
                collect_required_extents(
                    graph,
                    input,
                    required,
                    root_definition,
                    root_execution,
                    extents,
                )?;
            }
        }
        Node::MaskTransform { input, target } => {
            let source_definition = graph.mask_dimensions(*input)?;
            let source_execution = execution_dimensions_for_definition(
                source_definition,
                root_definition,
                root_execution,
            )?;
            let target_definition = graph.image_dimensions(*target)?;
            let inverse = graph
                .frame_affine(graph.mask_frame(*input)?, graph.image_frame(*target))?
                .invert()?;
            let source_extent = transformed_required_extent(
                required,
                target_definition,
                execution,
                source_definition,
                source_execution,
                inverse,
            );
            collect_required_extents(
                graph,
                input.node_id(),
                source_extent,
                root_definition,
                root_execution,
                extents,
            )?;
        }
        Node::MaskBlur { input, settings } => {
            let radius = settings.radius(execution);
            let input_extent =
                maximum_expanded_tile_extent(required.0, required.1, radius, execution);
            collect_required_extents(
                graph,
                input.node_id(),
                input_extent,
                root_definition,
                root_execution,
                extents,
            )?;
        }
        Node::MaskInvert { input } => {
            collect_required_extents(
                graph,
                input.node_id(),
                required,
                root_definition,
                root_execution,
                extents,
            )?;
        }
        Node::MaskCombine { left, right, .. } => {
            for input in [left.node_id(), right.node_id()] {
                collect_required_extents(
                    graph,
                    input,
                    required,
                    root_definition,
                    root_execution,
                    extents,
                )?;
            }
        }
    }
    Ok(())
}

fn transformed_required_extent(
    target_extent: (u32, u32),
    target_definition: (u32, u32),
    target_execution: (u32, u32),
    source_definition: (u32, u32),
    source_execution: (u32, u32),
    inverse: Affine2,
) -> (u32, u32) {
    let target_definition_extent = (
        (u64::from(target_extent.0) * u64::from(target_definition.0))
            .div_ceil(u64::from(target_execution.0))
            .saturating_add(2)
            .min(u64::from(u32::MAX)) as u32,
        (u64::from(target_extent.1) * u64::from(target_definition.1))
            .div_ceil(u64::from(target_execution.1))
            .saturating_add(2)
            .min(u64::from(u32::MAX)) as u32,
    );
    let (source_definition_width, source_definition_height) =
        transformed_extent(target_definition_extent, inverse).unwrap_or((u32::MAX, u32::MAX));
    (
        (u64::from(source_definition_width) * u64::from(source_execution.0))
            .div_ceil(u64::from(source_definition.0))
            .saturating_add(2)
            .min(u64::from(u32::MAX)) as u32,
        (u64::from(source_definition_height) * u64::from(source_execution.1))
            .div_ceil(u64::from(source_definition.1))
            .saturating_add(2)
            .min(u64::from(u32::MAX)) as u32,
    )
}

fn estimate_full_frame_bytes(
    graph: &Graph,
    root: NodeId,
    definition: (u32, u32),
    execution: (u32, u32),
    capabilities: &GpuCapabilities,
) -> Result<u64> {
    let mut extents = RequiredExtents::default();
    collect_required_extents(graph, root, execution, definition, execution, &mut extents)?;
    let bytes = estimate_required_bytes(
        graph,
        definition,
        execution,
        &extents,
        execution,
        capabilities,
    )?;
    if !capabilities.texture_fits(definition.0, definition.1)
        && graph_has_decoded_source(graph, root)?
    {
        return Ok(u64::MAX);
    }
    Ok(bytes)
}

fn graph_has_decoded_source(graph: &Graph, node: NodeId) -> Result<bool> {
    let mut kinds = SourceKinds::default();
    collect_source_kinds(graph, node, &mut kinds)?;
    Ok(kinds.decoded)
}

fn estimate_tiled_bytes(
    graph: &Graph,
    root: NodeId,
    definition: (u32, u32),
    execution: (u32, u32),
    tile_extent: (u32, u32),
    _expanded_extent: (u32, u32),
    capabilities: &GpuCapabilities,
) -> Result<u64> {
    let mut extents = RequiredExtents::default();
    collect_required_extents(
        graph,
        root,
        tile_extent,
        definition,
        execution,
        &mut extents,
    )?;
    estimate_required_bytes(
        graph,
        definition,
        execution,
        &extents,
        tile_extent,
        capabilities,
    )
}

fn estimate_required_bytes(
    graph: &Graph,
    root_definition: (u32, u32),
    root_execution: (u32, u32),
    extents: &RequiredExtents,
    output_extent: (u32, u32),
    capabilities: &GpuCapabilities,
) -> Result<u64> {
    let mut bytes = 0_u64;
    for (node, extent) in &extents.images {
        if !capabilities.texture_fits(extent.0, extent.1)
            || !capabilities.dispatch_fits(extent.0, extent.1)
        {
            return Ok(u64::MAX);
        }
        let node_execution = execution_dimensions_for_definition(
            graph.image_dimensions(*node)?,
            root_definition,
            root_execution,
        )?;
        if matches!(graph.node(*node)?, Node::Decoded { image, .. } if (image.width(), image.height()) != node_execution)
        {
            let source_region = maximum_source_window_extent(
                graph.image_dimensions(*node)?,
                node_execution,
                *extent,
            );
            if !capabilities.texture_fits(source_region.0, source_region.1) {
                return Ok(u64::MAX);
            }
            bytes = bytes.saturating_add(texture_bytes(source_region.0, source_region.1, 16)?);
        }
        bytes = bytes.saturating_add(texture_bytes(extent.0, extent.1, 16)?);
        let extra = match graph.node(*node)? {
            Node::GaussianBlur { .. } => 1,
            Node::LocalContrast { .. } => 2,
            _ => 0,
        };
        bytes = bytes.saturating_add(texture_bytes(extent.0, extent.1, 16)? * extra);
    }
    for (node, extent) in &extents.masks {
        if !capabilities.texture_fits(extent.0, extent.1)
            || !capabilities.dispatch_fits(extent.0, extent.1)
        {
            return Ok(u64::MAX);
        }
        bytes = bytes.saturating_add(texture_bytes(extent.0, extent.1, 4)?);
        match graph.node(*node)? {
            Node::MaskBlur { .. } => {
                bytes = bytes.saturating_add(texture_bytes(extent.0, extent.1, 4)?);
            }
            Node::RasterMask { mask, .. } => {
                let node_execution = execution_dimensions_for_definition(
                    (mask.width(), mask.height()),
                    root_definition,
                    root_execution,
                )?;
                if (mask.width(), mask.height()) != node_execution {
                    let source_region = maximum_source_window_extent(
                        (mask.width(), mask.height()),
                        node_execution,
                        *extent,
                    );
                    if !capabilities.texture_fits(source_region.0, source_region.1) {
                        return Ok(u64::MAX);
                    }
                    bytes =
                        bytes.saturating_add(texture_bytes(source_region.0, source_region.1, 4)?);
                }
            }
            _ => {}
        }
    }
    bytes = bytes.saturating_add(texture_bytes(output_extent.0, output_extent.1, 4)?);
    Ok(bytes)
}

fn decoded_sources_fit_tile(
    graph: &Graph,
    root: NodeId,
    definition: (u32, u32),
    execution: (u32, u32),
    expanded_extent: (u32, u32),
    max_texture_dimension: u32,
) -> Result<bool> {
    let mut sources = SourceKinds::default();
    collect_source_kinds(graph, root, &mut sources)?;
    if execution == definition || !sources.decoded {
        return Ok(expanded_extent.0 <= max_texture_dimension
            && expanded_extent.1 <= max_texture_dimension);
    }
    Ok(sources.decoded_dimensions.iter().all(|source| {
        let extent = maximum_source_window_extent(*source, execution, expanded_extent);
        extent.0 <= max_texture_dimension && extent.1 <= max_texture_dimension
    }))
}

fn source_region_for_target(
    source: (u32, u32),
    target: (u32, u32),
    target_region: PixelRegion,
) -> PixelRegion {
    if source == target {
        return target_region;
    }
    let x0 = u64::from(target_region.x) * u64::from(source.0) / u64::from(target.0);
    let y0 = u64::from(target_region.y) * u64::from(source.1) / u64::from(target.1);
    let x1 = (u64::from(target_region.right()) * u64::from(source.0))
        .div_ceil(u64::from(target.0))
        .min(u64::from(source.0));
    let y1 = (u64::from(target_region.bottom()) * u64::from(source.1))
        .div_ceil(u64::from(target.1))
        .min(u64::from(source.1));
    PixelRegion::new(
        x0 as u32,
        y0 as u32,
        (x1 - x0).max(1) as u32,
        (y1 - y0).max(1) as u32,
    )
}

fn geometry_source_region(
    source_definition: (u32, u32),
    target_definition: (u32, u32),
    source_execution: (u32, u32),
    target_execution: (u32, u32),
    target_region: PixelRegion,
    inverse: Affine2,
) -> PixelRegion {
    let left =
        f64::from(target_region.x) * f64::from(target_definition.0) / f64::from(target_execution.0);
    let top =
        f64::from(target_region.y) * f64::from(target_definition.1) / f64::from(target_execution.1);
    let right = f64::from(target_region.right()) * f64::from(target_definition.0)
        / f64::from(target_execution.0);
    let bottom = f64::from(target_region.bottom()) * f64::from(target_definition.1)
        / f64::from(target_execution.1);
    let corners = [
        inverse.transform(left, top),
        inverse.transform(right, top),
        inverse.transform(left, bottom),
        inverse.transform(right, bottom),
    ];
    let min_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::INFINITY, f64::min);
    let max_x = corners
        .iter()
        .map(|point| point.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let min_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::INFINITY, f64::min);
    let max_y = corners
        .iter()
        .map(|point| point.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let x0 = ((min_x * f64::from(source_execution.0) / f64::from(source_definition.0)).floor()
        - 2.0)
        .clamp(0.0, f64::from(source_execution.0.saturating_sub(1))) as u32;
    let y0 = ((min_y * f64::from(source_execution.1) / f64::from(source_definition.1)).floor()
        - 2.0)
        .clamp(0.0, f64::from(source_execution.1.saturating_sub(1))) as u32;
    let x1 = ((max_x * f64::from(source_execution.0) / f64::from(source_definition.0)).ceil() + 2.0)
        .clamp(f64::from(x0 + 1), f64::from(source_execution.0)) as u32;
    let y1 = ((max_y * f64::from(source_execution.1) / f64::from(source_definition.1)).ceil() + 2.0)
        .clamp(f64::from(y0 + 1), f64::from(source_execution.1)) as u32;
    PixelRegion::new(x0, y0, x1 - x0, y1 - y0)
}

#[derive(Default)]
struct SourceKinds {
    decoded: bool,
    synthetic: bool,
    decoded_dimensions: Vec<(u32, u32)>,
}

fn source_resampling_policy(
    graph: &Graph,
    root: NodeId,
    definition: (u32, u32),
    execution: (u32, u32),
) -> Result<ResamplingPolicy> {
    if definition == execution {
        return Ok(ResamplingPolicy::None);
    }

    let mut sources = SourceKinds::default();
    collect_source_kinds(graph, root, &mut sources)?;
    match (sources.decoded, sources.synthetic) {
        (true, false) => Ok(ResamplingPolicy::AreaAverage),
        (false, true) => Ok(ResamplingPolicy::Procedural),
        (true, true) => Ok(ResamplingPolicy::Mixed),
        (false, false) => Err(Error::render("graph has no image source")),
    }
}

fn collect_source_kinds(graph: &Graph, node: NodeId, sources: &mut SourceKinds) -> Result<()> {
    match graph.node(node)? {
        Node::Synthetic { .. } => sources.synthetic = true,
        Node::Decoded { image, .. } => {
            sources.decoded = true;
            sources
                .decoded_dimensions
                .push((image.width(), image.height()));
        }
        Node::Exposure { input, .. }
        | Node::WhiteBalance { input, .. }
        | Node::Saturation { input, .. }
        | Node::Contrast { input, .. }
        | Node::LogToneCurve { input, .. }
        | Node::BlackWhitePoint { input, .. }
        | Node::ToneZone { input, .. }
        | Node::RgbCurve { input, .. }
        | Node::OklchAdjust { input, .. }
        | Node::HueBands { input, .. }
        | Node::BlackWhiteMix { input, .. }
        | Node::GaussianBlur { input, .. }
        | Node::LocalContrast { input, .. }
        | Node::EdgeAwareDenoise { input, .. }
        | Node::Crop { input, .. }
        | Node::Rotate { input, .. }
        | Node::Scale { input, .. }
        | Node::ThreeWayGrade { input, .. }
        | Node::SelectiveColor { input, .. }
        | Node::Lut1d { input, .. }
        | Node::Lut3d { input, .. }
        | Node::ColorConvert { input, .. }
        | Node::Opacity { input, .. } => collect_source_kinds(graph, *input, sources)?,
        Node::Blend { base, adjusted, .. } => {
            collect_source_kinds(graph, *base, sources)?;
            collect_source_kinds(graph, *adjusted, sources)?;
        }
        Node::Composite { base, top, .. } => {
            collect_source_kinds(graph, *base, sources)?;
            collect_source_kinds(graph, *top, sources)?;
        }
        Node::LuminanceRangeMask { input, .. }
        | Node::LinearGradientMask { input, .. }
        | Node::RadialMask { input, .. }
        | Node::ColorRangeMask { input, .. }
        | Node::BrushMask { input, .. } => collect_source_kinds(graph, *input, sources)?,
        Node::RasterMask { .. } => {}
        Node::MaskTransform { input, .. } => {
            collect_source_kinds(graph, input.node_id(), sources)?;
        }
        Node::MaskBlur { input, .. } => {
            collect_source_kinds(graph, input.node_id(), sources)?;
        }
        Node::MaskInvert { input } => collect_source_kinds(graph, input.node_id(), sources)?,
        Node::MaskCombine { left, right, .. } => {
            collect_source_kinds(graph, left.node_id(), sources)?;
            collect_source_kinds(graph, right.node_id(), sources)?;
        }
        Node::Scalar { .. } | Node::LutResource { .. } | Node::Output { .. } => {}
    }
    Ok(())
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl Kernel {
    fn downsample(device: &wgpu::Device) -> Self {
        let label = "preview downsample";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/downsample.wgsl"),
            bind_group_layout,
        )
    }

    fn exposure(device: &wgpu::Device) -> Self {
        let label = "exposure";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/exposure.wgsl"),
            bind_group_layout,
        )
    }

    fn output(device: &wgpu::Device) -> Self {
        let label = "output";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba8Unorm),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/output_encoding.wgsl"),
                "\n",
                include_str!("shaders/output.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn scope(device: &wgpu::Device) -> Self {
        let label = "scope reduction";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                uniform_entry(1),
                storage_buffer_read_write_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/output_encoding.wgsl"),
                "\n",
                include_str!("shaders/scope.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn patch_stats(device: &wgpu::Device) -> Self {
        let label = "patch statistics";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                uniform_entry(1),
                storage_buffer_read_write_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/patch_stats.wgsl"),
            bind_group_layout,
        )
    }

    fn mask_analysis(device: &wgpu::Device) -> Self {
        let label = "mask coverage reduction";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                uniform_entry(1),
                storage_buffer_read_write_entry(2),
                storage_buffer_read_write_entry(3),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/output_encoding.wgsl"),
                "\n",
                include_str!("shaders/mask_analysis.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn color_matrix(device: &wgpu::Device) -> Self {
        let label = "color matrix";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/color_matrix.wgsl"),
            bind_group_layout,
        )
    }

    fn contrast(device: &wgpu::Device) -> Self {
        let label = "contrast";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/contrast.wgsl"),
            bind_group_layout,
        )
    }

    fn log_tone_curve(device: &wgpu::Device) -> Self {
        let label = "log tone curve";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/log_tone_curve.wgsl"),
            bind_group_layout,
        )
    }

    fn black_white_point(device: &wgpu::Device) -> Self {
        let label = "black and white point";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/black_white_point.wgsl"),
            bind_group_layout,
        )
    }

    fn tone_zone(device: &wgpu::Device) -> Self {
        let label = "tone zone";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/tone_zone.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn rgb_curve(device: &wgpu::Device) -> Self {
        let label = "RGB curve";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/rgb_curve.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn oklch_adjust(device: &wgpu::Device) -> Self {
        let label = "OKLCh adjustment";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/oklch_adjust.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn hue_bands(device: &wgpu::Device) -> Self {
        let label = "hue bands";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/hue_bands.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn black_white_mix(device: &wgpu::Device) -> Self {
        let label = "black-white mix";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/black_white_mix.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn gaussian_blur(device: &wgpu::Device) -> Self {
        let label = "gaussian blur";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                storage_buffer_entry(2),
                uniform_entry(3),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/gaussian_blur.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn local_contrast(device: &wgpu::Device) -> Self {
        let label = "local contrast";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                texture_entry(1, false),
                storage_texture_entry(2, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(3),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/local_contrast.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn edge_aware_denoise(device: &wgpu::Device) -> Self {
        let label = "edge-aware denoise";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/edge_aware_denoise.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn image_geometry(device: &wgpu::Device) -> Self {
        let label = "image geometry";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/image_geometry.wgsl"),
            bind_group_layout,
        )
    }

    fn three_way_grade(device: &wgpu::Device) -> Self {
        let label = "three-way grade";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/three_way_grade.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn selective_color(device: &wgpu::Device) -> Self {
        let label = "selective color";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/selective_color.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn luminance_range_mask(device: &wgpu::Device) -> Self {
        let label = "luminance range mask";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::R32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/luminance_range_mask.wgsl"),
            bind_group_layout,
        )
    }

    fn linear_gradient_mask(device: &wgpu::Device) -> Self {
        let label = "linear gradient mask";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                storage_texture_entry(0, wgpu::TextureFormat::R32Float),
                uniform_entry(1),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/linear_gradient_mask.wgsl"),
            bind_group_layout,
        )
    }

    fn radial_mask(device: &wgpu::Device) -> Self {
        let label = "radial mask";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                storage_texture_entry(0, wgpu::TextureFormat::R32Float),
                uniform_entry(1),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/radial_mask.wgsl"),
            bind_group_layout,
        )
    }

    fn color_range_mask(device: &wgpu::Device) -> Self {
        let label = "color range mask";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::R32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            concat!(
                include_str!("shaders/color_math.wgsl"),
                "\n",
                include_str!("shaders/color_range_mask.wgsl")
            ),
            bind_group_layout,
        )
    }

    fn brush_mask(device: &wgpu::Device) -> Self {
        let label = "brush mask";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                storage_texture_entry(0, wgpu::TextureFormat::R32Float),
                uniform_entry(1),
                storage_buffer_entry(2),
                storage_buffer_entry(3),
                storage_buffer_entry(4),
                storage_buffer_entry(5),
                storage_buffer_entry(6),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/brush_mask.wgsl"),
            bind_group_layout,
        )
    }

    fn mask_blur(device: &wgpu::Device) -> Self {
        let label = "mask blur";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::R32Float),
                storage_buffer_entry(2),
                uniform_entry(3),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/mask_blur.wgsl"),
            bind_group_layout,
        )
    }

    fn mask_resample(device: &wgpu::Device) -> Self {
        let label = "raster mask resample";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::R32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/mask_resample.wgsl"),
            bind_group_layout,
        )
    }

    fn mask_geometry(device: &wgpu::Device) -> Self {
        let label = "mask geometry";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::R32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/mask_geometry.wgsl"),
            bind_group_layout,
        )
    }

    fn mask_combine(device: &wgpu::Device) -> Self {
        let label = "mask combine";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                texture_entry(1, false),
                storage_texture_entry(2, wgpu::TextureFormat::R32Float),
                uniform_entry(3),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/mask_combine.wgsl"),
            bind_group_layout,
        )
    }

    fn blend(device: &wgpu::Device) -> Self {
        let label = "masked blend";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                texture_entry(1, false),
                texture_entry(2, false),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(4),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/blend.wgsl"),
            bind_group_layout,
        )
    }

    fn lut(device: &wgpu::Device) -> Self {
        let label = "LUT";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                storage_buffer_entry(2),
                uniform_entry(3),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/lut.wgsl"),
            bind_group_layout,
        )
    }

    fn color_convert(device: &wgpu::Device) -> Self {
        let label = "color conversion";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/color_convert.wgsl"),
            bind_group_layout,
        )
    }

    fn opacity(device: &wgpu::Device) -> Self {
        let label = "opacity";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                storage_texture_entry(1, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(2),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/opacity.wgsl"),
            bind_group_layout,
        )
    }

    fn composite(device: &wgpu::Device) -> Self {
        let label = "composite";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                texture_entry(1, false),
                storage_texture_entry(2, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(3),
                uniform_entry(4),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/composite.wgsl"),
            bind_group_layout,
        )
    }

    fn masked_exposure(device: &wgpu::Device) -> Self {
        let label = "masked exposure";
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0, false),
                texture_entry(1, false),
                storage_texture_entry(2, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(3),
            ],
        });
        Self::new(
            device,
            label,
            include_str!("shaders/masked_exposure.wgsl"),
            bind_group_layout,
        )
    }

    fn new(
        device: &wgpu::Device,
        label: &str,
        source: &str,
        bind_group_layout: wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            pipeline,
            bind_group_layout,
        }
    }
}

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_texture_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_buffer_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_buffer_read_write_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExposureParams {
    ev: f32,
    _padding: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DownsampleParams {
    source_origin: [u32; 2],
    source_size: [u32; 2],
    target_origin: [u32; 2],
    target_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorMatrixParams {
    row_0: [f32; 4],
    row_1: [f32; 4],
    row_2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContrastParams {
    amount: f32,
    _padding: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ToneCurveParams {
    points: [[f32; 4]; MAX_TONE_CURVE_POINTS],
    count: u32,
    _padding: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlackWhitePointParams {
    black_point: f32,
    white_point: f32,
    _padding: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ToneZoneParams {
    amount: f32,
    zone: u32,
    _padding: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RgbCurveParams {
    counts: [u32; 4],
    anchors: [[f32; 4]; MAX_RGB_CURVE_POINTS * 3],
}

impl From<&RgbCurveSettings> for RgbCurveParams {
    fn from(settings: &RgbCurveSettings) -> Self {
        let mut params = Self {
            counts: [0; 4],
            anchors: [[0.0; 4]; MAX_RGB_CURVE_POINTS * 3],
        };
        for (channel, points) in [&settings.red, &settings.green, &settings.blue]
            .into_iter()
            .enumerate()
        {
            params.counts[channel] = points.len() as u32;
            for (index, (x, y)) in points.iter().enumerate() {
                params.anchors[channel * MAX_RGB_CURVE_POINTS + index] = [*x, *y, 0.0, 0.0];
            }
        }
        params
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OklchAdjustParams {
    hue_shift: f32,
    chroma_scale: f32,
    lightness_offset: f32,
    _padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HueBandParams {
    hue_shift: f32,
    chroma_scale: f32,
    lightness_offset: f32,
    _padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HueBandsParams {
    bands: [HueBandParams; HUE_BAND_COUNT],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlackWhiteMixParams {
    weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GaussianBlurParams {
    radius: u32,
    _padding: u32,
    step: [i32; 2],
    source_origin: [u32; 2],
    destination_origin: [u32; 2],
    destination_size: [u32; 2],
    canvas_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LocalContrastParams {
    amount: f32,
    _padding: [f32; 3],
    source_origin: [u32; 2],
    blurred_origin: [u32; 2],
    destination_origin: [u32; 2],
    _padding_2: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EdgeAwareDenoiseParams {
    radius: u32,
    amount: f32,
    spatial_sigma: f32,
    range_sigma: f32,
    source_origin: [u32; 2],
    destination_origin: [u32; 2],
    destination_size: [u32; 2],
    canvas_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ThreeWayGradeParams {
    shadows_hue: f32,
    shadows_strength: f32,
    midtones_hue: f32,
    midtones_strength: f32,
    highlights_hue: f32,
    highlights_strength: f32,
    _padding: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LuminanceRangeMaskParams {
    low_ev: f32,
    high_ev: f32,
    feather_ev: f32,
    _padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinearGradientMaskParams {
    start: [f32; 2],
    end: [f32; 2],
    origin: [u32; 2],
    canvas_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RadialMaskParams {
    center: [f32; 2],
    radii: [f32; 2],
    feather: f32,
    _alignment: f32,
    origin: [u32; 2],
    canvas_size: [u32; 2],
    _padding: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorRangeMaskParams {
    hue_center_degrees: f32,
    hue_range_degrees: f32,
    hue_feather_degrees: f32,
    low_ev: f32,
    high_ev: f32,
    feather_ev: f32,
    chroma_min: f32,
    chroma_max: f32,
    chroma_feather: f32,
    _padding: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrushMaskParams {
    stroke_count: u32,
    min_dimension: f32,
    origin: [u32; 2],
    canvas_size: [u32; 2],
    tile_size: u32,
    tiles_x: u32,
    use_index: u32,
    _padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrushStrokeData {
    point_offset: u32,
    point_count: u32,
    radius: f32,
    hardness: f32,
    flow: f32,
    erase: u32,
    bbox_min: [f32; 2],
    bbox_max: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrushTileStrokeData {
    stroke_index: u32,
    segment_offset: u32,
    segment_count: u32,
    _padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrushSegmentData {
    start: [f32; 2],
    end: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskBlurParams {
    radius: u32,
    invert_mask: u32,
    step: [i32; 2],
    source_origin: [u32; 2],
    destination_origin: [u32; 2],
    destination_size: [u32; 2],
    canvas_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskResampleParams {
    source_origin: [u32; 2],
    source_size: [u32; 2],
    destination_origin: [u32; 2],
    destination_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageGeometryParams {
    inverse_row_0: [f32; 4],
    inverse_row_1: [f32; 4],
    source_origin: [u32; 2],
    destination_origin: [u32; 2],
    source_definition_size: [u32; 2],
    destination_definition_size: [u32; 2],
    source_execution_size: [u32; 2],
    destination_execution_size: [u32; 2],
    border_mode: u32,
    _padding: [u32; 3],
}

struct ImageGeometryRequest {
    output_region: PixelRegion,
    source_definition: (u32, u32),
    destination_definition: (u32, u32),
    destination_execution: (u32, u32),
    inverse: Affine2,
    transparent_outside: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskGeometryParams {
    inverse_row_0: [f32; 4],
    inverse_row_1: [f32; 4],
    source_origin: [u32; 2],
    destination_origin: [u32; 2],
    source_definition_size: [u32; 2],
    destination_definition_size: [u32; 2],
    source_execution_size: [u32; 2],
    destination_execution_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskCombineParams {
    operation: u32,
    invert_left: u32,
    invert_right: u32,
    _padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlendParams {
    invert_mask: u32,
    _padding: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LutParams {
    dimension: u32,
    size: u32,
    _padding: [u32; 2],
    domain_min: [f32; 4],
    domain_max: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorConvertParams {
    matrix: [[f32; 4]; 3],
    decode: u32,
    encode: u32,
    _padding: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OpacityParams {
    opacity: f32,
    _padding: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeParams {
    mode: u32,
    _padding: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskedExposureParams {
    ev: f32,
    invert_mask: u32,
    _padding: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SelectiveColorUniform {
    hue_center_degrees: f32,
    hue_range_degrees: f32,
    feather_degrees: f32,
    hue_shift_degrees: f32,
    saturation_shift: f32,
    lightness_shift: f32,
    _padding: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OutputParams {
    matrix_0: [f32; 4],
    matrix_1: [f32; 4],
    matrix_2: [f32; 4],
    origin: [u32; 2],
    gamut_mapping: u32,
    dither: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AnalysisParams {
    bins: u32,
    waveform_width: u32,
    waveform_levels: u32,
    vectorscope_size: u32,
    width: u32,
    height: u32,
    encoded: u32,
    patch_index: u32,
    luma: [f32; 4],
    chroma_scale: [f32; 4],
    rect_min: [u32; 2],
    rect_max: [u32; 2],
    rect_groups_x: u32,
    _padding: [u32; 3],
    tile_origin: [u32; 2],
    _trailing_padding: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskAnalysisParams {
    bins: u32,
    invert: u32,
    groups_x: u32,
    _padding: u32,
}

fn matrix_rows(matrix: [[f32; 3]; 3]) -> [[f32; 4]; 3] {
    matrix.map(|row| [row[0], row[1], row[2], 0.0])
}

fn encode_icc_profile(color_space: ColorSpace) -> Result<Vec<u8>> {
    let profile = match color_space {
        ColorSpace::Srgb => moxcms::ColorProfile::new_srgb(),
        ColorSpace::DisplayP3 => moxcms::ColorProfile::new_display_p3(),
        ColorSpace::Rec2020Linear | ColorSpace::SrgbLinear | ColorSpace::DisplayP3Linear => {
            return Err(Error::render(
                "ICC profiles are only available for encoded output color spaces",
            ));
        }
    };
    let mut bytes = profile
        .encode()
        .map_err(|error| Error::render(format!("failed to encode ICC profile: {error}")))?;
    let padding = (4 - bytes.len() % 4) % 4;
    bytes.resize(bytes.len() + padding, 0);
    let profile_size = (bytes.len() as u32).to_be_bytes();
    bytes[..4].copy_from_slice(&profile_size);

    // ICC requires the PCS illuminant to be the fixed D50 encoding.
    bytes[68..80].copy_from_slice(&[
        0x00, 0x00, 0xf6, 0xd6, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0xd3, 0x2d,
    ]);
    Ok(bytes)
}

fn target_dimensions(width: u32, height: u32, long_edge: Option<u32>) -> Result<(u32, u32)> {
    let Some(limit) = long_edge else {
        return Ok((width, height));
    };
    if limit == 0 {
        return Err(Error::render("long_edge must be positive"));
    }

    let longest = width.max(height);
    if longest <= limit {
        return Ok((width, height));
    }

    if width >= height {
        Ok((limit, scale_dimension(height, limit, width)))
    } else {
        Ok((scale_dimension(width, limit, height), limit))
    }
}

fn srgb_decode(value: u8) -> f32 {
    let value = value as f32 / u8::MAX as f32;
    if value <= 0.040_45 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn resample_rgb8(
    pixels: &[u8],
    source_width: u32,
    source_height: u32,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let mut output = Vec::with_capacity(width as usize * height as usize * 3);
    let x_scale = f64::from(source_width) / f64::from(width);
    let y_scale = f64::from(source_height) / f64::from(height);

    for target_y in 0..height {
        let start_y = f64::from(target_y) * y_scale;
        let end_y = start_y + y_scale;
        let first_y = start_y.floor() as u32;
        let last_y = (end_y.ceil() as u32).min(source_height);

        for target_x in 0..width {
            let start_x = f64::from(target_x) * x_scale;
            let end_x = start_x + x_scale;
            let first_x = start_x.floor() as u32;
            let last_x = (end_x.ceil() as u32).min(source_width);
            let mut sums = [0.0_f64; 3];
            let mut total_weight = 0.0_f64;

            for source_y in first_y..last_y {
                let y_weight = (end_y.min(f64::from(source_y + 1))
                    - start_y.max(f64::from(source_y)))
                .max(0.0);
                for source_x in first_x..last_x {
                    let x_weight = (end_x.min(f64::from(source_x + 1))
                        - start_x.max(f64::from(source_x)))
                    .max(0.0);
                    let weight = x_weight * y_weight;
                    let offset =
                        (source_y as usize * source_width as usize + source_x as usize) * 4;
                    for channel in 0..3 {
                        sums[channel] += f64::from(pixels[offset + channel]) * weight;
                    }
                    total_weight += weight;
                }
            }

            for sum in sums {
                output.push((sum / total_weight).round().clamp(0.0, 255.0) as u8);
            }
        }
    }

    output
}

fn scale_dimension(value: u32, numerator: u32, denominator: u32) -> u32 {
    ((value as u64 * numerator as u64 + denominator as u64 / 2) / denominator as u64).max(1) as u32
}

fn workgroups(width: u32, height: u32, workgroup_x: u32, workgroup_y: u32) -> (u32, u32) {
    (width.div_ceil(workgroup_x), height.div_ceil(workgroup_y))
}

fn gaussian_mask_kernel(sigma_pixels: f32) -> (u32, Vec<f32>) {
    if sigma_pixels == 0.0 {
        return (0, vec![1.0]);
    }

    let radius = (3.0 * sigma_pixels).ceil().max(1.0) as u32;
    let denominator = 2.0 * sigma_pixels * sigma_pixels;
    let mut weights = Vec::with_capacity(radius as usize + 1);
    weights.push(1.0);
    let mut sum = 1.0;
    for offset in 1..=radius {
        let weight = (-((offset * offset) as f32) / denominator).exp();
        sum += 2.0 * weight;
        weights.push(weight);
    }
    for weight in &mut weights {
        *weight /= sum;
    }
    (radius, weights)
}

const BRUSH_TILE_SIZE: u32 = 16;
const MAX_BRUSH_TILE_SEGMENT_RECORDS: usize = 1_000_000;

struct BrushIndex {
    tile_offsets: Vec<u32>,
    tile_strokes: Vec<BrushTileStrokeData>,
    segments: Vec<BrushSegmentData>,
}

fn build_brush_index(
    points: &[[f32; 2]],
    strokes: &[BrushStrokeData],
    min_dimension: f32,
    canvas: (u32, u32),
) -> Option<BrushIndex> {
    let tiles_x = canvas.0.div_ceil(BRUSH_TILE_SIZE);
    let tiles_y = canvas.1.div_ceil(BRUSH_TILE_SIZE);
    let tile_count = usize::try_from(u64::from(tiles_x) * u64::from(tiles_y)).ok()?;
    let mut per_tile: Vec<BTreeMap<usize, Vec<BrushSegmentData>>> =
        (0..tile_count).map(|_| BTreeMap::new()).collect();
    let mut assigned_records = 0_usize;

    for (stroke_index, stroke) in strokes.iter().enumerate() {
        let point_offset = stroke.point_offset as usize;
        let point_count = stroke.point_count as usize;
        if point_count == 0 || point_offset.saturating_add(point_count) > points.len() {
            return None;
        }
        let segment_count = if point_count == 1 { 1 } else { point_count - 1 };
        for segment_index in 0..segment_count {
            let start = points[point_offset + segment_index];
            let end = if point_count == 1 {
                start
            } else {
                points[point_offset + segment_index + 1]
            };
            let segment = BrushSegmentData { start, end };
            let radius_pixels = stroke.radius * min_dimension;
            let min_x = ((start[0].min(end[0]) * min_dimension) - radius_pixels).max(0.0);
            let min_y = ((start[1].min(end[1]) * min_dimension) - radius_pixels).max(0.0);
            let max_x = ((start[0].max(end[0]) * min_dimension) + radius_pixels)
                .min((canvas.0.saturating_sub(1)) as f32);
            let max_y = ((start[1].max(end[1]) * min_dimension) + radius_pixels)
                .min((canvas.1.saturating_sub(1)) as f32);
            if max_x < min_x || max_y < min_y {
                continue;
            }
            let x0 = (min_x / BRUSH_TILE_SIZE as f32).floor() as u32;
            let y0 = (min_y / BRUSH_TILE_SIZE as f32).floor() as u32;
            let x1 = (max_x / BRUSH_TILE_SIZE as f32).floor() as u32;
            let y1 = (max_y / BRUSH_TILE_SIZE as f32).floor() as u32;
            for tile_y in y0..=y1.min(tiles_y.saturating_sub(1)) {
                for tile_x in x0..=x1.min(tiles_x.saturating_sub(1)) {
                    let tile = (tile_y * tiles_x + tile_x) as usize;
                    assigned_records += 1;
                    if assigned_records > MAX_BRUSH_TILE_SEGMENT_RECORDS {
                        return None;
                    }
                    per_tile[tile]
                        .entry(stroke_index)
                        .or_default()
                        .push(segment);
                }
            }
        }
    }

    let mut tile_offsets = Vec::with_capacity(tile_count + 1);
    tile_offsets.push(0);
    let mut tile_strokes = Vec::new();
    let mut segments = Vec::new();
    for tile in per_tile {
        for (stroke_index, mut tile_segments) in tile {
            let segment_offset = segments.len() as u32;
            let segment_count = tile_segments.len() as u32;
            segments.append(&mut tile_segments);
            tile_strokes.push(BrushTileStrokeData {
                stroke_index: stroke_index as u32,
                segment_offset,
                segment_count,
                _padding: 0,
            });
        }
        tile_offsets.push(tile_strokes.len() as u32);
    }
    Some(BrushIndex {
        tile_offsets,
        tile_strokes,
        segments,
    })
}

fn extent(width: u32, height: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, mpsc};

    use super::{
        AnalysisOptions, AnalysisPatch, COLOR_MATH_VERSION, CacheKind, CachedResource, Engine,
        ExecutionMode, Frame, GpuCapabilities, GpuImage, PixelRegion, RenderCache, RenderContext,
        RenderDiagnostics, RenderPlan, RenderSchedule, ResamplingPolicy, SHADER_MANIFEST,
        TilingContract, cache_key, choose_schedule, cumulative_halo, decoded_sources_fit_tile,
        encode_icc_profile, estimate_full_frame_bytes, estimate_tiled_bytes, extent,
        maximum_expanded_tile_extent, patch_pixel_bounds, require_format_usages,
        required_rgba8unorm_usages, source_region_for_target, srgb_decode, target_dimensions,
        validate_analysis_options,
    };
    use crate::color::{oklab_to_rec2020_reference, rec2020_to};
    use crate::source::Image;
    use crate::{
        BlackWhiteMixSettings, BlackWhitePointSettings, BlendMode, BrushMaskSettings, BrushStroke,
        ColorRangeMaskSettings, ColorSpace, ColorWheelSettings, CropSettings, DitherMode,
        EdgeAwareDenoiseSettings, Error, GamutMapping, GaussianBlurSettings, Graph, HUE_BAND_COUNT,
        HueBandSettings, LinearGradientMaskSettings, LocalContrastSettings,
        LuminanceRangeMaskSettings, Lut, MAX_RGB_CURVE_POINTS, MaskBlurSettings, MaskCombineOp,
        MaskInterpretation, NodeId, OklchAdjustSettings, OutputSettings, RadialMaskSettings,
        RasterMask, RgbCurveSettings, RotateSettings, ScaleSettings, SelectiveColorSettings,
        ThreeWayGradeSettings, ToneZone,
    };

    #[test]
    fn preview_preserves_aspect_ratio() {
        assert_eq!(
            target_dimensions(1600, 1000, Some(800)).unwrap(),
            (800, 500)
        );
        assert_eq!(
            target_dimensions(1000, 1600, Some(800)).unwrap(),
            (500, 800)
        );
        assert_eq!(target_dimensions(320, 200, Some(800)).unwrap(), (320, 200));
        assert_eq!(
            target_dimensions(6000, 4000, Some(2048)).unwrap(),
            (2048, 1365)
        );
        assert_eq!(
            target_dimensions(4000, 6000, Some(2048)).unwrap(),
            (1365, 2048)
        );
        assert_eq!(
            target_dimensions(6000, 6000, Some(2048)).unwrap(),
            (2048, 2048)
        );
    }

    fn test_capabilities(max_texture_dimension_2d: u32) -> GpuCapabilities {
        GpuCapabilities {
            max_texture_dimension_2d,
            max_storage_buffer_binding_size: u64::MAX,
            max_compute_workgroup_size_x: 256,
            max_compute_workgroup_size_y: 256,
            max_compute_workgroup_size_z: 64,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroups_per_dimension: 65_535,
            rgba32float_storage: true,
            r32float_storage: true,
            rgba8unorm_storage: true,
            rgba32float_filterable: false,
        }
    }

    #[test]
    fn capability_gate_rejects_missing_storage_formats_and_workgroups() {
        let mut capabilities = test_capabilities(16_384);
        capabilities.rgba32float_storage = false;
        assert!(matches!(
            capabilities.validate_required(),
            Err(Error::Capability(message)) if message.contains("Rgba32Float")
        ));

        let mut capabilities = test_capabilities(16_384);
        capabilities.max_compute_invocations_per_workgroup = 32;
        assert!(matches!(
            capabilities.validate_required(),
            Err(Error::Capability(message)) if message.contains("workgroup")
        ));
    }

    #[test]
    fn capability_gate_requires_rgba8unorm_texture_binding() {
        let features = wgpu::TextureFormatFeatures {
            allowed_usages: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            flags: wgpu::TextureFormatFeatureFlags::empty(),
        };
        let error = require_format_usages("Rgba8Unorm", features, required_rgba8unorm_usages())
            .unwrap_err();
        assert!(matches!(error, Error::Capability(message) if message.contains("TEXTURE_BINDING")));
    }

    #[test]
    fn analysis_rejects_scope_counters_above_the_storage_buffer_limit() {
        let mut engine = Engine::new().unwrap();
        engine.renderer.capabilities.max_storage_buffer_binding_size = 4;
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(2, 2).unwrap();

        let error = engine
            .analyze_image(&graph, source, &small_analysis_options(), None)
            .unwrap_err();

        assert!(matches!(error, Error::Capability(message) if message.contains("storage buffer")));
    }

    #[test]
    fn tiny_memory_budget_classifies_as_image_too_large() {
        let engine = Engine::with_memory_budget(1).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(16, 16).unwrap();
        let output = graph.output(source, ColorSpace::Srgb).unwrap();

        let error = match engine.render(&graph, output, None) {
            Ok(_) => panic!("a one-byte budget must not fit a 16x16 graph"),
            Err(error) => error,
        };
        assert!(matches!(error, Error::ImageTooLarge(_)));
    }

    #[test]
    fn error_kinds_cover_device_and_oom_boundaries() {
        // The public contract classifies host/adapter size failures and budget
        // failures as ImageTooLarge. Device loss remains a render error until a
        // recovery API exists, matching docs/gpu.md.
        assert!(matches!(
            Error::image_too_large("too large"),
            Error::ImageTooLarge(_)
        ));
        assert!(matches!(
            Error::capability("missing feature"),
            Error::Capability(_)
        ));
        assert!(matches!(Error::render("GPU device lost"), Error::Render(_)));
        assert!(matches!(
            Error::decode_limit("allocation limit"),
            Error::DecodeLimit(_)
        ));
    }

    #[test]
    fn images_above_adapter_texture_limit_render_as_tiles() {
        let engine = Engine::new().unwrap();
        let limit = engine.capabilities().max_texture_dimension_2d;
        for (width, height) in [(limit + 1, 2), (2, limit + 1)] {
            let mut graph = Graph::new();
            let source = graph.synthetic_pattern(width, height).unwrap();
            let output = graph.output(source, ColorSpace::Srgb).unwrap();

            engine.renderer.take_allocations();
            let frame = engine.render(&graph, output, None).unwrap();
            let allocations = engine.renderer.take_allocations();

            assert_eq!(frame.diagnostics().execution_mode, ExecutionMode::Tiled);
            assert_eq!((frame.width(), frame.height()), (width, height));
            assert!(allocations.len() > 1);
            assert!(
                allocations
                    .iter()
                    .all(|allocation| allocation.width <= limit && allocation.height <= limit),
                "{allocations:?}"
            );
        }
    }

    #[test]
    fn tiled_schedule_fits_tile_sources_and_memory_budget() {
        let capabilities = test_capabilities(64);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(test_image(200, 100, |x, y| {
            [x as f32 / 200.0, y as f32 / 100.0, 0.25, 1.0]
        }));
        let schedule = choose_schedule(
            &graph,
            source,
            (200, 100),
            (50, 25),
            &capabilities,
            u64::MAX,
        )
        .unwrap();
        let RenderSchedule::Tiled {
            tile_width,
            tile_height,
        } = schedule
        else {
            panic!("source larger than the texture limit must tile");
        };
        assert!(tile_width < 50);
        assert!(tile_height < 25);
        for tile in schedule.regions((50, 25)) {
            let source_region = source_region_for_target((200, 100), (50, 25), tile);
            assert!(source_region.width <= 64);
            assert!(source_region.height <= 64);
        }

        let capabilities = test_capabilities(1024);
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(512, 512).unwrap();
        let adjusted = graph.exposure(source, 0.6).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.4,
                    center_y: 0.6,
                    radius_x: 0.3,
                    radius_y: 0.25,
                    feather: 0.2,
                },
            )
            .unwrap();
        let mask = graph
            .blur_mask(mask, MaskBlurSettings { sigma: 0.01 })
            .unwrap();
        let blended = graph.blend(source, adjusted, mask).unwrap();

        for budget in [512 * 1024, 1024 * 1024, 8 * 1024 * 1024] {
            let schedule = choose_schedule(
                &graph,
                blended,
                (512, 512),
                (512, 512),
                &capabilities,
                budget,
            )
            .unwrap();
            let halo = cumulative_halo(&graph, blended, (512, 512)).unwrap();
            let estimate = match schedule {
                RenderSchedule::FullFrame => estimate_full_frame_bytes(
                    &graph,
                    blended,
                    (512, 512),
                    (512, 512),
                    &capabilities,
                )
                .unwrap(),
                RenderSchedule::Tiled {
                    tile_width,
                    tile_height,
                } => {
                    let expanded_extent =
                        maximum_expanded_tile_extent(tile_width, tile_height, halo, (512, 512));
                    estimate_tiled_bytes(
                        &graph,
                        blended,
                        (512, 512),
                        (512, 512),
                        (tile_width, tile_height),
                        expanded_extent,
                        &capabilities,
                    )
                    .unwrap()
                }
            };
            assert!(estimate <= budget, "{estimate} > {budget}");

            for tile in schedule.regions((512, 512)) {
                let expanded = tile.expand(halo, (512, 512));
                let expanded_extent = (expanded.width, expanded.height);
                let actual = estimate_tiled_bytes(
                    &graph,
                    blended,
                    (512, 512),
                    (512, 512),
                    (tile.width, tile.height),
                    expanded_extent,
                    &capabilities,
                )
                .unwrap();
                assert!(
                    actual <= estimate,
                    "interior tile {tile:?} estimate {actual} exceeds planner bound {estimate}"
                );
            }
        }
    }

    #[test]
    fn tiled_planner_accounts_for_halo_on_internal_tiles() {
        let capabilities = test_capabilities(64);
        let mut graph = Graph::new();
        let image = test_image(160, 80, |x, y| {
            [x as f32 / 160.0, y as f32 / 80.0, 0.5, 1.0]
        });
        let source = graph.decoded_for_test(image);
        let adjusted = graph.exposure(source, 0.5).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.4,
                    radius_y: 0.4,
                    feather: 0.2,
                },
            )
            .unwrap();
        let mask = graph
            .blur_mask(mask, MaskBlurSettings { sigma: 0.02 })
            .unwrap();
        let root = graph.blend(source, adjusted, mask).unwrap();

        let one_pixel_extent = maximum_expanded_tile_extent(1, 1, 1, (8, 4));
        assert!(
            decoded_sources_fit_tile(&graph, root, (160, 80), (8, 4), one_pixel_extent, 64)
                .unwrap()
        );
        let schedule =
            choose_schedule(&graph, root, (160, 80), (8, 4), &capabilities, u64::MAX).unwrap();
        let RenderSchedule::Tiled {
            tile_width,
            tile_height,
        } = schedule
        else {
            panic!("an oversized decoded source must tile");
        };
        assert!(tile_width < 8 || tile_height < 4);
        assert_eq!(cumulative_halo(&graph, root, (8, 4)).unwrap(), 1);

        for tile in schedule.regions((8, 4)) {
            let expanded = tile.expand(1, (8, 4));
            let source_region = source_region_for_target((160, 80), (8, 4), expanded);
            assert!(
                source_region.width <= 64 && source_region.height <= 64,
                "tile {tile:?} needs source region {source_region:?}"
            );
        }
    }

    fn test_image(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [f32; 4]) -> Arc<Image> {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&pixel(x, y));
            }
        }
        Arc::new(Image::new(width, height, pixels).unwrap())
    }

    fn solid_image(width: u32, height: u32, rgb: [f32; 3]) -> Arc<Image> {
        test_image(width, height, move |_, _| [rgb[0], rgb[1], rgb[2], 1.0])
    }

    #[test]
    fn preview_area_downsample_removes_high_frequency_aliasing() {
        let engine = Engine::new().unwrap();
        let source_image = test_image(8, 8, |x, y| {
            let value = ((x + y) % 2) as f32;
            [value, value, value, 1.0]
        });
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let output = graph.output(source, ColorSpace::Srgb).unwrap();

        let frame = engine.render(&graph, output, Some(4)).unwrap();

        assert_eq!((frame.width(), frame.height()), (4, 4));
        assert_eq!(
            frame.diagnostics().resampling_policy,
            ResamplingPolicy::AreaAverage
        );
        let expected = srgb_encode(0.5);
        for y in 0..4 {
            for x in 0..4 {
                let pixel = pixel(&frame, x, y);
                assert!(pixel[..3].iter().all(|value| value.abs_diff(expected) <= 2));
                assert_eq!(pixel[3], 255);
            }
        }
    }

    #[test]
    fn preview_area_downsample_preserves_impulse_energy() {
        let engine = Engine::new().unwrap();
        let source_image = test_image(8, 8, |x, y| {
            if (x, y) == (3, 5) {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let output = graph.output(source, ColorSpace::Srgb).unwrap();

        let frame = engine.render(&graph, output, Some(4)).unwrap();
        let linear_sum: f32 = frame
            .pixels
            .chunks_exact(4)
            .map(|pixel| srgb_decode(pixel[0]))
            .sum();

        assert!((linear_sum - 0.25).abs() < 0.01);
        assert_eq!(pixel(&frame, 1, 2)[0], srgb_encode(0.25));
    }

    #[test]
    fn preview_and_full_resolution_keep_normalized_mask_edges_aligned() {
        let engine = Engine::new().unwrap();
        let source_image = solid_image(96, 64, [0.18, 0.18, 0.18]);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let mask = graph
            .linear_gradient_mask(
                source,
                LinearGradientMaskSettings {
                    start_x: 0.25,
                    start_y: 0.5,
                    end_x: 0.75,
                    end_y: 0.5,
                },
            )
            .unwrap();
        let blended = graph.blend(source, adjusted, mask).unwrap();
        let neutral = graph.output(source, ColorSpace::Srgb).unwrap();
        let bright = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let selected = graph.output(blended, ColorSpace::Srgb).unwrap();

        let full_neutral = engine.render(&graph, neutral, None).unwrap();
        let full_bright = engine.render(&graph, bright, None).unwrap();
        let full_selected = engine.render(&graph, selected, None).unwrap();
        let preview_neutral = engine.render(&graph, neutral, Some(48)).unwrap();
        let preview_bright = engine.render(&graph, bright, Some(48)).unwrap();
        let preview_selected = engine.render(&graph, selected, Some(48)).unwrap();

        for normalized_x in [0.3, 0.5, 0.7] {
            let full_x = ((full_neutral.width() - 1) as f32 * normalized_x).round() as u32;
            let preview_x = ((preview_neutral.width() - 1) as f32 * normalized_x).round() as u32;
            let full_coverage =
                blend_coverage(&full_neutral, &full_bright, &full_selected, full_x, 32);
            let preview_coverage = blend_coverage(
                &preview_neutral,
                &preview_bright,
                &preview_selected,
                preview_x,
                16,
            );
            assert!(
                (full_coverage - preview_coverage).abs() < 0.06,
                "normalized x={normalized_x}: full={full_coverage}, preview={preview_coverage}"
            );
        }
    }

    #[test]
    fn preview_and_full_resolution_keep_hard_mask_edges_aligned() {
        let engine = Engine::new().unwrap();
        let source_image = solid_image(128, 64, [0.18, 0.18, 0.18]);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.25,
                    radius_y: 0.25,
                    feather: 0.0,
                },
            )
            .unwrap();
        let blended = graph.blend(source, adjusted, mask).unwrap();
        let neutral = graph.output(source, ColorSpace::Srgb).unwrap();
        let bright = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let selected = graph.output(blended, ColorSpace::Srgb).unwrap();

        let frames = |long_edge| {
            (
                engine.render(&graph, neutral, long_edge).unwrap(),
                engine.render(&graph, bright, long_edge).unwrap(),
                engine.render(&graph, selected, long_edge).unwrap(),
            )
        };
        let (full_neutral, full_bright, full_selected) = frames(None);
        let (preview_neutral, preview_bright, preview_selected) = frames(Some(64));

        let first_selected_x = |neutral: &Frame, bright: &Frame, selected: &Frame| {
            let y = neutral.height() / 2;
            (1..neutral.width())
                .find(|&x| blend_coverage(neutral, bright, selected, x, y) > 0.5)
                .unwrap()
        };
        let full_edge = first_selected_x(&full_neutral, &full_bright, &full_selected);
        let preview_edge = first_selected_x(&preview_neutral, &preview_bright, &preview_selected);
        let full_normalized = full_edge as f32 / full_neutral.width() as f32;
        let preview_normalized = preview_edge as f32 / preview_neutral.width() as f32;

        assert!(
            (full_normalized - preview_normalized).abs() < 1.5 / preview_neutral.width() as f32,
            "full edge={full_normalized}, preview edge={preview_normalized}"
        );
    }

    #[test]
    fn preview_supports_branches_and_multiple_outputs() {
        let full_engine = Engine::new().unwrap();
        let tiled_engine = Engine::with_memory_budget(200 * 1024).unwrap();
        let source_image = solid_image(80, 120, [0.2, 0.2, 0.2]);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let brighter = graph.exposure(source, 0.8).unwrap();
        let darker = graph.exposure(source, -0.8).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.25,
                    radius_y: 0.35,
                    feather: 0.2,
                },
            )
            .unwrap();
        let first = graph.blend(source, brighter, mask).unwrap();
        let inverted = graph.invert_mask(mask).unwrap();
        let second = graph.blend(first, darker, inverted).unwrap();
        let first_output = graph.output(first, ColorSpace::Srgb).unwrap();
        let second_output = graph.output(second, ColorSpace::DisplayP3).unwrap();

        let first = full_engine.render(&graph, first_output, Some(40)).unwrap();
        let second = full_engine.render(&graph, second_output, Some(40)).unwrap();

        assert_eq!((first.width(), first.height()), (27, 40));
        assert_eq!((second.width(), second.height()), (27, 40));
        assert_eq!(
            first.diagnostics().resampling_policy,
            ResamplingPolicy::AreaAverage
        );
        assert_ne!(first.pixels, second.pixels);

        for output in [first_output, second_output] {
            let full = full_engine.render(&graph, output, Some(40)).unwrap();
            let tiled = tiled_engine.render(&graph, output, Some(40)).unwrap();
            assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
            assert_eq!(tiled.pixels, full.pixels);
        }
    }

    #[test]
    fn tiled_decoded_source_upload_and_preview_match_full_frame() {
        let full_engine = Engine::new().unwrap();
        let tiled_engine = Engine::with_memory_budget(8 * 1024 * 1024).unwrap();
        let source_image = test_image(1200, 800, |x, y| {
            [
                x as f32 / 1200.0,
                y as f32 / 800.0,
                ((x / 7 + y / 5) % 2) as f32,
                1.0,
            ]
        });
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let adjusted = graph.saturation(source, 1.2).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.6,
                    center_y: 0.4,
                    radius_x: 0.35,
                    radius_y: 0.3,
                    feather: 0.15,
                },
            )
            .unwrap();
        let blended = graph.blend(source, adjusted, mask).unwrap();
        let output = graph.output(blended, ColorSpace::Srgb).unwrap();

        for long_edge in [None, Some(600)] {
            tiled_engine.renderer.take_allocations();
            let full = full_engine.render(&graph, output, long_edge).unwrap();
            tiled_engine.renderer.take_allocations();
            let tiled = tiled_engine.render(&graph, output, long_edge).unwrap();
            let allocations = tiled_engine.renderer.take_allocations();

            assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
            assert_eq!(tiled.pixels, full.pixels);
            let source_allocations: Vec<_> = allocations
                .iter()
                .filter(|allocation| allocation.label == "decoded source")
                .collect();
            assert!(!source_allocations.is_empty());
            assert!(
                source_allocations
                    .iter()
                    .all(|allocation| { allocation.width < 1200 || allocation.height < 800 }),
                "{source_allocations:?}"
            );
        }
    }

    #[test]
    fn tiled_area_downsample_matches_full_frame_at_extreme_scale() {
        let full_engine = Engine::new().unwrap();
        let mut tiled_engine = Engine::with_memory_budget(4 * 1024 * 1024).unwrap();
        tiled_engine.renderer.capabilities.max_texture_dimension_2d = 160;
        let source_image = test_image(1000, 700, |x, y| {
            let impulse = if (x * 37 + y * 19) % 211 == 0 {
                1.0
            } else {
                0.0
            };
            [x as f32 / 1000.0, y as f32 / 700.0, impulse, 1.0]
        });
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let adjusted = graph.saturation(source, 1.25).unwrap();
        let output = graph.output(adjusted, ColorSpace::Srgb).unwrap();

        let full = full_engine.render(&graph, output, Some(200)).unwrap();
        tiled_engine.renderer.take_allocations();
        let tiled = tiled_engine.render(&graph, output, Some(200)).unwrap();
        let allocations = tiled_engine.renderer.take_allocations();

        assert_eq!((full.width(), full.height()), (200, 140));
        assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert_eq!(tiled.pixels, full.pixels);
        assert!(
            allocations
                .iter()
                .all(|allocation| allocation.width <= 160 && allocation.height <= 160),
            "{allocations:?}"
        );
    }

    #[test]
    fn preview_reports_mixed_decoded_and_procedural_sources() {
        let engine = Engine::new().unwrap();
        let source_image = solid_image(32, 32, [0.2, 0.2, 0.2]);
        let mut graph = Graph::new();
        let decoded = graph.decoded_for_test(source_image);
        let synthetic = graph.synthetic_pattern(32, 32).unwrap();
        let mask = graph
            .radial_mask(
                decoded,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.25,
                    radius_y: 0.25,
                    feather: 0.1,
                },
            )
            .unwrap();
        let blended = graph.blend(decoded, synthetic, mask).unwrap();
        let output = graph.output(blended, ColorSpace::Srgb).unwrap();

        let frame = engine.render(&graph, output, Some(16)).unwrap();

        assert_eq!(
            frame.diagnostics().resampling_policy,
            ResamplingPolicy::Mixed
        );
    }

    #[test]
    fn preview_allocates_intermediates_at_execution_resolution() {
        let engine = Engine::new().unwrap();
        let source_image = solid_image(160, 120, [0.16, 0.22, 0.28]);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let adjusted = graph.exposure(source, 0.5).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.4,
                    center_y: 0.6,
                    radius_x: 0.3,
                    radius_y: 0.2,
                    feather: 0.1,
                },
            )
            .unwrap();
        let mask = graph
            .blur_mask(mask, MaskBlurSettings { sigma: 0.01 })
            .unwrap();
        let blended = graph.blend(source, adjusted, mask).unwrap();
        let output = graph.output(blended, ColorSpace::Srgb).unwrap();

        engine.renderer.take_allocations();
        engine.render(&graph, output, Some(80)).unwrap();
        let allocations = engine.renderer.take_allocations();

        assert!(allocations.iter().any(|allocation| {
            allocation.label == "decoded source"
                && allocation.width == 160
                && allocation.height == 120
        }));
        for allocation in allocations
            .iter()
            .filter(|allocation| allocation.label != "decoded source")
        {
            assert!(
                allocation.width <= 80 && allocation.height <= 60,
                "{} allocated at {}x{}",
                allocation.label,
                allocation.width,
                allocation.height
            );
        }
    }

    fn small_analysis_options() -> AnalysisOptions {
        AnalysisOptions {
            bins: 4,
            waveform_width: 4,
            waveform_levels: 4,
            vectorscope_size: 4,
            patches: Vec::new(),
        }
    }

    #[test]
    fn image_analysis_has_known_histograms_clipping_percentiles_and_patch_stats() {
        let engine = Engine::new().unwrap();
        let source_image = test_image(2, 2, |x, y| match (x, y) {
            (0, 0) => [0.0, 0.0, 0.0, 1.0],
            (1, 0) => [1.0, 0.0, 0.0, 1.0],
            (0, 1) => [0.5, 0.5, 0.5, 1.0],
            (1, 1) => [0.25, 0.75, 0.0, 1.0],
            _ => unreachable!(),
        });
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let mut options = small_analysis_options();
        options.patches.push(AnalysisPatch {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        });

        let analysis = engine
            .analyze_image(&graph, source, &options, None)
            .unwrap();

        assert_eq!(analysis.target_kind, "image");
        assert_eq!(analysis.diagnostics.analysis_space, "rec2020-linear");
        assert_eq!(analysis.diagnostics.definition_width, 2);
        assert_eq!(analysis.diagnostics.execution_width, 2);
        assert_eq!(
            analysis.diagnostics.resampling_policy,
            ResamplingPolicy::None
        );
        assert_eq!(
            analysis.rgb_histogram,
            vec![1, 1, 1, 1, 2, 0, 1, 1, 3, 0, 1, 0]
        );
        assert_eq!(analysis.luminance_histogram, vec![1, 1, 2, 0]);
        assert_eq!(analysis.low_clipping_counts, [1, 2, 3]);
        assert_eq!(analysis.high_clipping_counts, [1, 0, 0]);
        assert_eq!(analysis.rgb_percentiles[0], [0.125, 0.375, 0.875]);
        assert_eq!(analysis.luminance_percentiles, [0.125, 0.375, 0.625]);
        assert_eq!(
            analysis.waveform,
            vec![
                1, 0, 0, 0, // luminance 0.000-0.250
                0, 0, 1, 0, // luminance 0.250-0.500
                1, 0, 1, 0, // luminance 0.500-0.750
                0, 0, 0, 0,
            ]
        );
        assert_eq!(
            analysis.vectorscope,
            vec![
                0, 0, 0, 0, // Cr -0.500..-0.250, Cb -0.500..-0.250...
                1, 0, 0, 0, // Cr -0.250..0.000
                0, 0, 2, 0, // neutral and near-neutral
                0, 1, 0, 0, // red
            ]
        );

        let patch = &analysis.patches[0];
        assert_eq!(patch.pixel_count, 4);
        assert!((patch.rgb_mean[0] - 0.4375).abs() < 1.0e-6);
        assert!((patch.rgb_mean[1] - 0.3125).abs() < 1.0e-6);
        assert!((patch.rgb_mean[2] - 0.125).abs() < 1.0e-6);
        assert_eq!(patch.rgb_min, [0.0, 0.0, 0.0]);
        assert_eq!(patch.rgb_max, [1.0, 0.75, 0.5]);
    }

    #[test]
    fn image_analysis_preserves_out_of_range_patch_values_and_clamps_bins() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(solid_image(1, 1, [-0.25, 0.5, 2.0]));
        let mut options = small_analysis_options();
        options.patches.push(AnalysisPatch {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        });

        let analysis = engine
            .analyze_image(&graph, source, &options, None)
            .unwrap();
        let patch = &analysis.patches[0];

        assert_eq!(patch.rgb_mean, [-0.25, 0.5, 2.0]);
        assert_eq!(patch.rgb_min, [-0.25, 0.5, 2.0]);
        assert_eq!(patch.rgb_max, [-0.25, 0.5, 2.0]);
        assert_eq!(analysis.low_clipping_counts[0], 1);
        assert_eq!(analysis.high_clipping_counts[2], 1);
        assert_eq!(analysis.rgb_histogram[0], 1);
        assert_eq!(analysis.rgb_histogram[3 * 4 - 1], 1);
    }

    #[test]
    fn tiled_analysis_matches_full_frame_for_images_outputs_and_masks() {
        let full_engine = Engine::new().unwrap();
        let mut tiled_engine = Engine::new().unwrap();
        tiled_engine.renderer.capabilities.max_texture_dimension_2d = 128;

        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(300, 180).unwrap();
        let adjusted = graph.exposure(source, 0.7).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.55,
                    center_y: 0.45,
                    radius_x: 0.35,
                    radius_y: 0.3,
                    feather: 0.2,
                },
            )
            .unwrap();
        let blended = graph.blend(source, adjusted, mask).unwrap();
        let output = graph.output(blended, ColorSpace::DisplayP3).unwrap();
        let options = AnalysisOptions {
            bins: 32,
            waveform_width: 64,
            waveform_levels: 64,
            vectorscope_size: 32,
            patches: vec![
                AnalysisPatch {
                    x: 0.2,
                    y: 0.1,
                    width: 0.5,
                    height: 0.7,
                },
                AnalysisPatch {
                    x: 0.0,
                    y: 0.0,
                    width: 0.15,
                    height: 0.1,
                },
            ],
        };

        tiled_engine.renderer.take_allocations();
        for node in [blended, output] {
            let full = full_engine
                .analyze_image(&graph, node, &options, None)
                .unwrap();
            let tiled = tiled_engine
                .analyze_image(&graph, node, &options, None)
                .unwrap();
            assert_eq!(tiled.pixel_count, full.pixel_count);
            assert_eq!(tiled.rgb_histogram, full.rgb_histogram);
            assert_eq!(tiled.luminance_histogram, full.luminance_histogram);
            assert_eq!(tiled.waveform, full.waveform);
            assert_eq!(tiled.vectorscope, full.vectorscope);
            assert_eq!(tiled.low_clipping_counts, full.low_clipping_counts);
            assert_eq!(tiled.high_clipping_counts, full.high_clipping_counts);
            assert_eq!(tiled.patches.len(), full.patches.len());
            for (tiled, full) in tiled.patches.iter().zip(&full.patches) {
                assert_eq!(tiled.pixel_count, full.pixel_count);
                assert_eq!(tiled.rgb_min, full.rgb_min);
                assert_eq!(tiled.rgb_max, full.rgb_max);
                assert_eq!(tiled.luminance_min, full.luminance_min);
                assert_eq!(tiled.luminance_max, full.luminance_max);
                for channel in 0..3 {
                    assert!((tiled.rgb_mean[channel] - full.rgb_mean[channel]).abs() < 2.0e-5);
                }
                assert!((tiled.luminance_mean - full.luminance_mean).abs() < 2.0e-5);
            }
        }

        let mask_options = AnalysisOptions {
            patches: Vec::new(),
            ..options.clone()
        };
        let full_mask = full_engine
            .analyze_mask(&graph, mask, &mask_options, None)
            .unwrap();
        let tiled_mask = tiled_engine
            .analyze_mask(&graph, mask, &mask_options, None)
            .unwrap();
        assert_eq!(tiled_mask.pixel_count, full_mask.pixel_count);
        assert_eq!(tiled_mask.coverage_histogram, full_mask.coverage_histogram);
        assert_eq!(tiled_mask.coverage_min, full_mask.coverage_min);
        assert_eq!(tiled_mask.coverage_max, full_mask.coverage_max);
        assert!((tiled_mask.coverage_mean - full_mask.coverage_mean).abs() < 2.0e-5);

        let allocations = tiled_engine.renderer.take_allocations();
        assert!(allocations.len() > 1);
        assert!(
            allocations
                .iter()
                .all(|allocation| allocation.width <= 128 && allocation.height <= 128),
            "{allocations:?}"
        );
    }

    #[test]
    fn output_analysis_encodes_on_gpu_without_full_frame_readback() {
        let engine = Engine::new().unwrap();
        let source_rgb = [0.25, 0.12, 0.05];
        let source_image = solid_image(32, 24, source_rgb);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let mut options = small_analysis_options();
        options.waveform_width = 32;
        options.waveform_levels = 24;
        options.vectorscope_size = 32;
        options.patches.push(AnalysisPatch {
            x: 0.25,
            y: 0.25,
            width: 0.5,
            height: 0.5,
        });

        engine.renderer.take_allocations();
        engine.renderer.take_readbacks();
        for color_space in [ColorSpace::Srgb, ColorSpace::DisplayP3] {
            let output = graph.output(source, color_space).unwrap();
            let analysis = engine
                .analyze_image(&graph, output, &options, None)
                .unwrap();

            assert_eq!(analysis.target_kind, "output");
            assert_eq!(
                analysis.diagnostics.analysis_space,
                format!("{}-encoded", color_space.name())
            );
            let matrix = rec2020_to(color_space);
            for (channel, row) in matrix.iter().enumerate() {
                let linear = row
                    .iter()
                    .zip(source_rgb)
                    .map(|(coefficient, value)| coefficient * value)
                    .sum::<f32>();
                let encoded = if linear <= 0.003_130_8 {
                    12.92 * linear
                } else {
                    1.055 * linear.powf(1.0 / 2.4) - 0.055
                };
                let quantized = (encoded * 255.0).round() / 255.0;
                assert!(
                    (analysis.patches[0].rgb_mean[channel] - f64::from(quantized)).abs() < 1.0e-6,
                    "{color_space:?} channel {channel}: expected {quantized}, analyzed {}",
                    analysis.patches[0].rgb_mean[channel]
                );
            }
        }
        let allocations = engine.renderer.take_allocations();
        assert_eq!(
            allocations
                .iter()
                .filter(|allocation| {
                    allocation.label == "analysis output encoding"
                        && allocation.width == 32
                        && allocation.height == 24
                })
                .count(),
            2
        );
        assert!(
            allocations
                .iter()
                .all(|allocation| allocation.label != "encoded output")
        );
        let readbacks = engine.renderer.take_readbacks();
        assert!(
            readbacks
                .iter()
                .all(|readback| readback.label != "encoded output")
        );
        assert!(readbacks.iter().all(|readback| matches!(
            readback.label.as_str(),
            "scope counters" | "patch statistics partials"
        )));
        assert!(
            readbacks
                .iter()
                .all(|readback| readback.bytes <= super::MAX_ANALYSIS_ELEMENTS * 4)
        );
    }

    #[test]
    fn output_analysis_quantization_and_clipping_match_the_rgba8_frame() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(solid_image(4, 3, [2.0, -0.5, 0.25]));
        let output = graph.output(source, ColorSpace::Srgb).unwrap();
        let mut options = small_analysis_options();
        options.patches.push(AnalysisPatch {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        });

        let analysis = engine
            .analyze_image(&graph, output, &options, None)
            .unwrap();
        let frame = engine.render(&graph, output, None).unwrap();
        let stats = frame.stats();
        let pixels = 4 * 3;

        assert_eq!(analysis.low_clipping_counts, [0, pixels, 0]);
        assert_eq!(analysis.high_clipping_counts, [pixels, 0, 0]);
        let analyzed_u8 = analysis.patches[0]
            .rgb_max
            .map(|value| (value * 255.0).round() as u8);
        assert_eq!(stats.channel_min, analyzed_u8);
        assert_eq!(stats.channel_max, analyzed_u8);
        assert!((stats.low_clipping_percent - 100.0 / 3.0).abs() < 1.0e-6);
        assert!((stats.high_clipping_percent - 100.0 / 3.0).abs() < 1.0e-6);
        for value in analysis.patches[0].rgb_max {
            let quantized = (value * 255.0).round() / 255.0;
            assert!((value - quantized).abs() < 1.0e-7);
        }
    }

    fn expected_rgb_histogram(frame: &Frame, bins: u32) -> Vec<u64> {
        let mut histogram = vec![0_u64; 3 * bins as usize];
        for pixel in frame.pixels.chunks_exact(4) {
            for channel in 0..3 {
                let bin = (u32::from(pixel[channel]) * bins / 255).min(bins - 1);
                histogram[channel * bins as usize + bin as usize] += 1;
            }
        }
        histogram
    }

    #[test]
    fn output_analysis_matches_the_real_rgba8_frame_at_quantization_boundaries() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(97, 61).unwrap();
        let exposed = graph.exposure(source, -0.5).unwrap();
        let output = graph.output(exposed, ColorSpace::Srgb).unwrap();
        let mut options = small_analysis_options();
        options.bins = 256;
        options.patches.push(AnalysisPatch {
            x: (76.01) / 97.0,
            y: (55.01) / 61.0,
            width: 0.99 / 97.0,
            height: 0.99 / 61.0,
        });

        let frame = engine.render(&graph, output, None).unwrap();
        let analysis = engine
            .analyze_image(&graph, output, &options, None)
            .unwrap();
        let actual = pixel(&frame, 76, 55);

        assert_eq!(analysis.patches[0].pixel_count, 1);
        assert_eq!(
            analysis.patches[0]
                .rgb_mean
                .map(|value| (value * 255.0).round() as u8),
            actual[..3]
        );
        assert_eq!(
            analysis.rgb_histogram,
            expected_rgb_histogram(&frame, options.bins)
        );
        assert_eq!(
            analysis.low_clipping_counts,
            std::array::from_fn(|channel| {
                frame
                    .pixels
                    .chunks_exact(4)
                    .filter(|pixel| pixel[channel] == 0)
                    .count() as u64
            })
        );
        assert_eq!(
            analysis.high_clipping_counts,
            std::array::from_fn(|channel| {
                frame
                    .pixels
                    .chunks_exact(4)
                    .filter(|pixel| pixel[channel] == 255)
                    .count() as u64
            })
        );
    }

    #[test]
    fn output_analysis_matches_real_rgba8_bytes_near_all_8_bit_boundaries() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = test_image(510, 1, |x, _| {
            let boundary = (x / 2) as f32 + 0.5;
            let encoded = boundary / 255.0;
            let linear = if encoded <= 0.040_45 {
                encoded / 12.92
            } else {
                ((encoded + 0.055) / 1.055).powf(2.4)
            };
            let offset = if x % 2 == 0 { -1.0e-6 } else { 1.0e-6 };
            let value = linear * (1.0 + offset);
            [value, value, value, 1.0]
        });
        let source = graph.decoded_for_test(source);
        let output = graph.output(source, ColorSpace::Srgb).unwrap();
        let mut options = small_analysis_options();
        options.bins = 256;

        let frame = engine.render(&graph, output, None).unwrap();
        let analysis = engine
            .analyze_image(&graph, output, &options, None)
            .unwrap();

        assert_eq!(
            analysis.rgb_histogram,
            expected_rgb_histogram(&frame, options.bins)
        );
    }

    #[test]
    fn output_analysis_patch_mean_matches_the_real_rgba8_frame() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(533, 800).unwrap();
        let exposed = graph.exposure(source, -0.5).unwrap();
        let output = graph.output(exposed, ColorSpace::DisplayP3).unwrap();
        let patch = AnalysisPatch {
            x: 0.30,
            y: 0.15,
            width: 0.25,
            height: 0.20,
        };
        let [min_x, min_y, max_x, max_y] = patch_pixel_bounds(&patch, 533, 800);
        let mut options = small_analysis_options();
        options.bins = 256;
        options.patches.push(patch);

        let frame = engine.render(&graph, output, None).unwrap();
        let analysis = engine
            .analyze_image(&graph, output, &options, None)
            .unwrap();
        let patch = &analysis.patches[0];
        assert_eq!(
            patch.pixel_count,
            u64::from(max_x - min_x) * u64::from(max_y - min_y)
        );

        for channel in 0..3 {
            let mut sum = 0_u64;
            for y in min_y..max_y {
                for x in min_x..max_x {
                    sum += u64::from(pixel(&frame, x, y)[channel]);
                }
            }
            let expected = sum as f64 / patch.pixel_count as f64 / 255.0;
            assert!(
                (patch.rgb_mean[channel] - expected).abs() < 5.0e-7,
                "channel {channel} mean error was {}",
                patch.rgb_mean[channel] - expected
            );
        }
    }

    #[test]
    fn image_analysis_rejects_non_finite_scene_linear_samples() {
        let engine = Engine::new().unwrap();
        for (label, value) in [
            ("nan", f32::NAN),
            ("positive infinity", f32::INFINITY),
            ("negative infinity", f32::NEG_INFINITY),
        ] {
            let mut graph = Graph::new();
            let source = graph.decoded_for_test(solid_image(1, 1, [value, 0.5, 0.25]));
            let error = engine
                .analyze_image(&graph, source, &small_analysis_options(), None)
                .unwrap_err();
            assert!(
                matches!(&error, Error::Analysis(message) if message.contains("non-finite")),
                "{label}: {error}"
            );
        }
    }

    #[test]
    fn output_analysis_normalizes_non_finite_scene_linear_inputs_like_the_frame() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(test_image(3, 1, |x, _| match x {
            0 => [f32::NAN, 0.25, 0.5, 1.0],
            1 => [f32::INFINITY, 0.25, 0.5, 1.0],
            2 => [f32::NEG_INFINITY, 0.25, 0.5, 1.0],
            _ => unreachable!(),
        }));
        let output = graph.output(source, ColorSpace::Srgb).unwrap();
        let mut options = small_analysis_options();
        options.bins = 256;
        options.patches.push(AnalysisPatch {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        });

        let frame = engine.render(&graph, output, None).unwrap();
        let analysis = engine
            .analyze_image(&graph, output, &options, None)
            .unwrap();

        assert_eq!(pixel(&frame, 0, 0)[0], 0);
        assert_eq!(pixel(&frame, 1, 0)[0], 255);
        assert_eq!(pixel(&frame, 2, 0)[0], 0);
        assert_eq!(
            analysis.rgb_histogram,
            expected_rgb_histogram(&frame, options.bins)
        );
        assert_eq!(analysis.patches[0].rgb_min[0], 0.0);
        assert_eq!(analysis.patches[0].rgb_max[0], 1.0);
        assert!((analysis.patches[0].rgb_mean[0] - 1.0 / 3.0).abs() < 1.0e-7);
    }

    #[test]
    fn finite_hdr_patch_extrema_do_not_use_sentinels() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(solid_image(1, 1, [2.0e30, 0.5, -1.0]));
        let mut options = small_analysis_options();
        options.patches.push(AnalysisPatch {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        });

        let analysis = engine
            .analyze_image(&graph, source, &options, None)
            .unwrap();

        let expected = f64::from(2.0e30_f32);
        assert_eq!(analysis.patches[0].rgb_min, [expected, 0.5, -1.0]);
        assert_eq!(analysis.patches[0].rgb_max, [expected, 0.5, -1.0]);
    }

    #[test]
    fn patch_bounds_at_the_right_and_bottom_edges_select_a_pixel() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(2, 2).unwrap();
        let mut options = small_analysis_options();
        options.patches = vec![
            AnalysisPatch {
                x: 0.999_999_99,
                y: 0.0,
                width: 1.0e-8,
                height: 0.5,
            },
            AnalysisPatch {
                x: 0.0,
                y: 0.999_999_99,
                width: 0.5,
                height: 1.0e-8,
            },
        ];

        let analysis = engine
            .analyze_image(&graph, source, &options, None)
            .unwrap();

        assert_eq!(
            analysis
                .patches
                .iter()
                .map(|patch| patch.pixel_count)
                .collect::<Vec<_>>(),
            vec![1, 1]
        );
    }

    #[test]
    fn patch_mean_uses_workgroup_partials_with_f64_cpu_aggregation() {
        let engine = Engine::new().unwrap();
        let size = 4097;
        let source = test_image(size, size, |x, y| {
            let value = (x + y) as f32 / (2 * (size - 1)) as f32;
            [value, value, value, 1.0]
        });
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source);
        let mut options = small_analysis_options();
        options.patches.push(AnalysisPatch {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        });

        let analysis = engine
            .analyze_image(&graph, source, &options, None)
            .unwrap();

        assert!(
            (analysis.patches[0].rgb_mean[0] - 0.5).abs() < 2.0e-7,
            "mean error was {}",
            analysis.patches[0].rgb_mean[0] - 0.5
        );
    }

    #[test]
    fn mask_mean_uses_workgroup_partials_with_f64_cpu_aggregation() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(12000, 9000).unwrap();
        let mask = graph
            .linear_gradient_mask(
                source,
                LinearGradientMaskSettings {
                    start_x: 0.0,
                    start_y: 0.5,
                    end_x: 1.0,
                    end_y: 0.5,
                },
            )
            .unwrap();

        let analysis = engine
            .analyze_mask(&graph, mask, &small_analysis_options(), None)
            .unwrap();

        assert!(
            (analysis.coverage_mean - 0.5).abs() < 2.0e-7,
            "mean error was {}",
            analysis.coverage_mean - 0.5
        );
    }

    #[test]
    fn analysis_evaluates_only_the_requested_reachable_subgraph() {
        let engine = Engine::new().unwrap();
        let source_image = solid_image(32, 24, [0.2, 0.2, 0.2]);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let unused = graph.exposure(source, 1.0).unwrap();
        let unused = graph
            .three_way_grade(
                unused,
                ThreeWayGradeSettings {
                    shadows: ColorWheelSettings {
                        hue: 220.0,
                        strength: 0.4,
                    },
                    midtones: ColorWheelSettings {
                        hue: 0.0,
                        strength: 0.0,
                    },
                    highlights: ColorWheelSettings {
                        hue: 0.0,
                        strength: 0.0,
                    },
                },
            )
            .unwrap();
        graph.output(unused, ColorSpace::Srgb).unwrap();

        engine.renderer.take_allocations();
        let analysis = engine
            .analyze_image(&graph, source, &small_analysis_options(), None)
            .unwrap();
        let labels = engine
            .renderer
            .take_allocations()
            .into_iter()
            .map(|allocation| allocation.label)
            .collect::<Vec<_>>();

        assert_eq!(analysis.pixel_count, 32 * 24);
        assert!(labels.iter().all(|label| label == "decoded source"));
    }

    #[test]
    fn mask_analysis_reports_constant_hard_and_soft_coverage() {
        let engine = Engine::new().unwrap();
        let source_image = solid_image(64, 16, [0.18, 0.18, 0.18]);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let full = graph
            .luminance_range_mask(
                source,
                LuminanceRangeMaskSettings {
                    low_ev: -30.0,
                    high_ev: 30.0,
                    feather_ev: 0.0,
                },
            )
            .unwrap();
        let empty = graph
            .luminance_range_mask(
                source,
                LuminanceRangeMaskSettings {
                    low_ev: 8.0,
                    high_ev: 9.0,
                    feather_ev: 0.0,
                },
            )
            .unwrap();
        let hard = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.25,
                    radius_y: 0.25,
                    feather: 0.0,
                },
            )
            .unwrap();
        let soft = graph
            .linear_gradient_mask(
                source,
                LinearGradientMaskSettings {
                    start_x: 0.25,
                    start_y: 0.5,
                    end_x: 0.75,
                    end_y: 0.5,
                },
            )
            .unwrap();
        let inverted_full = graph.invert_mask(full).unwrap();
        let options = small_analysis_options();

        let full_analysis = engine.analyze_mask(&graph, full, &options, None).unwrap();
        let empty_analysis = engine.analyze_mask(&graph, empty, &options, None).unwrap();
        let hard_analysis = engine.analyze_mask(&graph, hard, &options, None).unwrap();
        let soft_analysis = engine.analyze_mask(&graph, soft, &options, None).unwrap();
        let inverted_analysis = engine
            .analyze_mask(&graph, inverted_full, &options, None)
            .unwrap();

        assert_eq!(full_analysis.coverage_min, 1.0);
        assert_eq!(full_analysis.coverage_max, 1.0);
        assert_eq!(full_analysis.coverage_mean, 1.0);
        assert_eq!(full_analysis.coverage_histogram, vec![0, 0, 0, 1024]);
        assert_eq!(empty_analysis.coverage_min, 0.0);
        assert_eq!(empty_analysis.coverage_max, 0.0);
        assert_eq!(empty_analysis.coverage_mean, 0.0);
        assert_eq!(empty_analysis.coverage_histogram, vec![1024, 0, 0, 0]);
        assert_eq!(hard_analysis.coverage_min, 0.0);
        assert_eq!(hard_analysis.coverage_max, 1.0);
        assert!(hard_analysis.coverage_mean > 0.0);
        assert!(hard_analysis.coverage_mean < 1.0);
        assert_eq!(soft_analysis.coverage_min, 0.0);
        assert_eq!(soft_analysis.coverage_max, 1.0);
        assert!((soft_analysis.coverage_mean - 0.5).abs() < 0.03);
        assert!(
            soft_analysis
                .coverage_histogram
                .iter()
                .filter(|count| **count > 0)
                .count()
                > 2
        );
        assert_eq!(inverted_analysis.coverage_min, 0.0);
        assert_eq!(inverted_analysis.coverage_max, 0.0);
        assert_eq!(inverted_analysis.coverage_mean, 0.0);
        assert_eq!(
            inverted_analysis.diagnostics.analysis_space,
            "mask-coverage"
        );
    }

    #[test]
    fn analysis_preview_matches_b01_execution_resolution_and_policy() {
        let engine = Engine::new().unwrap();
        let source_image = solid_image(80, 48, [0.2, 0.3, 0.4]);
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let options = small_analysis_options();

        let analysis = engine
            .analyze_image(&graph, source, &options, Some(40))
            .unwrap();

        assert_eq!(analysis.diagnostics.definition_width, 80);
        assert_eq!(analysis.diagnostics.definition_height, 48);
        assert_eq!(analysis.diagnostics.execution_width, 40);
        assert_eq!(analysis.diagnostics.execution_height, 24);
        assert_eq!(
            analysis.diagnostics.resampling_policy,
            ResamplingPolicy::AreaAverage
        );
        assert_eq!(analysis.pixel_count, 40 * 24);
        assert_eq!(analysis.rgb_histogram.iter().sum::<u64>(), 3 * 40 * 24);
        assert_eq!(analysis.waveform.iter().sum::<u64>(), 40 * 24);
        assert_eq!(analysis.vectorscope.iter().sum::<u64>(), 40 * 24);
    }

    #[test]
    fn analysis_limits_and_patch_validation_are_explicit() {
        let mut options = small_analysis_options();
        options.bins = 3;
        assert!(matches!(
            validate_analysis_options(&options),
            Err(Error::Analysis(message)) if message.contains("bins")
        ));

        let mut options = small_analysis_options();
        options.waveform_width = 1;
        assert!(matches!(
            validate_analysis_options(&options),
            Err(Error::Analysis(message)) if message.contains("waveform_width")
        ));

        let mut options = small_analysis_options();
        options.patches = vec![
            AnalysisPatch {
                x: 0.9,
                y: 0.0,
                width: 0.2,
                height: 0.2,
            };
            33
        ];
        assert!(matches!(
            validate_analysis_options(&options),
            Err(Error::Analysis(message)) if message.contains("at most")
        ));

        let mut options = small_analysis_options();
        options.patches = vec![AnalysisPatch {
            x: 0.8,
            y: 0.0,
            width: 0.4,
            height: 0.2,
        }];
        assert!(matches!(
            validate_analysis_options(&options),
            Err(Error::Analysis(message)) if message.contains("inside")
        ));

        let mut options = small_analysis_options();
        options.waveform_width = 1024;
        options.waveform_levels = 1024;
        options.vectorscope_size = 1024;
        assert!(matches!(
            validate_analysis_options(&options),
            Err(Error::Analysis(message)) if message.contains("element limit")
        ));
    }

    #[test]
    fn exported_icc_profiles_are_aligned_and_parseable() {
        for color_space in [ColorSpace::Srgb, ColorSpace::DisplayP3] {
            let bytes = encode_icc_profile(color_space).unwrap();
            assert_eq!(bytes.len() % 4, 0);
            assert_eq!(
                u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize,
                bytes.len()
            );
            moxcms::ColorProfile::new_from_slice(&bytes).unwrap();
        }
    }

    #[test]
    fn cache_key_is_sensitive_to_every_render_contract_input() {
        let node_hash = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let manifest = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let tiling = TilingContract {
            mode: ExecutionMode::Tiled,
            tile_width: 1024,
            tile_height: 1024,
            canvas: (320, 200),
            region: PixelRegion::new(0, 0, 1024, 200),
        };
        let base = cache_key(
            CacheKind::Image,
            node_hash,
            Some((320, 200)),
            manifest,
            tiling,
        );
        assert_ne!(
            base,
            cache_key(
                CacheKind::Mask,
                node_hash,
                Some((320, 200)),
                manifest,
                tiling,
            )
        );
        assert_ne!(
            base,
            cache_key(
                CacheKind::Image,
                "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                Some((320, 200)),
                manifest,
                tiling,
            )
        );
        assert_ne!(
            base,
            cache_key(
                CacheKind::Image,
                node_hash,
                Some((160, 100)),
                manifest,
                tiling,
            )
        );
        assert_ne!(
            base,
            cache_key(
                CacheKind::Image,
                node_hash,
                Some((320, 200)),
                "sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
                tiling,
            )
        );
        assert_ne!(
            base,
            cache_key(
                CacheKind::Image,
                node_hash,
                Some((320, 200)),
                manifest,
                TilingContract {
                    tile_width: 61,
                    tile_height: 61,
                    ..tiling
                },
            )
        );
        assert_ne!(
            cache_key(
                CacheKind::Source,
                node_hash,
                None,
                manifest,
                TilingContract {
                    canvas: (640, 400),
                    ..tiling
                },
            ),
            cache_key(
                CacheKind::Source,
                node_hash,
                None,
                manifest,
                TilingContract {
                    canvas: (640, 400),
                    region: PixelRegion::new(0, 0, 320, 200),
                    ..tiling
                },
            )
        );
        assert_ne!(
            base,
            cache_key(
                CacheKind::Image,
                node_hash,
                Some((320, 200)),
                manifest,
                TilingContract {
                    mode: ExecutionMode::FullFrame,
                    tile_width: 320,
                    tile_height: 200,
                    ..tiling
                },
            )
        );
    }

    #[test]
    fn shader_manifest_versions_the_shared_color_math_snippet() {
        assert!(SHADER_MANIFEST.contains(COLOR_MATH_VERSION));
        assert!(
            include_str!("shaders/color_math.wgsl").contains(COLOR_MATH_VERSION),
            "shared WGSL snippet marker and manifest version must stay synchronized"
        );
    }

    fn wgsl_vec3_constant(source: &str, name: &str) -> [f32; 3] {
        let prefix = format!("const {name}: vec3<f32> = vec3<f32>(");
        let start = source.find(&prefix).unwrap() + prefix.len();
        let end = source[start..].find(");").unwrap() + start;
        let values: Vec<f32> = source[start..end]
            .split(',')
            .map(|value| value.trim().parse().unwrap())
            .collect();
        values.try_into().unwrap()
    }

    #[test]
    fn shared_wgsl_color_matrices_match_the_cpu_reference_constants() {
        let source = include_str!("shaders/color_math.wgsl");
        let wgsl_rec2020_to_lms = [
            wgsl_vec3_constant(source, "REC2020_TO_LMS_0"),
            wgsl_vec3_constant(source, "REC2020_TO_LMS_1"),
            wgsl_vec3_constant(source, "REC2020_TO_LMS_2"),
        ];
        let wgsl_oklab_to_lms = [
            wgsl_vec3_constant(source, "OKLAB_TO_LMS_ROOT_0"),
            wgsl_vec3_constant(source, "OKLAB_TO_LMS_ROOT_1"),
            wgsl_vec3_constant(source, "OKLAB_TO_LMS_ROOT_2"),
        ];
        let wgsl_lms_to_rec2020 = [
            wgsl_vec3_constant(source, "LMS_TO_REC2020_0"),
            wgsl_vec3_constant(source, "LMS_TO_REC2020_1"),
            wgsl_vec3_constant(source, "LMS_TO_REC2020_2"),
        ];

        for (wgsl, cpu) in [
            (wgsl_rec2020_to_lms, crate::color::rec2020_to_lms_matrix()),
            (wgsl_oklab_to_lms, crate::color::oklab_to_lms_matrix()),
            (wgsl_lms_to_rec2020, crate::color::lms_to_rec2020_matrix()),
        ] {
            for row in 0..3 {
                for column in 0..3 {
                    assert!(
                        (wgsl[row][column] - cpu[row][column]).abs() < 5.0e-7,
                        "constant [{row}][{column}] {} != {}",
                        wgsl[row][column],
                        cpu[row][column]
                    );
                }
            }
        }
    }

    fn median(values: &mut [f64]) -> f64 {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }

    fn benchmark_cache_diagnostics(frame: &Frame) -> serde_json::Value {
        let diagnostics = frame.diagnostics();
        serde_json::json!({
            "hits": diagnostics.cache_hits,
            "misses": diagnostics.cache_misses,
            "evictions": diagnostics.cache_evictions,
            "used_bytes": diagnostics.cache_used_bytes,
            "budget_bytes": diagnostics.cache_budget_bytes,
            "bypassed": diagnostics.cache_bypassed,
        })
    }

    #[test]
    #[ignore = "run explicitly for the common-grading-v1 performance scenario"]
    fn common_grading_v1_benchmark() {
        const RUNS: usize = 7;
        const CACHE_MISS_BUDGET_MS: f64 = 100.0;
        const LEAF_CHANGE_BUDGET_MS: f64 = 50.0;

        let engine = Engine::new().unwrap();
        let build = |blacks_amount: f32| {
            let mut graph = Graph::new();
            let source = graph.synthetic_pattern(2048, 1365).unwrap();
            let mut image = graph.blacks(source, blacks_amount).unwrap();
            image = graph.shadows(image, 0.45).unwrap();
            image = graph.highlights(image, -0.25).unwrap();
            image = graph.whites(image, 0.2).unwrap();
            image = graph
                .rgb_curve(
                    image,
                    RgbCurveSettings {
                        red: vec![(0.0, 0.0), (0.5, 0.53), (1.0, 1.04)],
                        green: vec![(0.0, 0.0), (0.5, 0.51), (1.0, 1.02)],
                        blue: vec![(0.0, 0.01), (0.5, 0.49), (1.0, 0.98)],
                    },
                )
                .unwrap();
            image = graph
                .oklch_adjust(
                    image,
                    OklchAdjustSettings {
                        hue_shift: 6.0,
                        chroma_scale: 1.04,
                        lightness_offset: 0.005,
                    },
                )
                .unwrap();
            image = graph
                .hue_bands(
                    image,
                    std::array::from_fn(|index| HueBandSettings {
                        hue_shift: index as f32 - 3.5,
                        chroma_scale: 1.0 + index as f32 * 0.005,
                        lightness_offset: 0.0,
                    }),
                )
                .unwrap();
            image = graph
                .black_white_mix(
                    image,
                    BlackWhiteMixSettings {
                        weights: [0.2, 0.6, 0.2],
                    },
                )
                .unwrap();
            image = graph.exposure(image, 0.15).unwrap();
            let output = graph.output(image, ColorSpace::Srgb).unwrap();
            (graph, source, output)
        };

        let (mut graph, source, output) = build(-0.35);
        let _warmup = engine.render(&graph, output, None).unwrap();
        let mut cache_miss_samples = Vec::with_capacity(RUNS);
        let mut cache_miss_diagnostics = None;
        for index in 0..RUNS {
            let (cache_miss_graph, _, cache_miss_output) = build(-0.36 - index as f32 * 0.01);
            let frame = engine
                .render(&cache_miss_graph, cache_miss_output, None)
                .unwrap();
            cache_miss_samples.push(frame.render_time_ms());
            cache_miss_diagnostics = Some(benchmark_cache_diagnostics(&frame));
        }

        // Warm the common upstream branch through the normal cache path.
        let first_leaf = graph.shadows(source, 0.1).unwrap();
        let first_leaf_output = graph.output(first_leaf, ColorSpace::Srgb).unwrap();
        engine.render(&graph, first_leaf_output, None).unwrap();

        let mut leaf_samples = Vec::with_capacity(RUNS);
        let mut leaf_diagnostics = None;
        let mut repeated_output = None;
        for index in 0..RUNS {
            let amount = 0.12 + index as f32 * 0.1;
            let leaf = graph.shadows(source, amount).unwrap();
            let leaf_output = graph.output(leaf, ColorSpace::Srgb).unwrap();
            let frame = engine.render(&graph, leaf_output, None).unwrap();
            leaf_samples.push(frame.render_time_ms());
            leaf_diagnostics = Some(benchmark_cache_diagnostics(&frame));
            repeated_output = Some(leaf_output);
        }

        let repeated_output = repeated_output.unwrap();
        let mut output_hit_samples = Vec::with_capacity(RUNS);
        let mut output_hit_diagnostics = None;
        for _ in 0..RUNS {
            let frame = engine.render(&graph, repeated_output, None).unwrap();
            output_hit_samples.push(frame.render_time_ms());
            output_hit_diagnostics = Some(benchmark_cache_diagnostics(&frame));
        }

        let cache_miss_median_ms = median(&mut cache_miss_samples);
        let leaf_change_median_ms = median(&mut leaf_samples);
        let output_cache_hit_median_ms = median(&mut output_hit_samples);
        let adapter = engine.adapter_info();
        let within_budget = cache_miss_median_ms < CACHE_MISS_BUDGET_MS
            && leaf_change_median_ms < LEAF_CHANGE_BUDGET_MS;
        let budget_profile = "Apple M4 Pro / Metal";
        let enforce_budget = adapter.name.contains("Apple M4 Pro")
            || std::env::var_os("CALOTYPE_ENFORCE_BENCHMARK_BUDGET").is_some();
        let report = serde_json::json!({
            "scenario": "common-grading-v1",
            "runs": RUNS,
            "warmup_excluded": true,
            "adapter": adapter.name,
            "backend": adapter.backend,
            "device_type": adapter.device_type,
            "driver": adapter.driver,
            "execution_dimensions": [2048, 1365],
            "graph_shape": [
                "source.synthetic",
                "tone.blacks",
                "tone.shadows",
                "tone.highlights",
                "tone.whites",
                "tone.rgb_curve",
                "color.oklch_adjust",
                "color.hue_bands",
                "color.black_white_mix",
                "tone.exposure",
                "output.display"
            ],
            "cache_miss_graph_median_ms": cache_miss_median_ms,
            "cache_miss_budget_ms": CACHE_MISS_BUDGET_MS,
            "single_leaf_change_median_ms": leaf_change_median_ms,
            "single_leaf_change_budget_ms": LEAF_CHANGE_BUDGET_MS,
            "output_cache_hit_median_ms": output_cache_hit_median_ms,
            "output_cache_hit_is_graph_execution": false,
            "budget_profile": budget_profile,
            "within_budget": within_budget,
            "budget_enforced": enforce_budget,
            "cache_miss_diagnostics": cache_miss_diagnostics,
            "leaf_change_diagnostics": leaf_diagnostics,
            "output_cache_hit_diagnostics": output_hit_diagnostics,
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap());

        if enforce_budget {
            assert!(
                cache_miss_median_ms < CACHE_MISS_BUDGET_MS,
                "common-grading-v1 cache-miss median {cache_miss_median_ms:.3} ms exceeded {CACHE_MISS_BUDGET_MS} ms"
            );
            assert!(
                leaf_change_median_ms < LEAF_CHANGE_BUDGET_MS,
                "common-grading-v1 leaf-change median {leaf_change_median_ms:.3} ms exceeded {LEAF_CHANGE_BUDGET_MS} ms"
            );
        }
    }

    #[test]
    #[ignore = "run explicitly for the 1024-point brush mask performance scenario"]
    fn brush_mask_1024_point_benchmark() {
        const RUNS: usize = 7;
        const BRUSH_BUDGET_MS: f64 = 50.0;
        const POINT_COUNT: usize = 1024;

        let engine = Engine::new().unwrap();
        let stroke = |phase: f32| {
            let points = (0..POINT_COUNT)
                .map(|index| {
                    let t = index as f32 / (POINT_COUNT - 1) as f32;
                    let y = 0.5 + 0.26 * (t * std::f32::consts::TAU * 3.0 + phase).sin();
                    [0.03 + 0.94 * t, y]
                })
                .collect();
            BrushStroke {
                points,
                radius: 0.035,
                hardness: 0.65,
                flow: 1.0,
                erase: false,
            }
        };
        let build = |phase: f32| {
            let mut graph = Graph::new();
            let source = graph.synthetic_pattern(2048, 1365).unwrap();
            let brush = graph
                .brush_mask(
                    source,
                    BrushMaskSettings {
                        strokes: vec![stroke(phase)],
                    },
                )
                .unwrap();
            let adjusted = graph.exposure(source, 0.5).unwrap();
            let blended = graph.blend(source, adjusted, brush).unwrap();
            let output = graph.output(blended, ColorSpace::Srgb).unwrap();
            (graph, output)
        };

        let (warmup_graph, warmup_output) = build(0.0);
        let _warmup = engine.render(&warmup_graph, warmup_output, None).unwrap();
        let mut samples = Vec::with_capacity(RUNS);
        let mut diagnostics = None;
        for index in 0..RUNS {
            let (graph, output) = build(index as f32 * 0.01);
            let frame = engine.render(&graph, output, None).unwrap();
            samples.push(frame.render_time_ms());
            diagnostics = Some(benchmark_cache_diagnostics(&frame));
        }
        let median_ms = median(&mut samples);
        let adapter = engine.adapter_info();
        let enforce_budget = adapter.name.contains("Apple M4 Pro")
            || std::env::var_os("CALOTYPE_ENFORCE_BENCHMARK_BUDGET").is_some();
        let report = serde_json::json!({
            "scenario": "brush-mask-1024-v1",
            "runs": RUNS,
            "warmup_excluded": true,
            "point_count": POINT_COUNT,
            "stroke_count": 1,
            "adapter": adapter.name,
            "backend": adapter.backend,
            "device_type": adapter.device_type,
            "driver": adapter.driver,
            "execution_dimensions": [2048, 1365],
            "graph_shape": [
                "source.synthetic",
                "mask.brush",
                "tone.exposure",
                "composite.blend",
                "output.display"
            ],
            "median_ms": median_ms,
            "budget_ms": BRUSH_BUDGET_MS,
            "within_budget": median_ms < BRUSH_BUDGET_MS,
            "budget_enforced": enforce_budget,
            "cache_diagnostics": diagnostics,
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap());

        if enforce_budget {
            assert!(
                median_ms < BRUSH_BUDGET_MS,
                "brush-mask-1024-v1 median {median_ms:.3} ms exceeded {BRUSH_BUDGET_MS} ms"
            );
        }
    }

    #[test]
    #[ignore = "run explicitly for the versioned performance scenario suite"]
    fn performance_scenarios_v1_benchmark() {
        const RUNS: usize = 7;

        let engine = Engine::new().unwrap();
        let preview_build = |exposure_amount: f32| {
            let mut graph = Graph::new();
            let source = graph.synthetic_pattern(3000, 2000).unwrap();
            let image = graph.exposure(source, exposure_amount).unwrap();
            let image = graph.contrast(image, 0.12).unwrap();
            let output = graph.output(image, ColorSpace::Srgb).unwrap();
            (graph, output)
        };

        let (warmup_graph, warmup_output) = preview_build(0.2);
        let _warmup = engine
            .render(&warmup_graph, warmup_output, Some(2048))
            .unwrap();

        let mut preview_samples = Vec::with_capacity(RUNS);
        for index in 0..RUNS {
            let (graph, output) = preview_build(0.2 + index as f32 * 0.01);
            let frame = engine.render(&graph, output, Some(2048)).unwrap();
            preview_samples.push(frame.render_time_ms());
        }

        let (cache_graph, cache_output) = preview_build(0.25);
        engine
            .render(&cache_graph, cache_output, Some(2048))
            .unwrap();
        let mut cache_hit_samples = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let frame = engine
                .render(&cache_graph, cache_output, Some(2048))
                .unwrap();
            cache_hit_samples.push(frame.render_time_ms());
        }

        let mut leaf_samples = Vec::with_capacity(RUNS);
        for index in 0..RUNS {
            let mut graph = Graph::new();
            let source = graph.synthetic_pattern(3000, 2000).unwrap();
            let image = graph.exposure(source, 0.2 + index as f32 * 0.02).unwrap();
            let image = graph.contrast(image, 0.12).unwrap();
            let output = graph.output(image, ColorSpace::Srgb).unwrap();
            let frame = engine.render(&graph, output, Some(2048)).unwrap();
            leaf_samples.push(frame.render_time_ms());
        }

        let tiled_engine = Engine::with_memory_budget(24 * 1024 * 1024).unwrap();
        let export_build = |exposure_amount: f32| {
            let mut graph = Graph::new();
            let source = graph.synthetic_pattern(2048, 1365).unwrap();
            let image = graph.exposure(source, exposure_amount).unwrap();
            let image = graph
                .gaussian_blur(image, GaussianBlurSettings { sigma: 0.006 })
                .unwrap();
            let output = graph.output(image, ColorSpace::Srgb).unwrap();
            (graph, output)
        };
        let (warmup_graph, warmup_output) = export_build(0.2);
        let _warmup = tiled_engine
            .render(&warmup_graph, warmup_output, None)
            .unwrap();
        let mut export_samples = Vec::with_capacity(RUNS);
        let mut export_mode = None;
        for index in 0..RUNS {
            let (graph, output) = export_build(0.2 + index as f32 * 0.01);
            let frame = tiled_engine.render(&graph, output, None).unwrap();
            export_samples.push(frame.render_time_ms());
            export_mode = Some(frame.diagnostics().execution_mode);
        }

        let adapter = engine.adapter_info();
        let report = serde_json::json!({
            "scenario": "performance-scenarios-v1",
            "runs": RUNS,
            "warmup_excluded": true,
            "adapter": adapter.name,
            "backend": adapter.backend,
            "device_type": adapter.device_type,
            "driver": adapter.driver,
            "preview_2k_median_ms": median(&mut preview_samples),
            "repeated_preview_median_ms": median(&mut cache_hit_samples),
            "parameter_change_median_ms": median(&mut leaf_samples),
            "tiled_export_median_ms": median(&mut export_samples),
            "tiled_export_mode": export_mode.map(ExecutionMode::name),
            "decode_readback_encode_note":
                "decode and file encode are host-codec boundaries outside the GPU graph; readback is included in every rendered frame timing and has no separate GPU stage",
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    }

    #[test]
    fn cache_reuses_siblings_and_only_recomputes_changed_downstream_nodes() {
        let engine = Engine::with_memory_budget(16 * 1024 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(64, 48).unwrap();
        let base = graph.saturation(source, 0.8).unwrap();
        let first_branch = graph.exposure(base, 0.25).unwrap();
        let second_branch = graph.exposure(base, 0.9).unwrap();
        let first_output = graph.output(first_branch, ColorSpace::Srgb).unwrap();
        let second_output = graph.output(second_branch, ColorSpace::Srgb).unwrap();

        let first = engine.render(&graph, first_output, None).unwrap();
        assert_eq!(first.diagnostics().cache_misses, 4);
        assert_eq!(first.diagnostics().cache_hits, 0);

        engine.renderer.take_allocations();
        let sibling = engine.render(&graph, second_output, None).unwrap();
        let allocations = engine.renderer.take_allocations();
        assert_eq!(
            sibling.diagnostics().cache_hits,
            1,
            "{:?} {allocations:?}",
            sibling.diagnostics()
        );
        assert_eq!(sibling.diagnostics().cache_misses, 2);
        assert!(
            allocations.iter().all(|allocation| matches!(
                allocation.label.as_str(),
                "exposure" | "encoded output"
            ))
        );

        let third_branch = graph.exposure(base, 0.55).unwrap();
        let third_output = graph.output(third_branch, ColorSpace::Srgb).unwrap();
        let changed = engine.render(&graph, third_output, None).unwrap();
        assert_eq!(changed.diagnostics().cache_hits, 1);
        assert_eq!(changed.diagnostics().cache_misses, 2);
        assert_ne!(first.pixels, changed.pixels);
    }

    #[test]
    fn cache_reuses_typed_masks_when_downstream_adjustments_change() {
        let engine = Engine::with_memory_budget(16 * 1024 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(64, 48).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.3,
                    radius_y: 0.4,
                    feather: 0.2,
                },
            )
            .unwrap();
        let first_adjusted = graph.exposure(source, 0.25).unwrap();
        let second_adjusted = graph.exposure(source, 0.75).unwrap();
        let first = graph.blend(source, first_adjusted, mask).unwrap();
        let second = graph.blend(source, second_adjusted, mask).unwrap();
        let first_output = graph.output(first, ColorSpace::Srgb).unwrap();
        let second_output = graph.output(second, ColorSpace::Srgb).unwrap();

        engine.render(&graph, first_output, None).unwrap();
        engine.renderer.take_allocations();
        let changed = engine.render(&graph, second_output, None).unwrap();
        let allocations = engine.renderer.take_allocations();

        assert_eq!(changed.diagnostics().cache_hits, 2);
        assert_eq!(changed.diagnostics().cache_misses, 2);
        assert_eq!(
            allocations
                .iter()
                .map(|allocation| allocation.label.as_str())
                .collect::<Vec<_>>(),
            ["masked exposure", "encoded output"]
        );
    }

    #[test]
    fn repeated_preview_hits_the_encoded_output_without_graph_allocations() {
        let engine = Engine::with_memory_budget(16 * 1024 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(320, 200).unwrap();
        let adjusted = graph.exposure(source, 0.4).unwrap();
        let output = graph.output(adjusted, ColorSpace::Srgb).unwrap();

        let first = engine.render(&graph, output, Some(80)).unwrap();
        engine.renderer.take_allocations();
        let second = engine.render(&graph, output, Some(80)).unwrap();

        assert_eq!(first.pixels, second.pixels);
        assert_eq!(second.diagnostics().cache_hits, 1);
        assert_eq!(second.diagnostics().cache_misses, 0);
        assert!(!second.diagnostics().cache_bypassed);
        assert!(engine.renderer.take_allocations().is_empty());
    }

    #[test]
    fn render_scale_is_part_of_the_cache_contract() {
        let engine = Engine::with_memory_budget(16 * 1024 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(320, 200).unwrap();
        let adjusted = graph.exposure(source, 0.4).unwrap();
        let output = graph.output(adjusted, ColorSpace::Srgb).unwrap();

        engine.render(&graph, output, Some(80)).unwrap();
        let other_scale = engine.render(&graph, output, Some(40)).unwrap();
        assert_eq!(other_scale.diagnostics().cache_hits, 0);
        assert_eq!(other_scale.diagnostics().cache_misses, 3);

        let repeated = engine.render(&graph, output, Some(80)).unwrap();
        assert_eq!(repeated.diagnostics().cache_hits, 1);
        assert_eq!(repeated.diagnostics().cache_misses, 0);
    }

    #[test]
    fn decoded_source_cache_is_shared_across_render_scales() {
        let engine = Engine::with_memory_budget(16 * 1024 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(solid_image(160, 120, [0.2, 0.3, 0.4]));
        let output = graph.output(source, ColorSpace::Srgb).unwrap();

        engine.renderer.take_allocations();
        let preview = engine.render(&graph, output, Some(80)).unwrap();
        assert_eq!(preview.diagnostics().cache_hits, 0);
        assert_eq!(preview.diagnostics().cache_misses, 3);
        let cache = engine.renderer.cache.lock().unwrap();
        let source_entries = cache
            .entries
            .values()
            .filter(|entry| matches!(&entry.resource, CachedResource::Source(_)))
            .count();
        let source_hash = graph.node_hash(source).unwrap();
        let source_key = cache_key(
            CacheKind::Source,
            &source_hash,
            None,
            super::SHADER_MANIFEST,
            TilingContract {
                mode: ExecutionMode::FullFrame,
                tile_width: 160,
                tile_height: 120,
                canvas: (160, 120),
                region: PixelRegion::full(160, 120),
            },
        );
        let expected_source_present = cache.entries.contains_key(&source_key);
        let first_used = cache.used_bytes;
        let first_entries = cache.entries.len();
        drop(cache);
        assert_eq!(source_entries, 1);
        assert!(expected_source_present, "{source_key}");
        assert_eq!(first_used, 403_200, "{first_entries} entries");
        assert_eq!(first_entries, 3);

        engine.renderer.take_allocations();
        let smaller = engine.render(&graph, output, Some(40)).unwrap();
        assert_eq!(
            smaller.diagnostics().cache_hits,
            1,
            "{:?}",
            smaller.diagnostics()
        );
        assert_eq!(smaller.diagnostics().cache_misses, 2);
        let allocations = engine.renderer.take_allocations();
        assert!(
            allocations
                .iter()
                .all(|allocation| allocation.label != "decoded source"),
            "{allocations:?}"
        );

        engine.renderer.take_allocations();
        let native = engine.render(&graph, output, None).unwrap();
        assert_eq!(native.diagnostics().cache_hits, 1);
        assert_eq!(native.diagnostics().cache_misses, 1);
        let allocations = engine.renderer.take_allocations();
        assert!(
            allocations
                .iter()
                .all(|allocation| allocation.label == "encoded output"),
            "{allocations:?}"
        );

        let cache = engine.renderer.cache.lock().unwrap();
        let source_entries = cache
            .entries
            .values()
            .filter(|entry| matches!(&entry.resource, CachedResource::Source(_)))
            .count();
        let native_image_entries = cache
            .entries
            .values()
            .filter(|entry| {
                matches!(
                    &entry.resource,
                    CachedResource::Image(image)
                        if image.width == 160 && image.height == 120
                )
            })
            .count();
        assert_eq!(source_entries, 1);
        assert_eq!(native_image_entries, 0);
    }

    fn cached_test_image(engine: &Engine, width: u32, height: u32) -> CachedResource {
        let texture = engine
            .renderer
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("cache test texture"),
                size: extent(width, height),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
        CachedResource::Image(GpuImage {
            texture,
            width,
            height,
            origin: [0, 0],
            canvas: (width, height),
        })
    }

    #[test]
    fn pinned_cache_entries_survive_lru_eviction_until_unpinned() {
        let engine = Engine::new().unwrap();
        let mut cache = RenderCache::new(8);
        let first = cached_test_image(&engine, 1, 1);
        let second = cached_test_image(&engine, 1, 1);

        assert_eq!(cache.insert("first".to_string(), first, 6), (0, true));
        assert_eq!(cache.insert("second".to_string(), second, 6), (0, false));
        assert_eq!(cache.used_bytes, 6);
        assert!(cache.entries.contains_key("first"));
        assert!(!cache.entries.contains_key("second"));

        cache.unpin("first");
        assert_eq!(
            cache.insert("second".to_string(), cached_test_image(&engine, 1, 1), 6),
            (1, true)
        );
        assert_eq!(cache.used_bytes, 6);
        assert!(!cache.entries.contains_key("first"));
        assert!(cache.entries.contains_key("second"));
    }

    #[test]
    fn inserting_a_pinned_key_does_not_replace_or_transfer_the_pin() {
        let engine = Engine::new().unwrap();
        let mut cache = RenderCache::new(8);
        assert_eq!(
            cache.insert("source".to_string(), cached_test_image(&engine, 1, 1), 6),
            (0, true)
        );
        assert_eq!(
            cache.insert("source".to_string(), cached_test_image(&engine, 1, 1), 6),
            (0, false)
        );
        assert_eq!(cache.entries["source"].pins, 1);
        assert_eq!(cache.used_bytes, 6);
    }

    #[test]
    fn failed_insertion_does_not_evict_entries() {
        let engine = Engine::new().unwrap();
        let mut cache = RenderCache::new(10);

        assert_eq!(
            cache.insert("pinned".to_string(), cached_test_image(&engine, 1, 1), 6),
            (0, true)
        );
        assert_eq!(
            cache.insert("stale".to_string(), cached_test_image(&engine, 1, 1), 1),
            (0, true)
        );
        cache.unpin("stale");

        assert_eq!(
            cache.insert("new".to_string(), cached_test_image(&engine, 1, 1), 5),
            (0, false)
        );
        assert_eq!(cache.used_bytes, 7);
        assert!(cache.entries.contains_key("pinned"));
        assert!(cache.entries.contains_key("stale"));
        assert!(!cache.entries.contains_key("new"));
    }

    #[test]
    fn render_context_unpins_all_entries_when_the_render_finishes() {
        let engine = Engine::with_memory_budget(1024 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(512, 512).unwrap();
        let output = graph.output(source, ColorSpace::Srgb).unwrap();
        engine.render(&graph, output, None).unwrap();

        let cache = engine.renderer.cache.lock().unwrap();
        assert!(!cache.entries.is_empty());
        assert!(cache.entries.values().all(|entry| entry.pins == 0));
    }

    #[test]
    fn encoded_output_replacement_reports_an_eviction() {
        let engine = Engine::with_memory_budget(1024 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(512, 512).unwrap();
        let srgb = graph.output(source, ColorSpace::Srgb).unwrap();
        let p3 = graph.output(source, ColorSpace::DisplayP3).unwrap();

        let first = engine.render(&graph, srgb, None).unwrap();
        let second = engine.render(&graph, p3, None).unwrap();
        assert_eq!(first.diagnostics().cache_used_bytes, 1024 * 1024);
        assert!(second.diagnostics().cache_evictions > 0);
        assert_eq!(second.diagnostics().cache_used_bytes, 1024 * 1024);
    }

    #[test]
    fn cache_budget_evicts_lru_entries_without_changing_output() {
        let budget = 100_000;
        let engine = Engine::with_memory_budget(budget).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(64, 48).unwrap();
        let first_branch = graph.exposure(source, 0.25).unwrap();
        let second_branch = graph.exposure(source, 0.9).unwrap();
        let first_output = graph.output(first_branch, ColorSpace::Srgb).unwrap();
        let second_output = graph.output(second_branch, ColorSpace::Srgb).unwrap();

        let first = engine.render(&graph, first_output, None).unwrap();
        let second = engine.render(&graph, second_output, None).unwrap();
        assert!(second.diagnostics().cache_evictions > 0);
        assert!(second.diagnostics().cache_used_bytes <= budget);
        assert!(engine.cache_used_bytes() <= budget);

        let first_bypassed = engine
            .render_with_cache(&graph, first_output, None, false)
            .unwrap();
        let second_bypassed = engine
            .render_with_cache(&graph, second_output, None, false)
            .unwrap();
        assert!(first_bypassed.diagnostics().cache_bypassed);
        assert_eq!(first_bypassed.diagnostics().cache_hits, 0);
        assert_eq!(first_bypassed.diagnostics().cache_misses, 0);
        assert_eq!(first.pixels, first_bypassed.pixels);
        assert_eq!(second.pixels, second_bypassed.pixels);
    }

    #[test]
    fn tiled_render_cache_stays_bounded_and_reuses_encoded_tiles() {
        let mut engine = Engine::new().unwrap();
        engine.renderer.capabilities.max_texture_dimension_2d = 128;
        let budget = engine.memory_budget_bytes();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(320, 200).unwrap();
        let adjusted = graph.exposure(source, 0.4).unwrap();
        let output = graph.output(adjusted, ColorSpace::Srgb).unwrap();

        engine.renderer.take_allocations();
        let first = engine.render(&graph, output, None).unwrap();
        assert_eq!(first.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert!(first.diagnostics().cache_used_bytes <= budget);
        assert!(engine.cache_used_bytes() <= budget);

        engine.renderer.take_allocations();
        let second = engine.render(&graph, output, None).unwrap();
        let allocations = engine.renderer.take_allocations();
        assert_eq!(second.pixels, first.pixels);
        assert!(second.diagnostics().cache_hits > 0);
        assert!(
            second.diagnostics().cache_misses < first.diagnostics().cache_misses,
            "{:?}",
            second.diagnostics()
        );
        assert!(second.diagnostics().cache_used_bytes <= budget);
        assert!(allocations.is_empty(), "{allocations:?}");
    }

    #[test]
    fn cache_eviction_prefers_the_least_recently_used_entry() {
        let engine = Engine::new().unwrap();
        let mut cache = RenderCache::new(12);

        assert_eq!(
            cache.insert("first".to_string(), cached_test_image(&engine, 1, 1), 6),
            (0, true)
        );
        cache.unpin("first");
        assert_eq!(
            cache.insert("second".to_string(), cached_test_image(&engine, 1, 1), 6),
            (0, true)
        );
        cache.unpin("second");

        assert!(cache.lookup("first", CacheKind::Image).unwrap().is_some());
        cache.unpin("first");
        assert_eq!(
            cache.insert("third".to_string(), cached_test_image(&engine, 1, 1), 6),
            (1, true)
        );

        assert!(cache.entries.contains_key("first"));
        assert!(!cache.entries.contains_key("second"));
        assert!(cache.entries.contains_key("third"));
    }

    #[test]
    fn identity_mask_blur_does_not_duplicate_cache_accounting() {
        let mut direct_graph = Graph::new();
        let direct_source = direct_graph.synthetic_pattern(64, 48).unwrap();
        let direct_mask = direct_graph
            .radial_mask(
                direct_source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.3,
                    radius_y: 0.3,
                    feather: 0.1,
                },
            )
            .unwrap();
        let direct_adjusted = direct_graph.exposure(direct_source, 0.5).unwrap();
        let direct_blend = direct_graph
            .blend(direct_source, direct_adjusted, direct_mask)
            .unwrap();
        let direct_output = direct_graph.output(direct_blend, ColorSpace::Srgb).unwrap();

        let mut blurred_graph = Graph::new();
        let blurred_source = blurred_graph.synthetic_pattern(64, 48).unwrap();
        let blurred_mask = blurred_graph
            .radial_mask(
                blurred_source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.3,
                    radius_y: 0.3,
                    feather: 0.1,
                },
            )
            .unwrap();
        let identity_blur = blurred_graph
            .blur_mask(blurred_mask, MaskBlurSettings { sigma: 0.0 })
            .unwrap();
        let blurred_adjusted = blurred_graph.exposure(blurred_source, 0.5).unwrap();
        let blurred_blend = blurred_graph
            .blend(blurred_source, blurred_adjusted, identity_blur)
            .unwrap();
        let blurred_output = blurred_graph
            .output(blurred_blend, ColorSpace::Srgb)
            .unwrap();

        let direct_engine = Engine::new().unwrap();
        let blurred_engine = Engine::new().unwrap();
        let direct = direct_engine
            .render(&direct_graph, direct_output, None)
            .unwrap();
        let blurred = blurred_engine
            .render(&blurred_graph, blurred_output, None)
            .unwrap();

        assert_eq!(direct.pixels, blurred.pixels);
        assert_eq!(
            direct_engine.cache_used_bytes(),
            blurred_engine.cache_used_bytes()
        );
    }

    fn frame_with_pixels(width: u32, height: u32, pixels: Vec<u8>) -> Frame {
        Frame {
            width,
            height,
            color_space: ColorSpace::Srgb,
            pixels,
            render_time_ms: 0.0,
            diagnostics: RenderDiagnostics {
                definition_width: width,
                definition_height: height,
                execution_width: width,
                execution_height: height,
                resampling_policy: ResamplingPolicy::None,
                cache_hits: 0,
                cache_misses: 0,
                cache_evictions: 0,
                cache_used_bytes: 0,
                cache_budget_bytes: 0,
                cache_bypassed: false,
                execution_mode: ExecutionMode::FullFrame,
                tile_width: width,
                tile_height: height,
            },
        }
    }

    #[test]
    fn frame_stats_report_output_ranges_clipping_and_luminance() {
        let frame = frame_with_pixels(
            2,
            2,
            vec![
                0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 255, 128, 128, 128, 255,
            ],
        );
        let stats = frame.stats();

        assert_eq!(stats.channel_min, [0, 0, 0]);
        assert_eq!(stats.channel_max, [255, 255, 255]);
        assert!((stats.low_clipping_percent - 41.666_67).abs() < 1.0e-4);
        assert!((stats.high_clipping_percent - 33.333_33).abs() < 1.0e-4);
        assert!((0.35..0.365).contains(&stats.mean_luminance));
    }

    #[test]
    fn diagnostic_rgb_view_downsample_preserves_aspect_and_channels() {
        let mut pixels = Vec::new();
        for _ in 0..2 {
            for x in 0..4 {
                pixels.extend_from_slice(if x < 2 {
                    &[255, 0, 0, 255]
                } else {
                    &[0, 255, 0, 255]
                });
            }
        }
        let frame = frame_with_pixels(4, 2, pixels);
        let view = frame.to_rgb8(Some(2)).unwrap();

        assert_eq!((view.width(), view.height()), (2, 1));
        assert_eq!(view.pixels(), &[255, 0, 0, 0, 255, 0]);
        assert!(frame.to_rgb8(Some(0)).is_err());
    }

    fn render_selective_color(
        engine: &Engine,
        hue: f32,
        hue_range: f32,
        feather: f32,
        hue_shift: f32,
        saturation_shift: f32,
        lightness_shift: f32,
    ) -> Frame {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let selective = graph
            .selective_color(
                source,
                SelectiveColorSettings {
                    hue,
                    hue_range,
                    feather,
                    hue_shift,
                    saturation_shift,
                    lightness_shift,
                },
            )
            .unwrap();
        let output = graph.output(selective, ColorSpace::Srgb).unwrap();
        engine.render(&graph, output, None).unwrap()
    }

    fn render_black_white_point(engine: &Engine, black_point: f32, white_point: f32) -> Frame {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let leveled = graph
            .black_white_point(
                source,
                BlackWhitePointSettings {
                    black_point,
                    white_point,
                },
            )
            .unwrap();
        let output = graph.output(leveled, ColorSpace::Srgb).unwrap();
        engine.render(&graph, output, None).unwrap()
    }

    fn render_three_way_grade(engine: &Engine, settings: ThreeWayGradeSettings) -> Frame {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let graded = graph.three_way_grade(source, settings).unwrap();
        let output = graph.output(graded, ColorSpace::Srgb).unwrap();
        engine.render(&graph, output, None).unwrap()
    }

    fn analyze_tone_pixel(
        engine: &Engine,
        rgb: [f32; 3],
        alpha: f32,
        zone: ToneZone,
        amount: f32,
    ) -> crate::PatchStatistics {
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(test_image(1, 1, move |_, _| {
            [rgb[0], rgb[1], rgb[2], alpha]
        }));
        let adjusted = graph.tone_zone(source, zone, amount).unwrap();
        let options = AnalysisOptions {
            patches: vec![AnalysisPatch {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
            }],
            ..AnalysisOptions::default()
        };
        engine
            .analyze_image(&graph, adjusted, &options, None)
            .unwrap()
            .patches
            .remove(0)
    }

    fn tone_zone_center_luminance(zone: ToneZone) -> f32 {
        let center_ev: f32 = match zone {
            ToneZone::Blacks => -3.0,
            ToneZone::Shadows => -1.0,
            ToneZone::Highlights => 1.0,
            ToneZone::Whites => 3.0,
        };
        0.18 * center_ev.exp2()
    }

    fn analyze_working_pixel(
        engine: &Engine,
        rgb: [f32; 3],
        alpha: f32,
        adjust: impl FnOnce(&mut Graph, crate::NodeId) -> crate::NodeId,
    ) -> crate::PatchStatistics {
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(test_image(1, 1, move |_, _| {
            [rgb[0], rgb[1], rgb[2], alpha]
        }));
        let adjusted = adjust(&mut graph, source);
        let options = AnalysisOptions {
            patches: vec![AnalysisPatch {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
            }],
            ..AnalysisOptions::default()
        };
        engine
            .analyze_image(&graph, adjusted, &options, None)
            .unwrap()
            .patches
            .remove(0)
    }

    fn render_black_white_working_pixel(
        engine: &Engine,
        rgb: [f32; 3],
        alpha: f32,
        weights: [f32; 3],
    ) -> [f32; 4] {
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(test_image(1, 1, move |_, _| {
            [rgb[0], rgb[1], rgb[2], alpha]
        }));
        let mixed = graph
            .black_white_mix(source, BlackWhiteMixSettings { weights })
            .unwrap();
        let plan = RenderPlan::new(
            &graph,
            mixed,
            None,
            engine.capabilities(),
            engine.memory_budget_bytes(),
        )
        .unwrap();
        let region = plan.regions()[0];
        let mut context = RenderContext::new(
            &graph,
            mixed,
            plan.execution,
            region,
            plan.schedule,
            &engine.renderer.cache,
            false,
        )
        .unwrap();
        let image = engine
            .renderer
            .evaluate_image(&mut context, mixed, region)
            .unwrap();
        read_working_pixel(engine, &image)
    }

    fn read_working_pixel(engine: &Engine, image: &GpuImage) -> [f32; 4] {
        let padded_bytes_per_row = 256_u32;
        let buffer_size = u64::from(padded_bytes_per_row) * u64::from(image.height);
        let readback = engine
            .renderer
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("working pixel readback"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            engine
                .renderer
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("working pixel readback"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &image.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(image.height),
                },
            },
            extent(image.width, image.height),
        );
        let submission = engine.renderer.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        engine
            .renderer
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .unwrap();
        receiver.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        let pixel: [f32; 4] = bytemuck::pod_read_unaligned(&mapped[..16]);
        drop(mapped);
        readback.unmap();
        pixel
    }

    #[test]
    fn tone_zones_scale_luminance_at_their_zones_and_preserve_neutrality() {
        let engine = Engine::new().unwrap();
        for zone in [
            ToneZone::Blacks,
            ToneZone::Shadows,
            ToneZone::Highlights,
            ToneZone::Whites,
        ] {
            let luminance = tone_zone_center_luminance(zone);
            let raised = analyze_tone_pixel(&engine, [luminance; 3], 0.37, zone, 0.5);
            for channel in raised.rgb_mean {
                assert!(
                    (channel - f64::from(luminance * 2.0)).abs() < 2.0e-5,
                    "{zone:?}: {channel} != {}",
                    luminance * 2.0
                );
            }
            assert!((raised.luminance_mean - f64::from(luminance * 2.0)).abs() < 2.0e-5);
        }

        let base = [0.2, 0.1, 0.05];
        let base_luminance = 0.2627 * base[0] + 0.677998 * base[1] + 0.059302 * base[2];
        let target_luminance = tone_zone_center_luminance(ToneZone::Shadows);
        let colored: [f32; 3] = base.map(|channel| channel * target_luminance / base_luminance);
        let adjusted = analyze_tone_pixel(&engine, colored, 0.37, ToneZone::Shadows, 0.5);
        for (actual, source) in adjusted.rgb_mean.into_iter().zip(colored) {
            assert!((actual - f64::from(source * 2.0)).abs() < 2.0e-5);
        }
    }

    #[test]
    fn pointwise_nodes_match_cpu_references() {
        let engine = Engine::new().unwrap();
        let samples = [
            [0.05, 0.08, 0.12],
            [0.18, 0.35, 0.71],
            [-0.2, 0.1, 0.4],
            [0.8, 1.5, -0.25],
        ];
        let alpha = 0.37;
        let tolerance = 2.0e-5;

        for rgb in samples {
            let expected = crate::references::exposure(rgb, 0.4);
            let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                graph.exposure(source, 0.4).unwrap()
            });
            assert_rgb_close(&actual.rgb_mean, expected, tolerance, "exposure", rgb);

            let expected = crate::references::white_balance(rgb, 5200.0, 8.0);
            let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                graph.white_balance(source, 5200.0, 8.0).unwrap()
            });
            assert_rgb_close(&actual.rgb_mean, expected, tolerance, "white balance", rgb);

            let expected = crate::references::saturation(rgb, 0.8);
            let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                graph.saturation(source, 0.8).unwrap()
            });
            assert_rgb_close(&actual.rgb_mean, expected, tolerance, "saturation", rgb);

            let expected = crate::references::contrast(rgb, 0.25);
            let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                graph.contrast(source, 0.25).unwrap()
            });
            assert_rgb_close(&actual.rgb_mean, expected, tolerance, "contrast", rgb);

            let points = vec![(-1.0, -0.6), (0.0, 0.0), (1.0, 1.1)];
            let expected = crate::references::log_tone_curve(rgb, &points);
            let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                graph.log_tone_curve(source, points.clone()).unwrap()
            });
            assert_rgb_close(&actual.rgb_mean, expected, tolerance, "log tone curve", rgb);

            let expected = crate::references::black_white_point(rgb, 0.02, 0.95);
            let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                graph
                    .black_white_point(
                        source,
                        BlackWhitePointSettings {
                            black_point: 0.02,
                            white_point: 0.95,
                        },
                    )
                    .unwrap()
            });
            assert_rgb_close(
                &actual.rgb_mean,
                expected,
                tolerance,
                "black/white point",
                rgb,
            );

            for zone in [
                ToneZone::Blacks,
                ToneZone::Shadows,
                ToneZone::Highlights,
                ToneZone::Whites,
            ] {
                let expected = crate::references::tone_zone(rgb, 0.5, zone);
                let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                    graph.tone_zone(source, zone, 0.5).unwrap()
                });
                assert_rgb_close(&actual.rgb_mean, expected, tolerance, "tone zone", rgb);
            }

            let weights = [0.2, 0.65, 0.15];
            let expected = crate::references::black_white_mix(rgb, weights);
            let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                graph
                    .black_white_mix(source, BlackWhiteMixSettings { weights })
                    .unwrap()
            });
            assert_rgb_close(
                &actual.rgb_mean,
                expected,
                tolerance,
                "black/white mix",
                rgb,
            );

            let expected = crate::references::exposure_then_contrast(rgb, 0.4, 0.25);
            let actual = analyze_working_pixel(&engine, rgb, alpha, |graph, source| {
                let exposed = graph.exposure(source, 0.4).unwrap();
                graph.contrast(exposed, 0.25).unwrap()
            });
            assert_rgb_close(
                &actual.rgb_mean,
                expected,
                tolerance,
                "exposure -> contrast",
                rgb,
            );
        }
    }

    fn assert_rgb_close(
        actual: &[f64],
        expected: [f32; 3],
        tolerance: f64,
        label: &str,
        input: [f32; 3],
    ) {
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - f64::from(expected)).abs() < tolerance,
                "{label} {input:?} channel {index}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn tone_zones_preserve_negative_inputs_and_unclamped_highlights() {
        let engine = Engine::new().unwrap();
        let negative = [-0.2, -0.1, -0.05];
        let unchanged = analyze_tone_pixel(&engine, negative, 0.2, ToneZone::Blacks, 1.0);
        for (actual, expected) in unchanged.rgb_mean.into_iter().zip(negative) {
            assert!((actual - f64::from(expected)).abs() < 1.0e-6);
        }

        let highlight = tone_zone_center_luminance(ToneZone::Whites);
        let adjusted = analyze_tone_pixel(&engine, [highlight; 3], 0.2, ToneZone::Whites, 0.5);
        assert!(adjusted.rgb_mean.iter().all(|channel| *channel > 1.0));
        assert!((adjusted.rgb_mean[0] - f64::from(highlight * 2.0)).abs() < 2.0e-5);

        let edge_luminance = tone_zone_center_luminance(ToneZone::Shadows) * 4.0;
        let at_edge = analyze_tone_pixel(&engine, [edge_luminance; 3], 1.0, ToneZone::Shadows, 1.0);
        assert!((at_edge.rgb_mean[0] - f64::from(edge_luminance)).abs() < 1.0e-6);
    }

    #[test]
    fn tone_zone_identity_alpha_and_serialization_are_stable() {
        let engine = Engine::new().unwrap();
        let mut base_graph = Graph::new();
        let source = base_graph.synthetic_pattern(160, 100).unwrap();
        let base_output = base_graph.output(source, ColorSpace::Srgb).unwrap();
        let base = engine.render(&base_graph, base_output, None).unwrap();

        let mut identity_graph = Graph::new();
        let source = identity_graph.synthetic_pattern(160, 100).unwrap();
        let mut image = identity_graph.shadows(source, 0.0).unwrap();
        image = identity_graph.highlights(image, 0.0).unwrap();
        image = identity_graph.whites(image, -0.0).unwrap();
        image = identity_graph.blacks(image, 0.0).unwrap();
        let output = identity_graph.output(image, ColorSpace::Srgb).unwrap();
        let identity = engine.render(&identity_graph, output, None).unwrap();
        assert_eq!(identity.pixels, base.pixels);

        let json = identity_graph.canonical_bytes().unwrap();
        let loaded = Graph::from_json(&json, &[], &[]).unwrap();
        assert_eq!(loaded.canonical_bytes().unwrap(), json);

        let mut alpha_graph = Graph::new();
        let source = alpha_graph.decoded_for_test(test_image(8, 8, |x, _| {
            [0.08 + x as f32 * 0.01, 0.08, 0.06, 0.37]
        }));
        let adjusted = alpha_graph.shadows(source, 0.75).unwrap();
        let output = alpha_graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let frame = engine.render(&alpha_graph, output, None).unwrap();
        let neutral_output = alpha_graph.output(source, ColorSpace::Srgb).unwrap();
        let neutral_alpha = engine.render(&alpha_graph, neutral_output, None).unwrap();
        assert!(
            frame
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 94)
        );
        assert!(
            neutral_alpha
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 94)
        );
        assert_ne!(pixel(&frame, 0, 0), pixel(&neutral_alpha, 0, 0));
    }

    #[test]
    fn tone_zone_amount_validation_rejects_nonfinite_and_out_of_range_values() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(8, 8).unwrap();
        for amount in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.01, -1.01] {
            assert!(graph.shadows(source, amount).is_err(), "{amount}");
        }
        for amount in [-1.0, -0.0, 0.0, 1.0] {
            assert!(graph.highlights(source, amount).is_ok(), "{amount}");
        }
    }

    #[test]
    fn tone_zone_cache_invalidation_and_tiling_match_full_frame() {
        let engine = Engine::new().unwrap();
        let tiled_engine = Engine::with_memory_budget(512 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(320, 200).unwrap();
        let first_leaf = graph.shadows(source, 0.25).unwrap();
        let second_leaf = graph.shadows(source, 0.75).unwrap();
        let first_output = graph.output(first_leaf, ColorSpace::Srgb).unwrap();
        let second_output = graph.output(second_leaf, ColorSpace::Srgb).unwrap();

        let first = engine.render(&graph, first_output, None).unwrap();
        let changed = engine.render(&graph, second_output, None).unwrap();
        assert!(changed.diagnostics().cache_hits >= 1);
        assert_ne!(first.pixels, changed.pixels);
        assert_ne!(
            graph.node_hash(first_leaf).unwrap(),
            graph.node_hash(second_leaf).unwrap()
        );

        let mut chained_graph = Graph::new();
        let source = chained_graph.synthetic_pattern(320, 200).unwrap();
        let mut image = chained_graph.blacks(source, -0.4).unwrap();
        image = chained_graph.shadows(image, 0.5).unwrap();
        image = chained_graph.highlights(image, -0.3).unwrap();
        image = chained_graph.whites(image, 0.2).unwrap();
        let output = chained_graph.output(image, ColorSpace::Srgb).unwrap();
        let full = engine.render(&chained_graph, output, None).unwrap();
        let tiled = tiled_engine.render(&chained_graph, output, None).unwrap();
        assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert_eq!(tiled.pixels, full.pixels);
    }

    fn wave2_rgb_curves() -> RgbCurveSettings {
        RgbCurveSettings {
            red: vec![(0.0, 0.0), (0.25, 0.1), (1.0, 1.2)],
            green: vec![(0.0, 0.0), (1.0, 1.0)],
            blue: vec![(0.0, 0.2), (0.5, 0.4), (1.0, 0.8)],
        }
    }

    #[test]
    fn rgb_curve_matches_cpu_reference_and_channel_extrapolation() {
        let engine = Engine::new().unwrap();
        let settings = wave2_rgb_curves();
        for rgb in [
            [-0.5, 0.2, 1.5],
            [0.0, 0.5, 1.0],
            [0.25, 0.18, 0.5],
            [0.7, 1.5, -0.25],
        ] {
            let actual = analyze_working_pixel(&engine, rgb, 0.37, |graph, source| {
                graph.rgb_curve(source, settings.clone()).unwrap()
            });
            let expected = [
                crate::references::rgb_curve(&settings.red, rgb[0]),
                crate::references::rgb_curve(&settings.green, rgb[1]),
                crate::references::rgb_curve(&settings.blue, rgb[2]),
            ];
            for (actual, expected) in actual.rgb_mean.into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 2.0e-5,
                    "rgb curve {rgb:?}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn rgb_curve_validation_identity_alpha_and_serialization_are_stable() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(8, 8).unwrap();
        for red in [
            vec![(0.0, 0.0)],
            vec![(0.0, 0.0); 33],
            vec![(-0.1, 0.0), (1.0, 1.0)],
            vec![(0.0, 0.0), (1.1, 1.0)],
            vec![(0.0, f32::NAN), (1.0, 1.0)],
            vec![(0.5, 0.5), (0.5, 0.6)],
        ] {
            assert!(
                graph
                    .rgb_curve(
                        source,
                        RgbCurveSettings {
                            red,
                            green: vec![(0.0, 0.0), (1.0, 1.0)],
                            blue: vec![(0.0, 0.0), (1.0, 1.0)],
                        },
                    )
                    .is_err()
            );
        }
        let max_points = (0..MAX_RGB_CURVE_POINTS)
            .map(|index| {
                let value = index as f32 / (MAX_RGB_CURVE_POINTS - 1) as f32;
                (value, value)
            })
            .collect();
        assert!(
            graph
                .rgb_curve(
                    source,
                    RgbCurveSettings {
                        red: max_points,
                        green: vec![(0.0, 0.0), (1.0, 1.0)],
                        blue: vec![(0.0, 0.0), (1.0, 1.0)],
                    },
                )
                .is_ok()
        );

        let engine = Engine::new().unwrap();
        let mut base_graph = Graph::new();
        let base_source = base_graph.synthetic_pattern(160, 100).unwrap();
        let base_output = base_graph.output(base_source, ColorSpace::Srgb).unwrap();
        let base = engine.render(&base_graph, base_output, None).unwrap();

        let mut identity_graph = Graph::new();
        let identity_source = identity_graph.synthetic_pattern(160, 100).unwrap();
        let identity_node = identity_graph
            .rgb_curve(identity_source, RgbCurveSettings::identity())
            .unwrap();
        let identity_output = identity_graph
            .output(identity_node, ColorSpace::Srgb)
            .unwrap();
        let identity = engine
            .render(&identity_graph, identity_output, None)
            .unwrap();
        assert_eq!(identity.pixels, base.pixels);

        let json = identity_graph.canonical_bytes().unwrap();
        let loaded = Graph::from_json(&json, &[], &[]).unwrap();
        assert_eq!(loaded.canonical_bytes().unwrap(), json);

        let mut alpha_graph = Graph::new();
        let alpha_source = alpha_graph.decoded_for_test(test_image(8, 8, |x, _| {
            [0.08 + x as f32 * 0.01, 0.08, 0.06, 0.37]
        }));
        let adjusted = alpha_graph
            .rgb_curve(alpha_source, wave2_rgb_curves())
            .unwrap();
        let output = alpha_graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let frame = engine.render(&alpha_graph, output, None).unwrap();
        assert!(
            frame
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 94)
        );
    }

    #[test]
    fn oklch_adjust_matches_reference_for_neutral_negative_and_hdr_pixels() {
        let engine = Engine::new().unwrap();
        let settings = OklchAdjustSettings {
            hue_shift: -37.0,
            chroma_scale: 1.35,
            lightness_offset: 0.04,
        };
        for rgb in [
            [0.3, 0.12, 0.05],
            [0.18, 0.18, 0.18],
            [-0.2, -0.1, -0.05],
            [2.0, 1.5, 1.2],
            [0.0, 0.0, 0.0],
        ] {
            let actual = analyze_working_pixel(&engine, rgb, 0.37, |graph, source| {
                graph.oklch_adjust(source, settings).unwrap()
            });
            let expected = crate::references::oklch_adjust(rgb, settings);
            for (actual, expected) in actual.rgb_mean.into_iter().zip(expected) {
                assert!(
                    (actual - f64::from(expected)).abs() < 3.0e-5,
                    "oklch {rgb:?}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn hue_bands_match_center_midpoint_wrap_and_zero_chroma_rules() {
        let engine = Engine::new().unwrap();
        let base_bands = [HueBandSettings::identity(); HUE_BAND_COUNT];

        let mut center_bands = base_bands;
        center_bands[0] = HueBandSettings {
            hue_shift: 20.0,
            chroma_scale: 1.2,
            lightness_offset: 0.03,
        };
        let center_rgb = oklab_to_rec2020_reference([0.55, 0.12, 0.0]);
        let center_actual = analyze_working_pixel(&engine, center_rgb, 0.37, |graph, source| {
            graph.hue_bands(source, center_bands).unwrap()
        });
        let center_expected = crate::references::hue_bands(center_rgb, &center_bands);
        for (actual, expected) in center_actual.rgb_mean.into_iter().zip(center_expected) {
            assert!((actual - f64::from(expected)).abs() < 3.0e-5);
        }

        let mut midpoint_bands = base_bands;
        midpoint_bands[0] = HueBandSettings {
            hue_shift: 20.0,
            chroma_scale: 0.5,
            lightness_offset: -0.1,
        };
        midpoint_bands[1] = HueBandSettings {
            hue_shift: -20.0,
            chroma_scale: 1.5,
            lightness_offset: 0.1,
        };
        let midpoint_angle = 22.5_f32.to_radians();
        let midpoint_rgb = oklab_to_rec2020_reference([
            0.5,
            0.1 * midpoint_angle.cos(),
            0.1 * midpoint_angle.sin(),
        ]);
        let midpoint_actual = analyze_working_pixel(&engine, midpoint_rgb, 1.0, |graph, source| {
            graph.hue_bands(source, midpoint_bands).unwrap()
        });
        let midpoint_expected = crate::references::hue_bands(midpoint_rgb, &midpoint_bands);
        for (actual, expected) in midpoint_actual.rgb_mean.into_iter().zip(midpoint_expected) {
            assert!((actual - f64::from(expected)).abs() < 3.0e-5);
        }

        let mut wrap_bands = base_bands;
        wrap_bands[0].hue_shift = 30.0;
        let wrap_angle = 359.5_f32.to_radians();
        let wrap_rgb =
            oklab_to_rec2020_reference([0.5, 0.1 * wrap_angle.cos(), 0.1 * wrap_angle.sin()]);
        let wrap_actual = analyze_working_pixel(&engine, wrap_rgb, 1.0, |graph, source| {
            graph.hue_bands(source, wrap_bands).unwrap()
        });
        let wrap_expected = crate::references::hue_bands(wrap_rgb, &wrap_bands);
        for (actual, expected) in wrap_actual.rgb_mean.into_iter().zip(wrap_expected) {
            assert!((actual - f64::from(expected)).abs() < 3.0e-5);
        }

        for rgb in [[-0.2, -0.1, -0.05], [2.0, 1.5, 1.2]] {
            let actual = analyze_working_pixel(&engine, rgb, 0.37, |graph, source| {
                graph.hue_bands(source, wrap_bands).unwrap()
            });
            let expected = crate::references::hue_bands(rgb, &wrap_bands);
            for (actual, expected) in actual.rgb_mean.into_iter().zip(expected) {
                assert!(
                    (actual - f64::from(expected)).abs() < 3.0e-5,
                    "hue bands {rgb:?}: {actual} != {expected}"
                );
            }
        }

        let narrow = analyze_working_pixel(&engine, [0.0, 0.0, 0.0], 0.37, |graph, source| {
            graph.hue_bands(source, center_bands).unwrap()
        });
        assert!(narrow.rgb_mean.iter().all(|value| value.abs() < 1.0e-7));
    }

    #[test]
    fn oklch_and_hue_bands_validation_identity_alpha_and_tiling_are_stable() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(8, 8).unwrap();
        for settings in [
            OklchAdjustSettings {
                hue_shift: f32::NAN,
                ..OklchAdjustSettings::identity()
            },
            OklchAdjustSettings {
                chroma_scale: 4.01,
                ..OklchAdjustSettings::identity()
            },
            OklchAdjustSettings {
                lightness_offset: -1.01,
                ..OklchAdjustSettings::identity()
            },
        ] {
            assert!(graph.oklch_adjust(source, settings).is_err());
        }
        let mut invalid_bands = [HueBandSettings::identity(); HUE_BAND_COUNT];
        invalid_bands[3].hue_shift = 181.0;
        assert!(graph.hue_bands(source, invalid_bands).is_err());
        invalid_bands[3] = HueBandSettings::identity();
        invalid_bands[4].chroma_scale = f32::INFINITY;
        assert!(graph.hue_bands(source, invalid_bands).is_err());
        invalid_bands[4] = HueBandSettings::identity();
        invalid_bands[5].lightness_offset = f32::NAN;
        assert!(graph.hue_bands(source, invalid_bands).is_err());

        let engine = Engine::new().unwrap();
        let tiled_engine = Engine::with_memory_budget(512 * 1024).unwrap();
        let mut base_graph = Graph::new();
        let base_source = base_graph.synthetic_pattern(320, 200).unwrap();
        let base_output = base_graph.output(base_source, ColorSpace::Srgb).unwrap();
        let base = engine.render(&base_graph, base_output, None).unwrap();

        let mut identity_graph = Graph::new();
        let identity_source = identity_graph.synthetic_pattern(320, 200).unwrap();
        let mut identity_node = identity_graph
            .rgb_curve(identity_source, RgbCurveSettings::identity())
            .unwrap();
        identity_node = identity_graph
            .oklch_adjust(identity_node, OklchAdjustSettings::identity())
            .unwrap();
        identity_node = identity_graph
            .hue_bands(identity_node, [HueBandSettings::identity(); HUE_BAND_COUNT])
            .unwrap();
        let identity_output = identity_graph
            .output(identity_node, ColorSpace::Srgb)
            .unwrap();
        let identity = engine
            .render(&identity_graph, identity_output, None)
            .unwrap();
        assert_eq!(identity.pixels, base.pixels);

        let json = identity_graph.canonical_bytes().unwrap();
        let loaded = Graph::from_json(&json, &[], &[]).unwrap();
        assert_eq!(loaded.canonical_bytes().unwrap(), json);

        let mut alpha_graph = Graph::new();
        let alpha_source = alpha_graph.decoded_for_test(test_image(8, 8, |x, _| {
            [0.08 + x as f32 * 0.01, 0.08, 0.06, 0.37]
        }));
        let alpha_node = alpha_graph
            .rgb_curve(alpha_source, wave2_rgb_curves())
            .unwrap();
        let alpha_node = alpha_graph
            .hue_bands(
                alpha_node,
                std::array::from_fn(|index| HueBandSettings {
                    hue_shift: index as f32 - 3.0,
                    chroma_scale: 1.0 + index as f32 * 0.02,
                    lightness_offset: 0.0,
                }),
            )
            .unwrap();
        let alpha_node = alpha_graph
            .oklch_adjust(
                alpha_node,
                OklchAdjustSettings {
                    hue_shift: 8.0,
                    chroma_scale: 1.05,
                    lightness_offset: 0.01,
                },
            )
            .unwrap();
        let alpha_output = alpha_graph.output(alpha_node, ColorSpace::Srgb).unwrap();
        let frame = engine.render(&alpha_graph, alpha_output, None).unwrap();
        assert!(
            frame
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 94)
        );

        let mut tiled_graph = Graph::new();
        let tiled_source = tiled_graph.synthetic_pattern(320, 200).unwrap();
        let mut image = tiled_graph
            .rgb_curve(tiled_source, wave2_rgb_curves())
            .unwrap();
        image = tiled_graph
            .oklch_adjust(
                image,
                OklchAdjustSettings {
                    hue_shift: 17.0,
                    chroma_scale: 0.85,
                    lightness_offset: -0.02,
                },
            )
            .unwrap();
        image = tiled_graph
            .hue_bands(
                image,
                std::array::from_fn(|index| HueBandSettings {
                    hue_shift: (index as f32 - 3.5) * 2.0,
                    chroma_scale: 1.0 + index as f32 * 0.03,
                    lightness_offset: (index as f32 - 3.5) * 0.004,
                }),
            )
            .unwrap();
        let tiled_output = tiled_graph.output(image, ColorSpace::Srgb).unwrap();
        let full = engine.render(&tiled_graph, tiled_output, None).unwrap();
        let tiled = tiled_engine
            .render(&tiled_graph, tiled_output, None)
            .unwrap();
        assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert_eq!(tiled.pixels, full.pixels);
    }

    #[test]
    fn wave2_node_parameters_invalidate_hashes_and_cached_renders() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(160, 100).unwrap();
        let curve_a = graph.rgb_curve(source, wave2_rgb_curves()).unwrap();
        let curve_b = graph
            .rgb_curve(
                source,
                RgbCurveSettings {
                    red: vec![(0.0, 0.05), (1.0, 0.95)],
                    ..wave2_rgb_curves()
                },
            )
            .unwrap();
        let oklch_a = graph
            .oklch_adjust(source, OklchAdjustSettings::identity())
            .unwrap();
        let oklch_b = graph
            .oklch_adjust(
                source,
                OklchAdjustSettings {
                    hue_shift: 20.0,
                    ..OklchAdjustSettings::identity()
                },
            )
            .unwrap();
        let bands_a = graph
            .hue_bands(source, [HueBandSettings::identity(); HUE_BAND_COUNT])
            .unwrap();
        let mut changed_bands = [HueBandSettings::identity(); HUE_BAND_COUNT];
        changed_bands[2].chroma_scale = 1.5;
        let bands_b = graph.hue_bands(source, changed_bands).unwrap();

        for (left, right) in [(curve_a, curve_b), (oklch_a, oklch_b), (bands_a, bands_b)] {
            assert_ne!(
                graph.node_hash(left).unwrap(),
                graph.node_hash(right).unwrap()
            );
        }

        let mut first_curve = None;
        let mut second_curve = None;
        for (index, image) in [curve_a, curve_b, oklch_a, oklch_b, bands_a, bands_b]
            .into_iter()
            .enumerate()
        {
            let output = graph
                .output_named(image, ColorSpace::Srgb, &format!("wave2-{index}"))
                .unwrap();
            let frame = engine.render(&graph, output, None).unwrap();
            match index {
                0 => first_curve = Some(frame),
                1 => {
                    assert!(frame.diagnostics().cache_hits >= 1);
                    second_curve = Some(frame);
                }
                _ => {
                    assert!(frame.diagnostics().cache_hits >= 1);
                }
            }
        }
        assert_ne!(first_curve.unwrap().pixels, second_curve.unwrap().pixels);
    }

    #[test]
    fn black_white_mix_validates_and_normalizes_weights_without_overflow() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(8, 8).unwrap();
        for weights in [
            [0.0, 0.0, 0.0],
            [-0.1, 0.5, 0.6],
            [f32::NAN, 0.5, 0.5],
            [f32::INFINITY, 0.5, 0.5],
        ] {
            assert!(
                graph
                    .black_white_mix(source, BlackWhiteMixSettings { weights })
                    .is_err()
            );
        }

        let mixed = graph
            .black_white_mix(
                source,
                BlackWhiteMixSettings {
                    weights: [f32::MAX, 1.0, 0.0],
                },
            )
            .unwrap();
        let document: serde_json::Value =
            serde_json::from_slice(&graph.canonical_bytes().unwrap()).unwrap();
        let params = document["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|node| node["id"] == format!("n{mixed}"))
            .unwrap()["params"]
            .clone();
        let weights = params["weights"].as_array().unwrap();
        let sum: f64 = weights.iter().map(|weight| weight.as_f64().unwrap()).sum();
        assert!((sum - 1.0).abs() < 1.0e-7);
        assert!(weights.iter().all(|weight| weight.as_f64().unwrap() >= 0.0));

        let default_mix = graph
            .black_white_mix(source, BlackWhiteMixSettings::default())
            .unwrap();
        let changed_mix = graph
            .black_white_mix(
                source,
                BlackWhiteMixSettings {
                    weights: [0.2, 0.3, 0.5],
                },
            )
            .unwrap();
        assert_ne!(
            graph.node_hash(default_mix).unwrap(),
            graph.node_hash(changed_mix).unwrap()
        );

        let mut state = 1_u32;
        for _ in 0..32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let first = state as f32 / u32::MAX as f32 + 0.001;
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let second = state as f32 / u32::MAX as f32 + 0.001;
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let third = state as f32 / u32::MAX as f32 + 0.001;
            graph
                .black_white_mix(
                    source,
                    BlackWhiteMixSettings {
                        weights: [first, second, third],
                    },
                )
                .unwrap();
            let document = graph.canonical_bytes().unwrap();
            let loaded = Graph::from_json(&document, &[], &[]).unwrap();
            assert_eq!(loaded.canonical_bytes().unwrap(), document);
        }
    }

    #[test]
    fn black_white_mix_equalizes_rgb_and_preserves_alpha_and_extremes() {
        let engine = Engine::new().unwrap();
        let weights = [0.2, 0.5, 0.3];
        for (rgb, expected) in [
            ([0.4, 0.1, 0.7], 0.34),
            ([2.5, -0.25, 0.0], 0.375),
            ([0.25, 0.25, 0.25], 0.25),
        ] {
            let actual = analyze_working_pixel(&engine, rgb, 0.37, |graph, source| {
                graph
                    .black_white_mix(source, BlackWhiteMixSettings { weights })
                    .unwrap()
            });
            for channel in actual.rgb_mean {
                assert!((channel - expected).abs() < 2.0e-5);
            }
        }

        for (weights, expected) in [([1.0, 0.0, 0.0], 2.5), ([0.0, 1.0, 0.0], -0.25)] {
            let actual =
                analyze_working_pixel(&engine, [2.5, -0.25, 0.0], 0.37, |graph, source| {
                    graph
                        .black_white_mix(source, BlackWhiteMixSettings { weights })
                        .unwrap()
                });
            for channel in actual.rgb_mean {
                assert!((channel - expected).abs() < 1.0e-6);
            }
        }

        let mut alpha_graph = Graph::new();
        let source = alpha_graph.decoded_for_test(test_image(8, 8, |x, _| {
            [0.08 + x as f32 * 0.01, 0.08, 0.06, 0.37]
        }));
        let mixed = alpha_graph
            .black_white_mix(source, BlackWhiteMixSettings::default())
            .unwrap();
        let output = alpha_graph.output(mixed, ColorSpace::Srgb).unwrap();
        let frame = engine.render(&alpha_graph, output, None).unwrap();
        assert!(
            frame
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 94)
        );

        let mut neutral_graph = Graph::new();
        let neutral_source =
            neutral_graph.decoded_for_test(test_image(8, 8, |_, _| [0.25, 0.25, 0.25, 0.6]));
        let neutral_output = neutral_graph
            .output(neutral_source, ColorSpace::Srgb)
            .unwrap();
        let mixed = neutral_graph
            .black_white_mix(neutral_source, BlackWhiteMixSettings::default())
            .unwrap();
        let mixed_output = neutral_graph.output(mixed, ColorSpace::Srgb).unwrap();
        let neutral = engine.render(&neutral_graph, neutral_output, None).unwrap();
        let mixed = engine.render(&neutral_graph, mixed_output, None).unwrap();
        assert_eq!(neutral.pixels, mixed.pixels);
    }

    #[test]
    fn black_white_mix_passes_through_nonfinite_input_and_overflow_result() {
        let engine = Engine::new().unwrap();
        let nonfinite = render_black_white_working_pixel(
            &engine,
            [f32::NAN, 0.25, f32::INFINITY],
            0.37,
            [0.2, 0.5, 0.3],
        );
        assert!(nonfinite[0].is_nan());
        assert_eq!(nonfinite[1], 0.25);
        assert!(nonfinite[2].is_infinite());
        assert_eq!(nonfinite[3], 0.37);

        let source = engine
            .renderer
            .upload_float_tile(
                (1, 1),
                PixelRegion::new(0, 0, 1, 1),
                &[f32::MAX, f32::MAX, -0.25, 0.62],
                "overflow test source",
            )
            .unwrap();
        let overflow = engine
            .renderer
            .apply_black_white_mix(
                &source,
                BlackWhiteMixSettings {
                    weights: [1.0, 1.0, 0.0],
                },
            )
            .unwrap();
        assert_eq!(
            read_working_pixel(&engine, &overflow),
            [f32::MAX, f32::MAX, -0.25, 0.62]
        );
    }

    #[test]
    fn black_white_mix_preserves_alpha_through_upstream_grading() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(test_image(8, 8, |x, _| {
            [0.08 + x as f32 * 0.005, 0.13, 0.21, 0.8]
        }));
        let opacity = graph.opacity(source, 0.5).unwrap();
        let exposure = graph.exposure(opacity, 0.75).unwrap();
        let mixed = graph
            .black_white_mix(exposure, BlackWhiteMixSettings::default())
            .unwrap();
        let opacity_output = graph.output(opacity, ColorSpace::Srgb).unwrap();
        let mixed_output = graph.output(mixed, ColorSpace::Srgb).unwrap();

        let opacity_frame = engine.render(&graph, opacity_output, None).unwrap();
        let mixed_frame = engine.render(&graph, mixed_output, None).unwrap();
        for (opacity, mixed) in opacity_frame
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(mixed_frame.pixels.as_chunks::<4>().0)
        {
            assert_eq!(opacity[3], 102);
            assert_eq!(mixed[3], opacity[3]);
        }
    }

    #[test]
    fn b09_nodes_compose_in_any_order_with_shared_branches_and_outputs() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(320, 200).unwrap();
        let upstream = graph
            .rgb_curve(
                source,
                RgbCurveSettings {
                    red: vec![(0.0, 0.0), (0.5, 0.58), (1.0, 1.1)],
                    green: vec![(0.0, 0.0), (1.0, 1.0)],
                    blue: vec![(0.0, 0.02), (1.0, 0.92)],
                },
            )
            .unwrap();
        let shadow_branch = graph.shadows(upstream, 0.4).unwrap();
        let highlight_branch = graph.highlights(upstream, -0.3).unwrap();
        let mixed = graph
            .black_white_mix(
                shadow_branch,
                BlackWhiteMixSettings {
                    weights: [0.2, 0.6, 0.2],
                },
            )
            .unwrap();
        let color_adjusted = graph
            .oklch_adjust(
                highlight_branch,
                OklchAdjustSettings {
                    hue_shift: 12.0,
                    chroma_scale: 1.08,
                    lightness_offset: 0.01,
                },
            )
            .unwrap();
        let color = graph
            .hue_bands(
                color_adjusted,
                std::array::from_fn(|index| HueBandSettings {
                    hue_shift: index as f32 - 3.0,
                    chroma_scale: 1.0 + index as f32 * 0.01,
                    lightness_offset: 0.0,
                }),
            )
            .unwrap();
        let first = graph
            .output_named(mixed, ColorSpace::Srgb, "mixed")
            .unwrap();
        let second = graph
            .output_named(color, ColorSpace::Srgb, "color")
            .unwrap();
        let third = graph
            .output_named(color, ColorSpace::DisplayP3, "color-p3")
            .unwrap();

        let first = engine.render(&graph, first, None).unwrap();
        let second = engine.render(&graph, second, None).unwrap();
        assert!(second.diagnostics().cache_hits >= 1);
        let third = engine.render(&graph, third, None).unwrap();
        assert!(third.diagnostics().cache_hits >= 1);
        assert_ne!(first.pixels, second.pixels);

        let mut reversed = Graph::new();
        let reversed_source = reversed.synthetic_pattern(320, 200).unwrap();
        let reversed_mix = reversed
            .black_white_mix(
                reversed_source,
                BlackWhiteMixSettings {
                    weights: [0.2, 0.6, 0.2],
                },
            )
            .unwrap();
        let reversed_color = reversed
            .hue_bands(
                reversed_mix,
                [HueBandSettings {
                    hue_shift: 9.0,
                    chroma_scale: 1.08,
                    lightness_offset: 0.01,
                }; HUE_BAND_COUNT],
            )
            .unwrap();
        let reversed_output = reversed
            .output_named(reversed_color, ColorSpace::Srgb, "reversed")
            .unwrap();
        let reversed_frame = engine.render(&reversed, reversed_output, None).unwrap();
        assert_ne!(first.pixels, reversed_frame.pixels);

        let tiled_engine = Engine::with_memory_budget(512 * 1024).unwrap();
        let tiled_output = graph.output_handle("color").unwrap();
        let tiled = tiled_engine.render(&graph, tiled_output, None).unwrap();
        assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert_eq!(tiled.pixels, second.pixels);
    }

    fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
        let offset = (y as usize * frame.width as usize + x as usize) * 4;
        frame.pixels[offset..offset + 4].try_into().unwrap()
    }

    fn channel_spread(pixel: [u8; 4]) -> u8 {
        let maximum = pixel[..3].iter().copied().max().unwrap();
        let minimum = pixel[..3].iter().copied().min().unwrap();
        maximum - minimum
    }

    fn channel_sum(pixel: [u8; 4]) -> u16 {
        pixel[..3].iter().map(|value| u16::from(*value)).sum()
    }

    fn max_channel_difference(left: &Frame, right: &Frame) -> u8 {
        left.pixels
            .chunks_exact(4)
            .zip(right.pixels.chunks_exact(4))
            .flat_map(|(left, right)| {
                (0..3).map(move |channel| left[channel].abs_diff(right[channel]))
            })
            .max()
            .unwrap()
    }

    fn blend_coverage(base: &Frame, adjusted: &Frame, output: &Frame, x: u32, y: u32) -> f32 {
        let base = pixel(base, x, y);
        let adjusted = pixel(adjusted, x, y);
        let output = pixel(output, x, y);
        let channel = (0..3)
            .max_by(|&left, &right| {
                let left_available =
                    srgb_decode(adjusted[left]) < 0.999 && srgb_decode(output[left]) < 0.999;
                let right_available =
                    srgb_decode(adjusted[right]) < 0.999 && srgb_decode(output[right]) < 0.999;
                left_available.cmp(&right_available).then_with(|| {
                    (srgb_decode(adjusted[left]) - srgb_decode(base[left]))
                        .abs()
                        .total_cmp(&(srgb_decode(adjusted[right]) - srgb_decode(base[right])).abs())
                })
            })
            .unwrap();
        let base = srgb_decode(base[channel]);
        let adjusted = srgb_decode(adjusted[channel]);
        ((srgb_decode(output[channel]) - base) / (adjusted - base)).clamp(0.0, 1.0)
    }

    fn srgb_encode(value: f32) -> u8 {
        let encoded = if value <= 0.003_130_8 {
            12.92 * value
        } else {
            1.055 * value.powf(1.0 / 2.4) - 0.055
        };
        (encoded.clamp(0.0, 1.0) * 255.0).round() as u8
    }

    #[test]
    fn selective_color_isolates_hues_and_preserves_neutrals() {
        let engine = Engine::new().unwrap();
        let mut neutral_graph = Graph::new();
        let neutral_source = neutral_graph.synthetic_pattern(600, 400).unwrap();
        let neutral_output = neutral_graph
            .output(neutral_source, ColorSpace::Srgb)
            .unwrap();
        let neutral = engine.render(&neutral_graph, neutral_output, None).unwrap();
        let desaturated_red = render_selective_color(&engine, 21.6, 30.0, 10.0, 0.0, -100.0, 0.0);
        let lightened_red = render_selective_color(&engine, 21.6, 30.0, 10.0, 0.0, 0.0, 20.0);

        assert_ne!(pixel(&desaturated_red, 40, 120), pixel(&neutral, 40, 120));
        assert_eq!(pixel(&desaturated_red, 150, 120), pixel(&neutral, 150, 120));
        assert_eq!(pixel(&desaturated_red, 250, 120), pixel(&neutral, 250, 120));
        assert_eq!(pixel(&desaturated_red, 300, 40), pixel(&neutral, 300, 40));
        assert!(
            channel_spread(pixel(&desaturated_red, 40, 120))
                < channel_spread(pixel(&neutral, 40, 120))
        );
        assert!(
            channel_sum(pixel(&lightened_red, 40, 120)) > channel_sum(pixel(&neutral, 40, 120))
        );
        assert_eq!(pixel(&lightened_red, 150, 120), pixel(&neutral, 150, 120));
    }

    #[test]
    fn selective_color_hue_selection_wraps_across_zero() {
        let engine = Engine::new().unwrap();
        let mut neutral_graph = Graph::new();
        let neutral_source = neutral_graph.synthetic_pattern(600, 400).unwrap();
        let neutral_output = neutral_graph
            .output(neutral_source, ColorSpace::Srgb)
            .unwrap();
        let neutral = engine.render(&neutral_graph, neutral_output, None).unwrap();
        let shifted_red = render_selective_color(&engine, 350.0, 80.0, 10.0, 20.0, 0.0, 0.0);

        assert_ne!(pixel(&shifted_red, 40, 120), pixel(&neutral, 40, 120));
        assert_eq!(pixel(&shifted_red, 150, 120), pixel(&neutral, 150, 120));
        assert_eq!(pixel(&shifted_red, 250, 120), pixel(&neutral, 250, 120));
    }

    #[test]
    fn black_white_point_identity_and_mapping_change_tone_endpoints() {
        let engine = Engine::new().unwrap();
        let mut neutral_graph = Graph::new();
        let neutral_source = neutral_graph.synthetic_pattern(600, 400).unwrap();
        let neutral_output = neutral_graph
            .output(neutral_source, ColorSpace::Srgb)
            .unwrap();
        let neutral = engine.render(&neutral_graph, neutral_output, None).unwrap();
        let neutral_stats = neutral.stats();

        let identity = render_black_white_point(&engine, 0.0, 1.0);
        let black_clipped = render_black_white_point(&engine, 0.08, 1.0);
        let white_stretched = render_black_white_point(&engine, 0.0, 0.8);
        let black_stats = black_clipped.stats();
        let white_stats = white_stretched.stats();

        assert_eq!(identity.pixels, neutral.pixels);
        assert!(black_stats.mean_luminance < neutral_stats.mean_luminance);
        assert!(black_stats.low_clipping_percent > neutral_stats.low_clipping_percent);
        assert!(white_stats.mean_luminance > neutral_stats.mean_luminance);
        assert!(white_stats.high_clipping_percent > neutral_stats.high_clipping_percent);

        let neutral_gray = pixel(&neutral, 150, 10);
        let clipped_gray = pixel(&black_clipped, 150, 10);
        for channel in 0..3 {
            let source_linear = srgb_decode(neutral_gray[channel]);
            let expected_linear = (source_linear - 0.08) / (1.0 - 0.08);
            assert!(
                clipped_gray[channel].abs_diff(srgb_encode(expected_linear)) <= 1,
                "channel {channel}: expected {}, got {}",
                srgb_encode(expected_linear),
                clipped_gray[channel]
            );
        }
        assert_eq!(pixel(&black_clipped, 20, 10), [0, 0, 0, 255]);
    }

    #[test]
    fn three_way_grade_isolates_tonal_ranges_and_preserves_identity() {
        let engine = Engine::new().unwrap();
        let mut neutral_graph = Graph::new();
        let neutral_source = neutral_graph.synthetic_pattern(600, 400).unwrap();
        let neutral_output = neutral_graph
            .output(neutral_source, ColorSpace::Srgb)
            .unwrap();
        let neutral = engine.render(&neutral_graph, neutral_output, None).unwrap();
        let identity = render_three_way_grade(
            &engine,
            ThreeWayGradeSettings {
                shadows: ColorWheelSettings {
                    hue: 100.0,
                    strength: 0.0,
                },
                midtones: ColorWheelSettings {
                    hue: 100.0,
                    strength: 0.0,
                },
                highlights: ColorWheelSettings {
                    hue: 100.0,
                    strength: 0.0,
                },
            },
        );
        let shadow_grade = render_three_way_grade(
            &engine,
            ThreeWayGradeSettings {
                shadows: ColorWheelSettings {
                    hue: 270.0,
                    strength: 0.8,
                },
                midtones: ColorWheelSettings {
                    hue: 0.0,
                    strength: 0.0,
                },
                highlights: ColorWheelSettings {
                    hue: 0.0,
                    strength: 0.0,
                },
            },
        );
        let highlight_grade = render_three_way_grade(
            &engine,
            ThreeWayGradeSettings {
                shadows: ColorWheelSettings {
                    hue: 0.0,
                    strength: 0.0,
                },
                midtones: ColorWheelSettings {
                    hue: 0.0,
                    strength: 0.0,
                },
                highlights: ColorWheelSettings {
                    hue: 30.0,
                    strength: 0.8,
                },
            },
        );
        let midtone_grade = render_three_way_grade(
            &engine,
            ThreeWayGradeSettings {
                shadows: ColorWheelSettings {
                    hue: 0.0,
                    strength: 0.0,
                },
                midtones: ColorWheelSettings {
                    hue: 120.0,
                    strength: 0.8,
                },
                highlights: ColorWheelSettings {
                    hue: 0.0,
                    strength: 0.0,
                },
            },
        );

        assert_eq!(identity.pixels, neutral.pixels);
        assert_ne!(pixel(&shadow_grade, 60, 10), pixel(&neutral, 60, 10));
        assert!(channel_spread(pixel(&shadow_grade, 60, 10)) > 0);
        assert_eq!(pixel(&shadow_grade, 108, 10), pixel(&neutral, 108, 10));
        assert_eq!(pixel(&shadow_grade, 480, 10), pixel(&neutral, 480, 10));
        assert_eq!(pixel(&highlight_grade, 60, 10), pixel(&neutral, 60, 10));
        assert_eq!(pixel(&highlight_grade, 108, 10), pixel(&neutral, 108, 10));
        assert_ne!(pixel(&highlight_grade, 480, 10), pixel(&neutral, 480, 10));
        assert_eq!(pixel(&midtone_grade, 8, 10), pixel(&neutral, 8, 10));
        assert_ne!(pixel(&midtone_grade, 190, 10), pixel(&neutral, 190, 10));
        assert_eq!(pixel(&midtone_grade, 590, 10), pixel(&neutral, 590, 10));
    }

    #[test]
    fn luminance_range_mask_blends_only_selected_tones() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let full_mask = graph
            .luminance_range_mask(
                source,
                LuminanceRangeMaskSettings {
                    low_ev: -30.0,
                    high_ev: 30.0,
                    feather_ev: 0.0,
                },
            )
            .unwrap();
        let empty_mask = graph
            .luminance_range_mask(
                source,
                LuminanceRangeMaskSettings {
                    low_ev: 8.0,
                    high_ev: 9.0,
                    feather_ev: 0.0,
                },
            )
            .unwrap();
        let selected_mask = graph
            .luminance_range_mask(
                source,
                LuminanceRangeMaskSettings {
                    low_ev: -2.5,
                    high_ev: -0.5,
                    feather_ev: 0.25,
                },
            )
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let adjusted_output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let full_blend = graph.blend(source, adjusted, full_mask).unwrap();
        let empty_blend = graph.blend(source, adjusted, empty_mask).unwrap();
        let selected_blend = graph.blend(source, adjusted, selected_mask).unwrap();
        let full_output = graph.output(full_blend, ColorSpace::Srgb).unwrap();
        let empty_output = graph.output(empty_blend, ColorSpace::Srgb).unwrap();
        let selected_output = graph.output(selected_blend, ColorSpace::Srgb).unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let bright = engine.render(&graph, adjusted_output, None).unwrap();
        let full = engine.render(&graph, full_output, None).unwrap();
        let empty = engine.render(&graph, empty_output, None).unwrap();
        let selected = engine.render(&graph, selected_output, None).unwrap();

        assert_eq!(full.pixels, bright.pixels);
        assert_eq!(empty.pixels, neutral.pixels);
        assert_ne!(pixel(&selected, 50, 10), pixel(&neutral, 50, 10));
        assert_eq!(pixel(&selected, 300, 10), pixel(&neutral, 300, 10));
        assert_eq!(pixel(&selected, 50, 10)[3], 255);
    }

    #[test]
    fn mask_and_blend_reject_invalid_boundaries_and_dimensions() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(32, 24).unwrap();

        assert!(
            graph
                .luminance_range_mask(
                    source,
                    LuminanceRangeMaskSettings {
                        low_ev: 1.0,
                        high_ev: 1.0,
                        feather_ev: 0.0,
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .luminance_range_mask(
                    source,
                    LuminanceRangeMaskSettings {
                        low_ev: -1.0,
                        high_ev: 1.0,
                        feather_ev: -0.1,
                    },
                )
                .is_err()
        );

        let mask = graph
            .luminance_range_mask(
                source,
                LuminanceRangeMaskSettings {
                    low_ev: -4.0,
                    high_ev: 2.0,
                    feather_ev: 0.5,
                },
            )
            .unwrap();
        let mismatched = graph.synthetic_pattern(16, 12).unwrap();
        assert!(graph.blend(source, mismatched, mask).is_err());
    }

    #[test]
    fn brush_mask_rejects_invalid_points_and_parameters() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(32, 24).unwrap();
        let valid = BrushStroke {
            points: vec![[0.5, 0.5]],
            radius: 0.1,
            hardness: 0.5,
            flow: 1.0,
            erase: false,
        };

        assert!(
            graph
                .brush_mask(
                    source,
                    BrushMaskSettings {
                        strokes: vec![BrushStroke {
                            points: Vec::new(),
                            ..valid.clone()
                        }],
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .brush_mask(
                    source,
                    BrushMaskSettings {
                        strokes: vec![BrushStroke {
                            points: vec![[f32::NAN, 0.5]],
                            ..valid.clone()
                        }],
                    },
                )
                .is_err()
        );
        for radius in [0.0, 4.1] {
            assert!(
                graph
                    .brush_mask(
                        source,
                        BrushMaskSettings {
                            strokes: vec![BrushStroke {
                                radius,
                                ..valid.clone()
                            }],
                        },
                    )
                    .is_err()
            );
        }
        for hardness in [-0.1, 1.1] {
            assert!(
                graph
                    .brush_mask(
                        source,
                        BrushMaskSettings {
                            strokes: vec![BrushStroke {
                                hardness,
                                ..valid.clone()
                            }],
                        },
                    )
                    .is_err()
            );
        }
        for flow in [-0.1, 1.1] {
            assert!(
                graph
                    .brush_mask(
                        source,
                        BrushMaskSettings {
                            strokes: vec![BrushStroke {
                                flow,
                                ..valid.clone()
                            }],
                        },
                    )
                    .is_err()
            );
        }
        assert!(
            graph
                .brush_mask(
                    source,
                    BrushMaskSettings {
                        strokes: vec![valid.clone(); 257],
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .brush_mask(
                    source,
                    BrushMaskSettings {
                        strokes: vec![BrushStroke {
                            points: vec![[0.5, 0.5]; 4097],
                            ..valid
                        }],
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn mask_blur_rejects_invalid_sigma_and_preserves_dimensions() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(32, 24).unwrap();
        let mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.25,
                    radius_y: 0.25,
                    feather: 0.0,
                },
            )
            .unwrap();
        for sigma in [-0.1, 0.021, f32::NAN] {
            assert!(graph.blur_mask(mask, MaskBlurSettings { sigma }).is_err());
        }
        let blurred = graph
            .blur_mask(mask, MaskBlurSettings { sigma: 0.01 })
            .unwrap();
        assert_eq!(
            graph.mask_dimensions(blurred).unwrap(),
            graph.mask_dimensions(mask).unwrap()
        );
    }

    #[test]
    fn tiled_schedule_covers_output_without_overlap_and_adds_halo() {
        let tiles = RenderSchedule::Tiled {
            tile_width: 4,
            tile_height: 4,
        }
        .regions((10, 8));
        assert_eq!(tiles.len(), 6);
        assert_eq!(tiles[0], PixelRegion::new(0, 0, 4, 4));
        assert_eq!(tiles[1], PixelRegion::new(4, 0, 4, 4));

        let mut covered = vec![0_u8; 10 * 8];
        for tile in tiles {
            let expanded = tile.expand(2, (10, 8));
            assert_eq!(expanded.x, tile.x.saturating_sub(2));
            assert_eq!(expanded.y, tile.y.saturating_sub(2));
            assert_eq!(expanded.right(), (tile.right() + 2).min(10));
            assert_eq!(expanded.bottom(), (tile.bottom() + 2).min(8));
            for y in tile.y..tile.bottom() {
                for x in tile.x..tile.right() {
                    let index = y as usize * 10 + x as usize;
                    assert_eq!(covered[index], 0);
                    covered[index] = 1;
                }
            }
        }
        assert!(covered.into_iter().all(|value| value == 1));
    }

    #[test]
    fn geometric_masks_follow_image_geometry_and_feather() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let linear = graph
            .linear_gradient_mask(
                source,
                LinearGradientMaskSettings {
                    start_x: 0.5,
                    start_y: 0.0,
                    end_x: 0.5,
                    end_y: 1.0,
                },
            )
            .unwrap();
        let reversed = graph
            .linear_gradient_mask(
                source,
                LinearGradientMaskSettings {
                    start_x: 0.5,
                    start_y: 1.0,
                    end_x: 0.5,
                    end_y: 0.0,
                },
            )
            .unwrap();
        let radial = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.25,
                    radius_y: 0.25,
                    feather: 0.0,
                },
            )
            .unwrap();
        let feathered = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.25,
                    radius_y: 0.25,
                    feather: 0.5,
                },
            )
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let adjusted_output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let linear_blend = graph.blend(source, adjusted, linear).unwrap();
        let linear_output = graph.output(linear_blend, ColorSpace::Srgb).unwrap();
        let reversed_blend = graph.blend(source, adjusted, reversed).unwrap();
        let reversed_output = graph.output(reversed_blend, ColorSpace::Srgb).unwrap();
        let radial_blend = graph.blend(source, adjusted, radial).unwrap();
        let radial_output = graph.output(radial_blend, ColorSpace::Srgb).unwrap();
        let feathered_blend = graph.blend(source, adjusted, feathered).unwrap();
        let feathered_output = graph.output(feathered_blend, ColorSpace::Srgb).unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let adjusted = engine.render(&graph, adjusted_output, None).unwrap();
        let linear = engine.render(&graph, linear_output, None).unwrap();
        let reversed = engine.render(&graph, reversed_output, None).unwrap();
        let radial = engine.render(&graph, radial_output, None).unwrap();
        let feathered = engine.render(&graph, feathered_output, None).unwrap();

        assert_eq!(pixel(&linear, 300, 0), pixel(&neutral, 300, 0));
        assert_eq!(pixel(&linear, 300, 399), pixel(&adjusted, 300, 399));
        assert_eq!(pixel(&reversed, 300, 0), pixel(&adjusted, 300, 0));
        assert_eq!(pixel(&reversed, 300, 399), pixel(&neutral, 300, 399));
        assert_eq!(pixel(&radial, 300, 200), pixel(&adjusted, 300, 200));
        assert_eq!(pixel(&radial, 590, 10), pixel(&neutral, 590, 10));
        assert_eq!(pixel(&radial, 390, 200), pixel(&adjusted, 390, 200));
        assert_eq!(pixel(&radial, 410, 200), pixel(&neutral, 410, 200));
        assert_eq!(pixel(&radial, 300, 290), pixel(&adjusted, 300, 290));
        assert_eq!(pixel(&radial, 300, 310), pixel(&neutral, 300, 310));
        assert_ne!(pixel(&feathered, 400, 200), pixel(&neutral, 400, 200));
        assert_ne!(pixel(&feathered, 400, 200), pixel(&adjusted, 400, 200));
    }

    #[test]
    fn brush_mask_respects_geometry_hardness_and_erase_order() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let hard = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.5, 0.5]],
                        radius: 0.25,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let feathered = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.5, 0.5]],
                        radius: 0.25,
                        hardness: 0.8,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let polyline = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.2, 0.5], [0.8, 0.5]],
                        radius: 0.05,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let erased = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![
                        BrushStroke {
                            points: vec![[0.5, 0.5]],
                            radius: 4.0,
                            hardness: 1.0,
                            flow: 1.0,
                            erase: false,
                        },
                        BrushStroke {
                            points: vec![[0.5, 0.5]],
                            radius: 0.2,
                            hardness: 1.0,
                            flow: 1.0,
                            erase: true,
                        },
                    ],
                },
            )
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let adjusted_output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let hard_blend = graph.blend(source, adjusted, hard).unwrap();
        let hard_output = graph.output(hard_blend, ColorSpace::Srgb).unwrap();
        let feathered_blend = graph.blend(source, adjusted, feathered).unwrap();
        let feathered_output = graph.output(feathered_blend, ColorSpace::Srgb).unwrap();
        let polyline_blend = graph.blend(source, adjusted, polyline).unwrap();
        let polyline_output = graph.output(polyline_blend, ColorSpace::Srgb).unwrap();
        let erased_blend = graph.blend(source, adjusted, erased).unwrap();
        let erased_output = graph.output(erased_blend, ColorSpace::Srgb).unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let adjusted = engine.render(&graph, adjusted_output, None).unwrap();
        let hard = engine.render(&graph, hard_output, None).unwrap();
        let feathered = engine.render(&graph, feathered_output, None).unwrap();
        let polyline = engine.render(&graph, polyline_output, None).unwrap();
        let erased = engine.render(&graph, erased_output, None).unwrap();

        assert_eq!(pixel(&hard, 300, 200), pixel(&adjusted, 300, 200));
        assert_eq!(pixel(&hard, 500, 200), pixel(&neutral, 500, 200));
        assert_ne!(pixel(&feathered, 390, 200), pixel(&neutral, 390, 200));
        assert_ne!(pixel(&feathered, 390, 200), pixel(&adjusted, 390, 200));
        assert_eq!(pixel(&polyline, 300, 200), pixel(&adjusted, 300, 200));
        assert_eq!(pixel(&polyline, 300, 230), pixel(&neutral, 300, 230));
        assert_eq!(pixel(&erased, 300, 200), pixel(&neutral, 300, 200));
        assert_eq!(pixel(&erased, 20, 20), pixel(&adjusted, 20, 20));
    }

    #[test]
    fn brush_mask_flow_overlaps_and_empty_masks_compose() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let half_stroke = BrushStroke {
            points: vec![[0.25, 0.1]],
            radius: 0.2,
            hardness: 1.0,
            flow: 0.5,
            erase: false,
        };
        let single = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![half_stroke.clone()],
                },
            )
            .unwrap();
        let overlapping = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![half_stroke.clone(), half_stroke],
                },
            )
            .unwrap();
        let full = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.25, 0.1]],
                        radius: 0.2,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let zero_flow = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.25, 0.1]],
                        radius: 0.2,
                        hardness: 1.0,
                        flow: 0.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let empty = graph
            .brush_mask(source, BrushMaskSettings::default())
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let single_blend = graph.blend(source, adjusted, single).unwrap();
        let single_output = graph.output(single_blend, ColorSpace::Srgb).unwrap();
        let overlapping_blend = graph.blend(source, adjusted, overlapping).unwrap();
        let overlapping_output = graph.output(overlapping_blend, ColorSpace::Srgb).unwrap();
        let full_blend = graph.blend(source, adjusted, full).unwrap();
        let full_output = graph.output(full_blend, ColorSpace::Srgb).unwrap();
        let zero_flow_blend = graph.blend(source, adjusted, zero_flow).unwrap();
        let zero_flow_output = graph.output(zero_flow_blend, ColorSpace::Srgb).unwrap();
        let empty_blend = graph.blend(source, adjusted, empty).unwrap();
        let empty_output = graph.output(empty_blend, ColorSpace::Srgb).unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let single = engine.render(&graph, single_output, None).unwrap();
        let overlapping = engine.render(&graph, overlapping_output, None).unwrap();
        let full = engine.render(&graph, full_output, None).unwrap();
        let zero_flow = engine.render(&graph, zero_flow_output, None).unwrap();
        let empty = engine.render(&graph, empty_output, None).unwrap();

        let single_value = channel_sum(pixel(&single, 150, 40));
        let overlapping_value = channel_sum(pixel(&overlapping, 150, 40));
        let full_value = channel_sum(pixel(&full, 150, 40));
        assert!(single_value < overlapping_value);
        assert!(overlapping_value < full_value);
        assert_eq!(zero_flow.pixels, neutral.pixels);
        assert_eq!(empty.pixels, neutral.pixels);
    }

    #[test]
    fn single_point_hard_brush_matches_equivalent_radial_mask() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let brush = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.43, 0.57]],
                        radius: 0.23,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let radial = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.43,
                    center_y: 0.57,
                    radius_x: 0.23,
                    radius_y: 0.23,
                    feather: 0.0,
                },
            )
            .unwrap();

        let brush_blend = graph.blend(source, adjusted, brush).unwrap();
        let brush_output = graph.output(brush_blend, ColorSpace::Srgb).unwrap();
        let radial_blend = graph.blend(source, adjusted, radial).unwrap();
        let radial_output = graph.output(radial_blend, ColorSpace::Srgb).unwrap();

        let brush = engine.render(&graph, brush_output, None).unwrap();
        let radial = engine.render(&graph, radial_output, None).unwrap();
        assert_eq!(brush.pixels, radial.pixels);
    }

    #[test]
    fn mask_blur_identity_constant_field_and_symmetry() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let circle = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.5, 0.5]],
                        radius: 0.12,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let zero_sigma = graph
            .blur_mask(circle, MaskBlurSettings { sigma: 0.0 })
            .unwrap();
        let blurred = graph
            .blur_mask(circle, MaskBlurSettings { sigma: 0.02 })
            .unwrap();
        let impulse = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.5, 0.5]],
                        radius: 0.012,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let blurred_impulse = graph
            .blur_mask(impulse, MaskBlurSettings { sigma: 0.02 })
            .unwrap();
        let full = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.5, 0.5]],
                        radius: 4.0,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let blurred_full = graph
            .blur_mask(full, MaskBlurSettings { sigma: 0.02 })
            .unwrap();
        let empty = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: Vec::new(),
                },
            )
            .unwrap();
        let blurred_empty = graph
            .blur_mask(empty, MaskBlurSettings { sigma: 0.02 })
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let adjusted_output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let direct_blend = graph.blend(source, adjusted, circle).unwrap();
        let direct_output = graph.output(direct_blend, ColorSpace::Srgb).unwrap();
        let zero_blend = graph.blend(source, adjusted, zero_sigma).unwrap();
        let zero_output = graph.output(zero_blend, ColorSpace::Srgb).unwrap();
        let blurred_blend = graph.blend(source, adjusted, blurred).unwrap();
        let blurred_output = graph.output(blurred_blend, ColorSpace::Srgb).unwrap();
        let impulse_blend = graph.blend(source, adjusted, impulse).unwrap();
        let impulse_output = graph.output(impulse_blend, ColorSpace::Srgb).unwrap();
        let blurred_impulse_blend = graph.blend(source, adjusted, blurred_impulse).unwrap();
        let blurred_impulse_output = graph
            .output(blurred_impulse_blend, ColorSpace::Srgb)
            .unwrap();
        let blurred_full_blend = graph.blend(source, adjusted, blurred_full).unwrap();
        let blurred_full_output = graph.output(blurred_full_blend, ColorSpace::Srgb).unwrap();
        let blurred_empty_blend = graph.blend(source, adjusted, blurred_empty).unwrap();
        let blurred_empty_output = graph.output(blurred_empty_blend, ColorSpace::Srgb).unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let adjusted = engine.render(&graph, adjusted_output, None).unwrap();
        let direct = engine.render(&graph, direct_output, None).unwrap();
        let zero = engine.render(&graph, zero_output, None).unwrap();
        let blurred = engine.render(&graph, blurred_output, None).unwrap();
        let impulse = engine.render(&graph, impulse_output, None).unwrap();
        let blurred_impulse = engine.render(&graph, blurred_impulse_output, None).unwrap();
        let blurred_full = engine.render(&graph, blurred_full_output, None).unwrap();
        let blurred_empty = engine.render(&graph, blurred_empty_output, None).unwrap();

        assert_eq!(zero.pixels, direct.pixels);
        assert!(max_channel_difference(&blurred_full, &adjusted) <= 1);
        assert!(max_channel_difference(&blurred_empty, &neutral) <= 1);
        let left_coverage = blend_coverage(&neutral, &adjusted, &blurred, 254, 200);
        let right_coverage = blend_coverage(&neutral, &adjusted, &blurred, 345, 200);
        assert!(
            (left_coverage - right_coverage).abs() < 0.01,
            "{left_coverage} {right_coverage}"
        );
        assert_ne!(pixel(&blurred, 345, 200), pixel(&direct, 345, 200));
        assert_ne!(pixel(&blurred, 365, 200), pixel(&direct, 365, 200));
        assert!(
            blend_coverage(&neutral, &adjusted, &blurred_impulse, 300, 200)
                < blend_coverage(&neutral, &adjusted, &impulse, 300, 200)
        );
        assert!(
            blend_coverage(&neutral, &adjusted, &blurred_impulse, 306, 200)
                > blend_coverage(&neutral, &adjusted, &impulse, 306, 200)
        );
    }

    #[test]
    fn mask_blur_tiled_matches_full_frame_at_boundaries_inversion_and_composition() {
        let full_engine = Engine::new().unwrap();
        let tiled_engine = Engine::with_memory_budget(512 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(320, 200).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let edge_impulse = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.97, 0.52]],
                        radius: 0.018,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let blurred = graph
            .blur_mask(edge_impulse, MaskBlurSettings { sigma: 0.02 })
            .unwrap();
        let inverted = graph.invert_mask(blurred).unwrap();
        let radial = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.9,
                    center_y: 0.52,
                    radius_x: 0.35,
                    radius_y: 0.35,
                    feather: 0.2,
                },
            )
            .unwrap();
        let composed = graph
            .combine_masks(blurred, radial, MaskCombineOp::Multiply)
            .unwrap();
        let full = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.5, 0.5]],
                        radius: 4.0,
                        hardness: 1.0,
                        flow: 1.0,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let blurred_full = graph
            .blur_mask(full, MaskBlurSettings { sigma: 0.015 })
            .unwrap();

        let outputs = [blurred, inverted, composed, blurred_full].map(|mask| {
            let node = graph.blend(source, adjusted, mask).unwrap();
            graph.output(node, ColorSpace::Srgb).unwrap()
        });
        for output in outputs {
            let full_frame = full_engine.render(&graph, output, None).unwrap();
            let tiled = tiled_engine.render(&graph, output, None).unwrap();
            assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
            assert_eq!(tiled.pixels, full_frame.pixels);
        }
    }

    #[test]
    fn mask_blur_preserves_inversion_and_composes() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let circle = graph
            .brush_mask(
                source,
                BrushMaskSettings {
                    strokes: vec![BrushStroke {
                        points: vec![[0.45, 0.5]],
                        radius: 0.16,
                        hardness: 0.6,
                        flow: 0.8,
                        erase: false,
                    }],
                },
            )
            .unwrap();
        let settings = MaskBlurSettings { sigma: 0.015 };
        let blurred = graph.blur_mask(circle, settings).unwrap();
        let inverted = graph.invert_mask(circle).unwrap();
        let blurred_inverted = graph.blur_mask(inverted, settings).unwrap();
        let inverted_blurred = graph.invert_mask(blurred).unwrap();
        let radial = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.4,
                    radius_y: 0.4,
                    feather: 0.3,
                },
            )
            .unwrap();
        let composed = graph
            .combine_masks(blurred, radial, MaskCombineOp::Multiply)
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let first_blend = graph.blend(source, adjusted, blurred_inverted).unwrap();
        let first_output = graph.output(first_blend, ColorSpace::Srgb).unwrap();
        let second_blend = graph.blend(source, adjusted, inverted_blurred).unwrap();
        let second_output = graph.output(second_blend, ColorSpace::Srgb).unwrap();
        let composed_blend = graph.blend(source, adjusted, composed).unwrap();
        let composed_output = graph.output(composed_blend, ColorSpace::Srgb).unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let first = engine.render(&graph, first_output, None).unwrap();
        let second = engine.render(&graph, second_output, None).unwrap();
        let composed = engine.render(&graph, composed_output, None).unwrap();

        assert_eq!(first.pixels, second.pixels);
        assert_ne!(pixel(&composed, 300, 200), pixel(&neutral, 300, 200));
    }

    #[test]
    fn color_range_mask_selects_hue_chroma_and_luminance() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let selected = graph
            .color_range_mask(
                source,
                ColorRangeMaskSettings {
                    hue: 0.0,
                    hue_range: 100.0,
                    hue_feather: 20.0,
                    low_ev: -10.0,
                    high_ev: 10.0,
                    feather_ev: 0.1,
                    chroma_min: 0.01,
                    chroma_max: 0.4,
                    chroma_feather: 0.02,
                },
            )
            .unwrap();
        let low_chroma = graph
            .color_range_mask(
                source,
                ColorRangeMaskSettings {
                    hue: 0.0,
                    hue_range: 100.0,
                    hue_feather: 20.0,
                    low_ev: -10.0,
                    high_ev: 10.0,
                    feather_ev: 0.1,
                    chroma_min: 0.01,
                    chroma_max: 0.05,
                    chroma_feather: 0.005,
                },
            )
            .unwrap();
        let dark_only = graph
            .color_range_mask(
                source,
                ColorRangeMaskSettings {
                    hue: 0.0,
                    hue_range: 100.0,
                    hue_feather: 20.0,
                    low_ev: -10.0,
                    high_ev: -5.0,
                    feather_ev: 0.1,
                    chroma_min: 0.01,
                    chroma_max: 0.4,
                    chroma_feather: 0.02,
                },
            )
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let adjusted_output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let selected_blend = graph.blend(source, adjusted, selected).unwrap();
        let selected_output = graph.output(selected_blend, ColorSpace::Srgb).unwrap();
        let low_chroma_blend = graph.blend(source, adjusted, low_chroma).unwrap();
        let low_chroma_output = graph.output(low_chroma_blend, ColorSpace::Srgb).unwrap();
        let dark_only_blend = graph.blend(source, adjusted, dark_only).unwrap();
        let dark_only_output = graph.output(dark_only_blend, ColorSpace::Srgb).unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let adjusted = engine.render(&graph, adjusted_output, None).unwrap();
        let selected = engine.render(&graph, selected_output, None).unwrap();
        let low_chroma = engine.render(&graph, low_chroma_output, None).unwrap();
        let dark_only = engine.render(&graph, dark_only_output, None).unwrap();

        assert_eq!(pixel(&selected, 50, 130), pixel(&adjusted, 50, 130));
        assert_eq!(pixel(&selected, 450, 130), pixel(&adjusted, 450, 130));
        assert_eq!(pixel(&selected, 150, 130), pixel(&neutral, 150, 130));
        assert_eq!(pixel(&selected, 250, 130), pixel(&neutral, 250, 130));
        assert_eq!(pixel(&selected, 100, 10), pixel(&neutral, 100, 10));
        assert_eq!(pixel(&low_chroma, 50, 130), pixel(&neutral, 50, 130));
        assert_eq!(pixel(&low_chroma, 450, 130), pixel(&neutral, 450, 130));
        assert_eq!(pixel(&dark_only, 50, 130), pixel(&neutral, 50, 130));
    }

    #[test]
    fn color_range_mask_feathers_each_qualifier_independently() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let hue_feathered = graph
            .color_range_mask(
                source,
                ColorRangeMaskSettings {
                    hue: 0.0,
                    hue_range: 40.0,
                    hue_feather: 10.0,
                    low_ev: -10.0,
                    high_ev: 10.0,
                    feather_ev: 0.1,
                    chroma_min: 0.01,
                    chroma_max: 0.4,
                    chroma_feather: 0.02,
                },
            )
            .unwrap();
        let chroma_feathered = graph
            .color_range_mask(
                source,
                ColorRangeMaskSettings {
                    hue: 0.0,
                    hue_range: 360.0,
                    hue_feather: 0.0,
                    low_ev: -10.0,
                    high_ev: 10.0,
                    feather_ev: 0.1,
                    chroma_min: 0.01,
                    chroma_max: 0.3,
                    chroma_feather: 0.1,
                },
            )
            .unwrap();
        let tone_feathered = graph
            .color_range_mask(
                source,
                ColorRangeMaskSettings {
                    hue: 0.0,
                    hue_range: 360.0,
                    hue_feather: 0.0,
                    low_ev: -10.0,
                    high_ev: 0.3,
                    feather_ev: 1.0,
                    chroma_min: 0.01,
                    chroma_max: 0.4,
                    chroma_feather: 0.02,
                },
            )
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let adjusted_output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let hue_blend = graph.blend(source, adjusted, hue_feathered).unwrap();
        let hue_output = graph.output(hue_blend, ColorSpace::Srgb).unwrap();
        let chroma_blend = graph.blend(source, adjusted, chroma_feathered).unwrap();
        let chroma_output = graph.output(chroma_blend, ColorSpace::Srgb).unwrap();
        let tone_blend = graph.blend(source, adjusted, tone_feathered).unwrap();
        let tone_output = graph.output(tone_blend, ColorSpace::Srgb).unwrap();

        let neutral = pixel(
            &engine.render(&graph, neutral_output, None).unwrap(),
            50,
            130,
        );
        let adjusted = pixel(
            &engine.render(&graph, adjusted_output, None).unwrap(),
            50,
            130,
        );
        for (mask, mask_output) in [
            ("hue", hue_output),
            ("chroma", chroma_output),
            ("tone", tone_output),
        ] {
            let value = pixel(&engine.render(&graph, mask_output, None).unwrap(), 50, 130);
            assert_ne!(value, neutral, "{mask} feather should change the sample");
            assert_ne!(value, adjusted, "{mask} feather should not fully select");
        }
    }

    #[test]
    fn mask_inversion_reverses_coverage_and_round_trips() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let selected = graph
            .color_range_mask(
                source,
                ColorRangeMaskSettings {
                    hue: 0.0,
                    hue_range: 100.0,
                    hue_feather: 20.0,
                    low_ev: -10.0,
                    high_ev: 10.0,
                    feather_ev: 0.1,
                    chroma_min: 0.01,
                    chroma_max: 0.4,
                    chroma_feather: 0.02,
                },
            )
            .unwrap();
        let inverted = graph.invert_mask(selected).unwrap();
        let double_inverted = graph.invert_mask(inverted).unwrap();
        let complemented_left = graph
            .combine_masks(inverted, selected, MaskCombineOp::Add)
            .unwrap();
        let complemented_right = graph
            .combine_masks(selected, inverted, MaskCombineOp::Add)
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let adjusted_output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let selected_blend = graph.blend(source, adjusted, selected).unwrap();
        let selected_output = graph.output(selected_blend, ColorSpace::Srgb).unwrap();
        let inverted_blend = graph.blend(source, adjusted, inverted).unwrap();
        let inverted_output = graph.output(inverted_blend, ColorSpace::Srgb).unwrap();
        let double_blend = graph.blend(source, adjusted, double_inverted).unwrap();
        let double_output = graph.output(double_blend, ColorSpace::Srgb).unwrap();
        let complemented_left_blend = graph.blend(source, adjusted, complemented_left).unwrap();
        let complemented_left_output = graph
            .output(complemented_left_blend, ColorSpace::Srgb)
            .unwrap();
        let complemented_right_blend = graph.blend(source, adjusted, complemented_right).unwrap();
        let complemented_right_output = graph
            .output(complemented_right_blend, ColorSpace::Srgb)
            .unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let adjusted = engine.render(&graph, adjusted_output, None).unwrap();
        let selected = engine.render(&graph, selected_output, None).unwrap();
        let inverted = engine.render(&graph, inverted_output, None).unwrap();
        let double_inverted = engine.render(&graph, double_output, None).unwrap();
        let complemented_left = engine
            .render(&graph, complemented_left_output, None)
            .unwrap();
        let complemented_right = engine
            .render(&graph, complemented_right_output, None)
            .unwrap();

        assert_eq!(pixel(&inverted, 50, 130), pixel(&neutral, 50, 130));
        assert_eq!(pixel(&inverted, 150, 130), pixel(&adjusted, 150, 130));
        assert_eq!(pixel(&double_inverted, 50, 130), pixel(&selected, 50, 130));
        assert_eq!(
            pixel(&double_inverted, 150, 130),
            pixel(&selected, 150, 130)
        );
        for frame in [&complemented_left, &complemented_right] {
            assert_eq!(pixel(frame, 50, 130), pixel(&adjusted, 50, 130));
            assert_eq!(pixel(frame, 150, 130), pixel(&adjusted, 150, 130));
        }
    }

    #[test]
    fn masked_exposure_fusion_matches_separate_passes() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(320, 200).unwrap();
        let mask = graph
            .linear_gradient_mask(
                source,
                LinearGradientMaskSettings {
                    start_x: 0.5,
                    start_y: 0.2,
                    end_x: 0.5,
                    end_y: 0.8,
                },
            )
            .unwrap();
        let fused_adjusted = graph.exposure(source, 0.75).unwrap();
        let fused = graph.blend(source, fused_adjusted, mask).unwrap();

        // The identity exposure prevents the blend evaluator from recognizing
        // the exact base/exposure pattern, forcing the separate pass path.
        let pass_boundary = graph.exposure(source, 0.0).unwrap();
        let separate_adjusted = graph.exposure(pass_boundary, 0.75).unwrap();
        let separate = graph.blend(source, separate_adjusted, mask).unwrap();

        let fused_output = graph.output(fused, ColorSpace::Srgb).unwrap();
        let separate_output = graph.output(separate, ColorSpace::Srgb).unwrap();
        let fused = engine.render(&graph, fused_output, None).unwrap();
        let separate = engine.render(&graph, separate_output, None).unwrap();

        assert_eq!(fused.pixels, separate.pixels);
    }

    #[test]
    fn color_range_mask_validates_boundaries() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(32, 24).unwrap();
        let settings = ColorRangeMaskSettings {
            hue: 0.0,
            hue_range: 60.0,
            hue_feather: 10.0,
            low_ev: -4.0,
            high_ev: 2.0,
            feather_ev: 0.5,
            chroma_min: 0.01,
            chroma_max: 0.4,
            chroma_feather: 0.02,
        };

        assert!(
            graph
                .color_range_mask(
                    source,
                    ColorRangeMaskSettings {
                        hue_range: 361.0,
                        ..settings
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .color_range_mask(
                    source,
                    ColorRangeMaskSettings {
                        hue_range: 180.0,
                        hue_feather: 100.0,
                        ..settings
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .color_range_mask(
                    source,
                    ColorRangeMaskSettings {
                        chroma_min: 0.4,
                        ..settings
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .color_range_mask(
                    source,
                    ColorRangeMaskSettings {
                        chroma_feather: -0.1,
                        ..settings
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .color_range_mask(
                    source,
                    ColorRangeMaskSettings {
                        low_ev: 2.0,
                        ..settings
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn mask_combine_operations_cover_typed_boundaries() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(600, 400).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let full = graph
            .luminance_range_mask(
                source,
                LuminanceRangeMaskSettings {
                    low_ev: -30.0,
                    high_ev: 30.0,
                    feather_ev: 0.0,
                },
            )
            .unwrap();
        let empty = graph
            .luminance_range_mask(
                source,
                LuminanceRangeMaskSettings {
                    low_ev: 8.0,
                    high_ev: 9.0,
                    feather_ev: 0.0,
                },
            )
            .unwrap();

        let multiplied = graph
            .combine_masks(full, empty, MaskCombineOp::Multiply)
            .unwrap();
        let added = graph
            .combine_masks(full, empty, MaskCombineOp::Add)
            .unwrap();
        let subtracted = graph
            .combine_masks(full, empty, MaskCombineOp::Subtract)
            .unwrap();
        let inverted = graph
            .combine_masks(empty, full, MaskCombineOp::Subtract)
            .unwrap();

        let neutral_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let adjusted_output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
        let multiplied_blend = graph.blend(source, adjusted, multiplied).unwrap();
        let multiplied_output = graph.output(multiplied_blend, ColorSpace::Srgb).unwrap();
        let added_blend = graph.blend(source, adjusted, added).unwrap();
        let added_output = graph.output(added_blend, ColorSpace::Srgb).unwrap();
        let subtracted_blend = graph.blend(source, adjusted, subtracted).unwrap();
        let subtracted_output = graph.output(subtracted_blend, ColorSpace::Srgb).unwrap();
        let inverted_blend = graph.blend(source, adjusted, inverted).unwrap();
        let inverted_output = graph.output(inverted_blend, ColorSpace::Srgb).unwrap();

        let neutral = engine.render(&graph, neutral_output, None).unwrap();
        let adjusted = engine.render(&graph, adjusted_output, None).unwrap();
        let multiplied = engine.render(&graph, multiplied_output, None).unwrap();
        let added = engine.render(&graph, added_output, None).unwrap();
        let subtracted = engine.render(&graph, subtracted_output, None).unwrap();
        let inverted = engine.render(&graph, inverted_output, None).unwrap();

        assert_eq!(multiplied.pixels, neutral.pixels);
        assert_eq!(added.pixels, adjusted.pixels);
        assert_eq!(subtracted.pixels, adjusted.pixels);
        assert_eq!(inverted.pixels, neutral.pixels);
        assert!(MaskCombineOp::parse("screen").is_err());
    }

    #[test]
    fn geometric_masks_and_combines_validate_parameters_and_dimensions() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(32, 24).unwrap();

        assert!(
            graph
                .linear_gradient_mask(
                    source,
                    LinearGradientMaskSettings {
                        start_x: 0.5,
                        start_y: 0.5,
                        end_x: 0.5,
                        end_y: 0.5,
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .radial_mask(
                    source,
                    RadialMaskSettings {
                        center_x: 0.5,
                        center_y: 0.5,
                        radius_x: 0.0,
                        radius_y: 0.25,
                        feather: 0.5,
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .radial_mask(
                    source,
                    RadialMaskSettings {
                        center_x: 0.5,
                        center_y: 0.5,
                        radius_x: 0.25,
                        radius_y: 0.25,
                        feather: 1.1,
                    },
                )
                .is_err()
        );

        let first = graph.radial_mask(
            source,
            RadialMaskSettings {
                center_x: 0.5,
                center_y: 0.5,
                radius_x: 0.25,
                radius_y: 0.25,
                feather: 0.5,
            },
        );
        let other_source = graph.synthetic_pattern(16, 12).unwrap();
        let second = graph.radial_mask(
            other_source,
            RadialMaskSettings {
                center_x: 0.5,
                center_y: 0.5,
                radius_x: 0.25,
                radius_y: 0.25,
                feather: 0.5,
            },
        );
        let (Ok(first), Ok(second)) = (first, second) else {
            panic!("valid radial masks should be created");
        };
        assert!(
            graph
                .combine_masks(first, second, MaskCombineOp::Multiply)
                .is_err()
        );
    }

    #[test]
    fn one_and_three_dimensional_luts_match_cpu_reference() {
        let engine = Engine::new().unwrap();
        let one_d = Lut::from_cube_bytes(
            b"LUT_1D_SIZE 2\n0.1 0.2 0.3\n0.9 0.6 0.5\n",
            ColorSpace::Rec2020Linear,
        )
        .unwrap();
        let three_d = Lut::from_cube_bytes(
            b"LUT_3D_SIZE 2\n\
              0.0 0.1 0.2\n\
              0.2 0.1 0.2\n\
              0.0 0.3 0.2\n\
              0.2 0.3 0.2\n\
              0.0 0.1 0.4\n\
              0.2 0.1 0.4\n\
              0.0 0.3 0.4\n\
              0.2 0.3 0.4\n",
            ColorSpace::Rec2020Linear,
        )
        .unwrap();

        let mut graph = Graph::new();
        let source = graph.decoded_for_test(solid_image(1, 1, [0.25, 0.5, 0.75]));
        let one_d = graph.lut1d(source, &one_d).unwrap();
        let three_d = graph.lut3d(source, &three_d).unwrap();
        let one_d_output = graph.output(one_d, ColorSpace::Srgb).unwrap();
        let three_d_output = graph.output(three_d, ColorSpace::Srgb).unwrap();

        let one_d_frame = engine.render(&graph, one_d_output, None).unwrap();
        let three_d_frame = engine.render(&graph, three_d_output, None).unwrap();

        assert_close_rgb(
            pixel(&one_d_frame, 0, 0),
            expected_rec2020_output([0.3, 0.4, 0.45], ColorSpace::Srgb),
            1,
        );
        assert_close_rgb(
            pixel(&three_d_frame, 0, 0),
            expected_rec2020_output([0.05, 0.2, 0.35], ColorSpace::Srgb),
            1,
        );
    }

    #[test]
    fn lut_identity_preserves_rgb_alpha_and_preview_scale() {
        let engine = Engine::new().unwrap();
        let source_image = test_image(64, 48, |x, y| {
            [
                x as f32 / 63.0 * 0.8,
                y as f32 / 47.0 * 0.7,
                ((x + y) % 17) as f32 / 20.0,
                0.4,
            ]
        });
        let lut = Lut::identity_3d(9, ColorSpace::Rec2020Linear).unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let mapped = graph.lut3d(source, &lut).unwrap();
        let plain_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let mapped_output = graph.output(mapped, ColorSpace::Srgb).unwrap();

        for long_edge in [None, Some(24)] {
            let plain = engine.render(&graph, plain_output, long_edge).unwrap();
            let mapped = engine.render(&graph, mapped_output, long_edge).unwrap();
            assert_eq!(mapped.pixels, plain.pixels);
            assert!(
                mapped
                    .pixels
                    .chunks_exact(4)
                    .all(|pixel| pixel[3].abs_diff(102) <= 1)
            );
        }
    }

    #[test]
    fn explicit_color_conversion_round_trips_through_encoded_srgb() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(solid_image(2, 2, [0.18, 0.31, 0.57]));
        let encoded = graph.convert_color_space(source, ColorSpace::Srgb).unwrap();
        let decoded = graph
            .convert_color_space(encoded, ColorSpace::Rec2020Linear)
            .unwrap();
        let direct_output = graph.output(source, ColorSpace::Srgb).unwrap();
        let roundtrip_output = graph.output(decoded, ColorSpace::Srgb).unwrap();

        let direct = engine.render(&graph, direct_output, None).unwrap();
        let roundtrip = engine.render(&graph, roundtrip_output, None).unwrap();
        assert!(max_channel_difference(&direct, &roundtrip) <= 1);
    }

    #[test]
    fn explicit_color_conversion_matches_the_encoded_reference() {
        let engine = Engine::new().unwrap();
        let source_rgb = [0.18, 0.31, 0.57];
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(solid_image(2, 2, source_rgb));
        let encoded = graph.convert_color_space(source, ColorSpace::Srgb).unwrap();
        let mut options = small_analysis_options();
        options.patches.push(AnalysisPatch {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        });

        let analysis = engine
            .analyze_image(&graph, encoded, &options, None)
            .unwrap();
        let matrix = rec2020_to(ColorSpace::Srgb);
        for (channel, row) in matrix.iter().enumerate() {
            let linear = row
                .iter()
                .zip(source_rgb)
                .map(|(coefficient, value)| coefficient * value)
                .sum::<f32>();
            let expected = crate::color::srgb_encode(linear);
            assert!(
                (analysis.patches[0].rgb_mean[channel] - f64::from(expected)).abs() < 1.0e-6,
                "channel {channel}: actual {}, expected {expected}",
                analysis.patches[0].rgb_mean[channel]
            );
        }
    }

    #[test]
    fn opacity_and_composite_preserve_straight_alpha_semantics() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let base = graph.decoded_for_test(test_image(1, 1, |_, _| [0.2, 0.1, 0.05, 0.8]));
        let top = graph.decoded_for_test(test_image(1, 1, |_, _| [0.4, 0.5, 0.6, 0.5]));
        let opacity = graph.opacity(top, 0.5).unwrap();
        let composite = graph
            .composite(base, top, BlendMode::Multiply, 0.5)
            .unwrap();
        let opacity_output = graph.output(opacity, ColorSpace::Srgb).unwrap();
        let composite_output = graph.output(composite, ColorSpace::Srgb).unwrap();

        let opacity = engine.render(&graph, opacity_output, None).unwrap();
        let composite = engine.render(&graph, composite_output, None).unwrap();
        assert_close_rgb(
            pixel(&opacity, 0, 0),
            expected_rec2020_output([0.4, 0.5, 0.6], ColorSpace::Srgb),
            1,
        );
        assert_eq!(pixel(&opacity, 0, 0)[3], 64);

        let source_alpha = 0.5 * 0.5;
        let base_alpha = 0.8;
        let output_alpha = source_alpha + base_alpha * (1.0 - source_alpha);
        let source_rgb = [0.4, 0.5, 0.6];
        let base_rgb = [0.2, 0.1, 0.05];
        let blended: [f32; 3] = std::array::from_fn(|index| base_rgb[index] * source_rgb[index]);
        let output_rgb: [f32; 3] = std::array::from_fn(|index| {
            ((1.0 - source_alpha) * base_alpha * base_rgb[index]
                + source_alpha
                    * ((1.0 - base_alpha) * source_rgb[index] + base_alpha * blended[index]))
                / output_alpha
        });
        assert_close_rgb(
            pixel(&composite, 0, 0),
            expected_rec2020_output(output_rgb, ColorSpace::Srgb),
            2,
        );
        assert_eq!(
            pixel(&composite, 0, 0)[3],
            (output_alpha * 255.0).round() as u8
        );
    }

    #[test]
    fn lut_and_composite_tiling_match_full_frame() {
        let full_engine = Engine::new().unwrap();
        let tiled_engine = Engine::with_memory_budget(512 * 1024).unwrap();
        let lut = Lut::identity_3d(5, ColorSpace::Rec2020Linear).unwrap();
        let mut graph = Graph::new();
        let base = graph.decoded_for_test(test_image(320, 200, |x, y| {
            [
                x as f32 / 319.0,
                y as f32 / 199.0,
                ((x / 7 + y / 5) % 2) as f32,
                0.7,
            ]
        }));
        let top = graph.decoded_for_test(test_image(320, 200, |x, y| {
            [
                y as f32 / 199.0,
                x as f32 / 319.0,
                ((x + y) % 13) as f32 / 16.0,
                0.35,
            ]
        }));
        let mapped = graph.lut3d(top, &lut).unwrap();
        let composed = graph
            .composite(base, mapped, BlendMode::Screen, 0.65)
            .unwrap();
        let output = graph.output(composed, ColorSpace::DisplayP3).unwrap();

        let full = full_engine.render(&graph, output, None).unwrap();
        let tiled = tiled_engine.render(&graph, output, None).unwrap();
        assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert_eq!(tiled.pixels, full.pixels);
    }

    #[test]
    fn gamut_mapping_and_ordered_dither_are_deterministic_and_tile_safe() {
        let engine = Engine::new().unwrap();
        let tiled_engine = Engine::with_memory_budget(512 * 1024).unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(test_image(128, 64, |x, y| {
            [
                x as f32 / 127.0 * 0.75,
                y as f32 / 63.0 * 0.5,
                ((x + 3 * y) % 29) as f32 / 31.0,
                1.0,
            ]
        }));
        let output = |graph: &mut Graph, mapping, dither| {
            graph
                .output_with_settings(
                    source,
                    OutputSettings {
                        color_space: ColorSpace::Srgb,
                        gamut_mapping: mapping,
                        dither,
                    },
                )
                .unwrap()
        };
        let clip = output(&mut graph, GamutMapping::Clip, DitherMode::None);
        let compress = output(&mut graph, GamutMapping::Compress, DitherMode::None);
        let dithered = output(&mut graph, GamutMapping::Compress, DitherMode::Ordered8x8);

        let clip_frame = engine.render(&graph, clip, None).unwrap();
        let compress_frame = engine.render(&graph, compress, None).unwrap();
        let dithered_first = engine.render(&graph, dithered, None).unwrap();
        let dithered_second = engine.render(&graph, dithered, None).unwrap();
        let dithered_tiled = tiled_engine.render(&graph, dithered, None).unwrap();

        assert_ne!(clip_frame.pixels, compress_frame.pixels);
        assert_ne!(dithered_first.pixels, compress_frame.pixels);
        assert_eq!(dithered_first.pixels, dithered_second.pixels);
        assert_eq!(dithered_first.pixels, dithered_tiled.pixels);
    }

    #[test]
    fn output_analysis_uses_the_exact_gamut_mapping_and_dither_policy() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(test_image(16, 8, |x, y| {
            [0.5 + x as f32 * 1.0e-4, 0.25 + y as f32 * 1.0e-4, 0.75, 1.0]
        }));
        let output = graph
            .output_with_settings(
                source,
                OutputSettings {
                    color_space: ColorSpace::Srgb,
                    gamut_mapping: GamutMapping::Compress,
                    dither: DitherMode::Ordered8x8,
                },
            )
            .unwrap();
        let mut options = small_analysis_options();
        options.patches.push(AnalysisPatch {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        });

        let frame = engine.render(&graph, output, None).unwrap();
        let analysis = engine
            .analyze_image(&graph, output, &options, None)
            .unwrap();
        for (channel, mean) in analysis.patches[0].rgb_mean.iter().enumerate() {
            let expected = frame
                .pixels
                .chunks_exact(4)
                .map(|pixel| f64::from(pixel[channel]))
                .sum::<f64>()
                / f64::from(frame.width * frame.height * 255);
            assert!(
                (mean - expected).abs() < 1.0e-6,
                "channel {channel}: analysis {mean}, frame {expected}"
            );
        }
    }

    #[test]
    fn gamut_compress_scales_out_of_gamut_highlights_instead_of_clipping_channels() {
        let engine = Engine::new().unwrap();
        let source_rgb = [0.5, 0.0, 1.0];
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(solid_image(1, 1, source_rgb));
        let clip = graph
            .output_with_settings(
                source,
                OutputSettings {
                    color_space: ColorSpace::Srgb,
                    gamut_mapping: GamutMapping::Clip,
                    dither: DitherMode::None,
                },
            )
            .unwrap();
        let compress = graph
            .output_with_settings(
                source,
                OutputSettings {
                    color_space: ColorSpace::Srgb,
                    gamut_mapping: GamutMapping::Compress,
                    dither: DitherMode::None,
                },
            )
            .unwrap();

        let clip_frame = engine.render(&graph, clip, None).unwrap();
        let compress_frame = engine.render(&graph, compress, None).unwrap();
        assert_close_rgb(
            pixel(&clip_frame, 0, 0),
            expected_rec2020_output(source_rgb, ColorSpace::Srgb),
            1,
        );
        assert_close_rgb(
            pixel(&compress_frame, 0, 0),
            expected_compressed_output(source_rgb, ColorSpace::Srgb),
            1,
        );
        assert!(channel_sum(pixel(&compress_frame, 0, 0)) < channel_sum(pixel(&clip_frame, 0, 0)));
    }

    fn expected_rec2020_output(mut rgb: [f32; 3], color_space: ColorSpace) -> [u8; 3] {
        if color_space == ColorSpace::Srgb && rgb.iter().any(|value| *value < 0.0) {
            rgb = rgb.map(|value| value.max(0.0));
        }
        let matrix = rec2020_to(color_space);
        std::array::from_fn(|row| {
            srgb_encode(matrix[row][0] * rgb[0] + matrix[row][1] * rgb[1] + matrix[row][2] * rgb[2])
        })
    }

    fn expected_compressed_output(rgb: [f32; 3], color_space: ColorSpace) -> [u8; 3] {
        let matrix = rec2020_to(color_space);
        let mut linear: [f32; 3] = std::array::from_fn(|row| {
            (matrix[row][0] * rgb[0] + matrix[row][1] * rgb[1] + matrix[row][2] * rgb[2]).max(0.0)
        });
        let peak = linear[0].max(linear[1]).max(linear[2]);
        if peak > 1.0 {
            linear = linear.map(|value| value / peak);
        }
        std::array::from_fn(|channel| srgb_encode(linear[channel]))
    }

    fn assert_close_rgb(actual: [u8; 4], expected: [u8; 3], tolerance: u8) {
        for channel in 0..3 {
            assert!(
                actual[channel].abs_diff(expected[channel]) <= tolerance,
                "channel {channel}: actual {:?}, expected {expected:?}",
                &actual[..3]
            );
        }
    }

    #[test]
    fn spatial_filters_have_exact_identity_alpha_and_tiled_equality() {
        let source_image = test_image(64, 48, |x, y| {
            let value = ((x * 13 + y * 7) % 97) as f32 / 96.0;
            [
                value,
                (1.0 - value) * 0.7,
                value * 0.2,
                (x as f32 + y as f32) / 112.0,
            ]
        });

        for (label, build) in [
            (
                "gaussian identity",
                Box::new(|graph: &mut Graph, source| {
                    graph
                        .gaussian_blur(source, GaussianBlurSettings { sigma: 0.0 })
                        .unwrap()
                }) as Box<dyn Fn(&mut Graph, NodeId) -> NodeId>,
            ),
            (
                "local contrast identity",
                Box::new(|graph: &mut Graph, source| {
                    graph
                        .local_contrast(
                            source,
                            LocalContrastSettings {
                                amount: 0.0,
                                sigma: 0.01,
                            },
                        )
                        .unwrap()
                }),
            ),
            (
                "denoise identity",
                Box::new(|graph: &mut Graph, source| {
                    graph
                        .edge_aware_denoise(
                            source,
                            EdgeAwareDenoiseSettings {
                                amount: 0.0,
                                sigma: 0.0005,
                            },
                        )
                        .unwrap()
                }),
            ),
        ] {
            let mut graph = Graph::new();
            let source = graph.decoded_for_test(source_image.clone());
            let filtered = build(&mut graph, source);
            let output = graph.output(filtered, ColorSpace::Srgb).unwrap();
            let frame = Engine::new().unwrap().render(&graph, output, None).unwrap();
            let reference = {
                let mut reference_graph = Graph::new();
                let reference_source = reference_graph.decoded_for_test(source_image.clone());
                let reference_output = reference_graph
                    .output(reference_source, ColorSpace::Srgb)
                    .unwrap();
                Engine::new()
                    .unwrap()
                    .render(&reference_graph, reference_output, None)
                    .unwrap()
            };
            assert_eq!(frame.pixels, reference.pixels, "{label}");
        }

        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image.clone());
        let blurred = graph
            .gaussian_blur(source, GaussianBlurSettings { sigma: 0.015 })
            .unwrap();
        let local = graph
            .local_contrast(
                blurred,
                LocalContrastSettings {
                    amount: 0.35,
                    sigma: 0.008,
                },
            )
            .unwrap();
        let denoised = graph
            .edge_aware_denoise(
                local,
                EdgeAwareDenoiseSettings {
                    amount: 0.4,
                    sigma: 0.0005,
                },
            )
            .unwrap();
        let output = graph.output(denoised, ColorSpace::Srgb).unwrap();
        let full_engine = Engine::new().unwrap();
        let tiled_engine = Engine::with_memory_budget(64 * 1024).unwrap();
        let full = full_engine.render(&graph, output, None).unwrap();
        let tiled = tiled_engine.render(&graph, output, None).unwrap();
        assert_eq!(full.diagnostics().execution_mode, ExecutionMode::FullFrame);
        assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert!(max_channel_difference(&full, &tiled) <= 1);
        assert!(
            full.pixels
                .chunks_exact(4)
                .zip(tiled.pixels.chunks_exact(4))
                .all(|(left, right)| left[3] == right[3])
        );
    }

    #[test]
    fn spatial_filters_preserve_unclamped_constant_rgb_and_alpha() {
        let source_image = test_image(48, 32, |_, _| [2.0, -0.2, 0.1, 0.37]);
        let build_reference = || {
            let mut graph = Graph::new();
            let source = graph.decoded_for_test(source_image.clone());
            let adjusted = graph.exposure(source, -2.0).unwrap();
            let output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
            (graph, output)
        };
        let (reference_graph, reference_output) = build_reference();
        let reference = Engine::new()
            .unwrap()
            .render(&reference_graph, reference_output, None)
            .unwrap();

        for (label, build) in [
            (
                "gaussian blur",
                Box::new(|graph: &mut Graph, source| {
                    graph
                        .gaussian_blur(source, GaussianBlurSettings { sigma: 0.015 })
                        .unwrap()
                }) as Box<dyn Fn(&mut Graph, NodeId) -> NodeId>,
            ),
            (
                "local contrast",
                Box::new(|graph: &mut Graph, source| {
                    graph
                        .local_contrast(
                            source,
                            LocalContrastSettings {
                                amount: 0.6,
                                sigma: 0.008,
                            },
                        )
                        .unwrap()
                }),
            ),
            (
                "edge-aware denoise",
                Box::new(|graph: &mut Graph, source| {
                    graph
                        .edge_aware_denoise(
                            source,
                            EdgeAwareDenoiseSettings {
                                amount: 1.0,
                                sigma: 0.0005,
                            },
                        )
                        .unwrap()
                }),
            ),
        ] {
            let mut graph = Graph::new();
            let source = graph.decoded_for_test(source_image.clone());
            let filtered = build(&mut graph, source);
            let adjusted = graph.exposure(filtered, -2.0).unwrap();
            let output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
            let frame = Engine::new().unwrap().render(&graph, output, None).unwrap();
            assert!(max_channel_difference(&reference, &frame) <= 1, "{label}");
            assert!(
                reference
                    .pixels
                    .chunks_exact(4)
                    .zip(frame.pixels.chunks_exact(4))
                    .all(|(expected, actual)| expected[3] == actual[3]),
                "{label} changed alpha"
            );
        }
    }

    #[test]
    fn gaussian_blur_spreads_an_impulse_and_denoise_preserves_a_high_contrast_edge() {
        let engine = Engine::new().unwrap();
        let impulse_image = test_image(65, 65, |x, y| {
            if x == 32 && y == 32 {
                [0.5, 0.1, 0.02, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let mut impulse_graph = Graph::new();
        let impulse_source = impulse_graph.decoded_for_test(impulse_image);
        let impulse = impulse_graph
            .gaussian_blur(impulse_source, GaussianBlurSettings { sigma: 0.015 })
            .unwrap();
        let impulse_output = impulse_graph.output(impulse, ColorSpace::Srgb).unwrap();
        let impulse = engine.render(&impulse_graph, impulse_output, None).unwrap();
        assert!(channel_sum(pixel(&impulse, 32, 32)) > 0);
        assert_eq!(pixel(&impulse, 31, 32), pixel(&impulse, 33, 32));
        assert!(channel_sum(pixel(&impulse, 30, 32)) > 0);
        assert_eq!(pixel(&impulse, 0, 0), [0, 0, 0, 255]);

        let edge_image = test_image(32, 32, |x, _| {
            let value = if x < 16 { 0.1 } else { 0.8 };
            [value, value, value, 1.0]
        });
        let mut edge_graph = Graph::new();
        let edge_source = edge_graph.decoded_for_test(edge_image.clone());
        let denoised = edge_graph
            .edge_aware_denoise(
                edge_source,
                EdgeAwareDenoiseSettings {
                    amount: 1.0,
                    sigma: 0.001,
                },
            )
            .unwrap();
        let denoised_output = edge_graph.output(denoised, ColorSpace::Srgb).unwrap();
        let denoised = engine.render(&edge_graph, denoised_output, None).unwrap();

        let mut reference_graph = Graph::new();
        let reference_source = reference_graph.decoded_for_test(edge_image);
        let reference_output = reference_graph
            .output(reference_source, ColorSpace::Srgb)
            .unwrap();
        let reference = engine
            .render(&reference_graph, reference_output, None)
            .unwrap();
        assert!(max_channel_difference(&reference, &denoised) <= 1);
    }

    #[test]
    fn spatial_filters_reject_nonfinite_and_out_of_range_parameters() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(16, 12).unwrap();
        assert!(
            graph
                .gaussian_blur(source, GaussianBlurSettings { sigma: f32::NAN },)
                .is_err()
        );
        assert!(
            graph
                .gaussian_blur(source, GaussianBlurSettings { sigma: 0.021 },)
                .is_err()
        );
        assert!(
            graph
                .local_contrast(
                    source,
                    LocalContrastSettings {
                        amount: 1.1,
                        sigma: 0.01,
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .edge_aware_denoise(
                    source,
                    EdgeAwareDenoiseSettings {
                        amount: -0.1,
                        sigma: 0.0005,
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .edge_aware_denoise(
                    source,
                    EdgeAwareDenoiseSettings {
                        amount: 0.5,
                        sigma: 0.0011,
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn geometry_nodes_create_frames_and_render_at_definition_dimensions() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(64, 48).unwrap();

        let crop_identity = graph.crop(source, CropSettings::identity()).unwrap();
        let crop = graph
            .crop(
                source,
                CropSettings {
                    x: 0.25,
                    y: 0.25,
                    width: 0.5,
                    height: 0.5,
                },
            )
            .unwrap();
        let rotate = graph
            .rotate(source, RotateSettings { degrees: 90.0 })
            .unwrap();
        let scale = graph
            .scale(
                source,
                ScaleSettings {
                    width: 32,
                    height: 24,
                },
            )
            .unwrap();
        assert_eq!(graph.image_dimensions(crop_identity).unwrap(), (64, 48));
        assert_eq!(graph.image_dimensions(crop).unwrap(), (32, 24));
        assert_eq!(graph.image_dimensions(rotate).unwrap(), (48, 64));
        assert_eq!(graph.image_dimensions(scale).unwrap(), (32, 24));
        assert_eq!(graph.image_frame(crop_identity), None);
        assert_eq!(graph.image_frame(crop), Some(crop));

        let tiled_engine = Engine::with_memory_budget(16 * 1024).unwrap();
        for node in [crop_identity, crop, rotate, scale] {
            let output = graph.output(node, ColorSpace::Srgb).unwrap();
            let full = engine.render(&graph, output, None).unwrap();
            let tiled = tiled_engine.render(&graph, output, None).unwrap();
            assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
            assert!(max_channel_difference(&full, &tiled) <= 1);
        }
    }

    #[test]
    fn geometry_crop_preview_keeps_source_detail_and_rotate_scale_match_tiles() {
        let source_image = test_image(128, 96, |x, y| {
            let checker = ((x / 4 + y / 4) & 1) as f32;
            [
                checker * 1.4 - 0.1,
                (x as f32 / 127.0) * 0.8,
                (y as f32 / 95.0) * 0.6,
                0.37,
            ]
        });
        let crop_settings = CropSettings {
            x: 0.1,
            y: 0.2,
            width: 0.6,
            height: 0.5,
        };
        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let crop = graph.crop(source, crop_settings).unwrap();
        let rotate = graph
            .rotate(crop, RotateSettings { degrees: 17.5 })
            .unwrap();
        let scale = graph
            .scale(
                rotate,
                ScaleSettings {
                    width: 41,
                    height: 29,
                },
            )
            .unwrap();
        let crop_output = graph.output(crop, ColorSpace::Srgb).unwrap();
        let scale_output = graph.output(scale, ColorSpace::Srgb).unwrap();

        let engine = Engine::new().unwrap();
        let full_crop = engine.render(&graph, crop_output, None).unwrap();
        assert_eq!(full_crop.diagnostics().definition_width, 77);
        assert_eq!(full_crop.diagnostics().definition_height, 48);
        assert!(full_crop.pixels.chunks_exact(4).all(|pixel| pixel[3] > 0));

        let preview = engine.render(&graph, crop_output, Some(32)).unwrap();
        assert_eq!((preview.width(), preview.height()), (32, 20));
        assert!(preview.pixels.chunks_exact(4).any(|pixel| pixel[0] > 128));
        assert_eq!(
            preview.diagnostics().resampling_policy,
            ResamplingPolicy::AreaAverage
        );

        let full_scale = engine.render(&graph, scale_output, None).unwrap();
        let tiled_engine = Engine::with_memory_budget(40 * 1024).unwrap();
        let tiled_scale = tiled_engine.render(&graph, scale_output, None).unwrap();
        assert_eq!(
            tiled_scale.diagnostics().execution_mode,
            ExecutionMode::Tiled
        );
        assert!(max_channel_difference(&full_scale, &tiled_scale) <= 1);
        assert!(
            full_scale
                .pixels
                .chunks_exact(4)
                .zip(tiled_scale.pixels.chunks_exact(4))
                .all(|(left, right)| left[3] == right[3])
        );

        let mut rotate_graph = Graph::new();
        let source = rotate_graph.decoded_for_test(test_image(4, 2, |x, y| {
            [x as f32 / 4.0, y as f32, 0.5, 0.25]
        }));
        let rotated = rotate_graph
            .rotate(source, RotateSettings { degrees: 90.0 })
            .unwrap();
        let direct_output = rotate_graph.output(source, ColorSpace::Srgb).unwrap();
        let rotated_output = rotate_graph.output(rotated, ColorSpace::Srgb).unwrap();
        let direct = engine.render(&rotate_graph, direct_output, None).unwrap();
        let rotated = engine.render(&rotate_graph, rotated_output, None).unwrap();
        assert_eq!((rotated.width(), rotated.height()), (2, 4));
        assert_eq!(pixel(&rotated, 1, 0), pixel(&direct, 0, 0));
        assert_eq!(pixel(&rotated, 1, 3), pixel(&direct, 3, 0));
        assert_eq!(pixel(&rotated, 0, 0), pixel(&direct, 0, 1));
        assert_eq!(pixel(&rotated, 0, 3), pixel(&direct, 3, 1));
    }

    #[test]
    fn geometry_upstream_halo_matches_full_frame_and_tiles() {
        let source_image = test_image(64, 48, |x, y| {
            let value = ((x * 13 + y * 7) % 97) as f32 / 96.0;
            [
                value,
                (1.0 - value) * 0.7,
                value * 0.2,
                (x as f32 + y as f32) / 112.0,
            ]
        });

        let mut graph = Graph::new();
        let source = graph.decoded_for_test(source_image);
        let blurred = graph
            .gaussian_blur(source, GaussianBlurSettings { sigma: 0.02 })
            .unwrap();
        let cropped = graph
            .crop(
                blurred,
                CropSettings {
                    x: 0.25,
                    y: 0.25,
                    width: 0.5,
                    height: 0.5,
                },
            )
            .unwrap();
        let output = graph.output(cropped, ColorSpace::Srgb).unwrap();
        let full = Engine::new().unwrap().render(&graph, output, None).unwrap();
        let tiled = Engine::with_memory_budget(64 * 1024)
            .unwrap()
            .render(&graph, output, None)
            .unwrap();
        assert_eq!(full.diagnostics().execution_mode, ExecutionMode::FullFrame);
        assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert!(max_channel_difference(&full, &tiled) <= 1);
    }

    #[test]
    fn geometry_rotation_has_transparent_corners_and_scale_preserves_unclamped_rgba() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(24, 18).unwrap();
        let rotated = graph
            .rotate(source, RotateSettings { degrees: 45.0 })
            .unwrap();
        let output = graph.output(rotated, ColorSpace::Srgb).unwrap();
        let frame = engine.render(&graph, output, None).unwrap();
        assert_eq!((frame.width(), frame.height()), (30, 30));
        assert_eq!(pixel(&frame, 0, 0)[3], 0);
        assert_eq!(pixel(&frame, 29, 0)[3], 0);
        assert!(pixel(&frame, 15, 15)[3] > 0);

        let constant = test_image(24, 18, |_, _| [2.0, -0.2, 0.1, 0.37]);
        let build = |scaled: bool| {
            let mut graph = Graph::new();
            let source = graph.decoded_for_test(constant.clone());
            let image = if scaled {
                graph
                    .scale(
                        source,
                        ScaleSettings {
                            width: 12,
                            height: 9,
                        },
                    )
                    .unwrap()
            } else {
                source
            };
            let adjusted = graph.exposure(image, -2.0).unwrap();
            let output = graph.output(adjusted, ColorSpace::Srgb).unwrap();
            (graph, output)
        };
        let (reference_graph, reference_output) = build(false);
        let (scaled_graph, scaled_output) = build(true);
        let reference = engine
            .render(&reference_graph, reference_output, None)
            .unwrap();
        let scaled = engine.render(&scaled_graph, scaled_output, None).unwrap();
        assert!(max_channel_difference(&reference, &scaled) <= 1);
        assert_eq!(
            reference.pixels.chunks_exact(4).next().unwrap()[3],
            scaled.pixels.chunks_exact(4).next().unwrap()[3]
        );
    }

    #[test]
    fn geometry_rejects_invalid_parameters_and_reverse_frame_transforms() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(32, 24).unwrap();
        assert!(
            graph
                .crop(
                    source,
                    CropSettings {
                        x: 0.9,
                        y: 0.0,
                        width: 0.2,
                        height: 1.0,
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .crop(
                    source,
                    CropSettings {
                        x: 0.0,
                        y: 0.0,
                        width: 0.0,
                        height: 1.0,
                    },
                )
                .is_err()
        );
        assert!(
            graph
                .rotate(source, RotateSettings { degrees: 181.0 },)
                .is_err()
        );
        assert!(
            graph
                .scale(
                    source,
                    ScaleSettings {
                        width: 0,
                        height: 24,
                    },
                )
                .is_err()
        );

        let crop = graph
            .crop(
                source,
                CropSettings {
                    x: 0.25,
                    y: 0.25,
                    width: 0.5,
                    height: 0.5,
                },
            )
            .unwrap();
        let cropped_mask = graph
            .radial_mask(
                crop,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.4,
                    radius_y: 0.4,
                    feather: 0.2,
                },
            )
            .unwrap();
        assert!(graph.transform_mask(cropped_mask, source).is_err());

        let reshaped = graph
            .scale(
                crop,
                ScaleSettings {
                    width: 64,
                    height: 48,
                },
            )
            .unwrap();
        let source_mask = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.4,
                    radius_y: 0.4,
                    feather: 0.2,
                },
            )
            .unwrap();
        let reshaped_adjusted = graph.exposure(reshaped, 0.5).unwrap();
        assert!(
            graph
                .blend(reshaped, reshaped_adjusted, source_mask)
                .is_err()
        );
    }

    #[test]
    fn geometry_parameters_invalidate_node_hashes_and_cached_outputs() {
        let engine = Engine::new().unwrap();
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(64, 48).unwrap();
        let first = graph
            .crop(
                source,
                CropSettings {
                    x: 0.0,
                    y: 0.0,
                    width: 0.5,
                    height: 1.0,
                },
            )
            .unwrap();
        let second = graph
            .crop(
                source,
                CropSettings {
                    x: 0.5,
                    y: 0.0,
                    width: 0.5,
                    height: 1.0,
                },
            )
            .unwrap();
        assert_ne!(
            graph.node_hash(first).unwrap(),
            graph.node_hash(second).unwrap()
        );
        let first_output = graph
            .output_named(first, ColorSpace::Srgb, "first")
            .unwrap();
        let second_output = graph
            .output_named(second, ColorSpace::Srgb, "second")
            .unwrap();
        let first_frame = engine.render(&graph, first_output, None).unwrap();
        let second_frame = engine.render(&graph, second_output, None).unwrap();
        assert_ne!(first_frame.pixels, second_frame.pixels);
        let repeated = engine.render(&graph, first_output, None).unwrap();
        assert_eq!(repeated.pixels, first_frame.pixels);
        assert!(repeated.diagnostics().cache_hits > 0);
    }

    #[test]
    fn explicit_mask_transform_matches_crop_then_blend_and_round_trips() {
        let crop_settings = CropSettings {
            x: 0.25,
            y: 0.0,
            width: 0.5,
            height: 1.0,
        };

        let mut source_graph = Graph::new();
        let source = source_graph.synthetic_pattern(64, 48).unwrap();
        let mask = source_graph
            .linear_gradient_mask(
                source,
                LinearGradientMaskSettings {
                    start_x: 0.2,
                    start_y: 0.5,
                    end_x: 0.9,
                    end_y: 0.5,
                },
            )
            .unwrap();
        let adjusted = source_graph.exposure(source, 1.2).unwrap();
        let full_blend = source_graph.blend(source, adjusted, mask).unwrap();
        let full_crop = source_graph.crop(full_blend, crop_settings).unwrap();
        let full_rotate = source_graph
            .rotate(full_crop, RotateSettings { degrees: 17.0 })
            .unwrap();
        let full_scale = source_graph
            .scale(
                full_rotate,
                ScaleSettings {
                    width: 18,
                    height: 14,
                },
            )
            .unwrap();
        let expected_output = source_graph.output(full_scale, ColorSpace::Srgb).unwrap();

        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(64, 48).unwrap();
        let crop = graph.crop(source, crop_settings).unwrap();
        let rotate = graph
            .rotate(crop, RotateSettings { degrees: 17.0 })
            .unwrap();
        let scale = graph
            .scale(
                rotate,
                ScaleSettings {
                    width: 18,
                    height: 14,
                },
            )
            .unwrap();
        let mask = graph
            .linear_gradient_mask(
                source,
                LinearGradientMaskSettings {
                    start_x: 0.2,
                    start_y: 0.5,
                    end_x: 0.9,
                    end_y: 0.5,
                },
            )
            .unwrap();
        let adjusted = graph.exposure(scale, 1.2).unwrap();
        assert!(graph.blend(scale, adjusted, mask).is_err());
        let transformed = graph.transform_mask(mask, scale).unwrap();
        let blended = graph.blend(scale, adjusted, transformed).unwrap();
        let output = graph.output(blended, ColorSpace::Srgb).unwrap();

        let engine = Engine::new().unwrap();
        let expected = engine.render(&source_graph, expected_output, None).unwrap();
        let actual = engine.render(&graph, output, None).unwrap();
        let difference = max_channel_difference(&expected, &actual);
        if difference > 2 {
            let (index, left, right, _) = expected
                .pixels
                .chunks_exact(4)
                .zip(actual.pixels.chunks_exact(4))
                .enumerate()
                .map(|(index, (left, right))| {
                    let difference = (0..3)
                        .map(|channel| left[channel].abs_diff(right[channel]))
                        .max()
                        .unwrap();
                    (index, left, right, difference)
                })
                .max_by_key(|(_, _, _, difference)| *difference)
                .unwrap();
            panic!(
                "mask transform differs by {difference} at {index}: {:?} vs {:?}",
                left, right
            );
        }
        assert_eq!(actual.width(), 18);

        let json = graph.canonical_bytes().unwrap();
        let loaded = Graph::from_json(&json, &[], &[]).unwrap();
        assert_eq!(loaded.canonical_bytes().unwrap(), json);
        assert_eq!(loaded.output_names(), graph.output_names());
    }

    #[test]
    fn imported_raster_mask_serializes_binds_and_resamples_on_preview() {
        let coverage = (0..64 * 48)
            .map(|index| {
                let x = index % 64;
                if x < 32 { 0.0 } else { 1.0 }
            })
            .collect();
        let mask = RasterMask::for_test(64, 48, MaskInterpretation::Grayscale, coverage);
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(64, 48).unwrap();
        let imported = graph.import_mask(source, &mask).unwrap();
        let adjusted = graph.exposure(source, 1.0).unwrap();
        let blended = graph.blend(source, adjusted, imported).unwrap();
        let output = graph.output(blended, ColorSpace::Srgb).unwrap();

        let engine = Engine::new().unwrap();
        let frame = engine.render(&graph, output, None).unwrap();
        assert!(pixel(&frame, 8, 8)[..3].iter().all(|value| *value < 128));
        assert!(pixel(&frame, 56, 8)[..3].iter().all(|value| *value >= 128));
        let preview = engine.render(&graph, output, Some(32)).unwrap();
        assert_eq!((preview.width(), preview.height()), (32, 24));
        assert!(pixel(&preview, 4, 4)[..3].iter().all(|value| *value < 128));
        assert!(
            pixel(&preview, 28, 4)[..3]
                .iter()
                .all(|value| *value >= 128)
        );
        let tiled_engine = Engine::with_memory_budget(32 * 1024).unwrap();
        let tiled = tiled_engine.render(&graph, output, None).unwrap();
        assert_eq!(tiled.diagnostics().execution_mode, ExecutionMode::Tiled);
        assert!(max_channel_difference(&frame, &tiled) <= 1);

        let crop = graph
            .crop(
                source,
                CropSettings {
                    x: 0.25,
                    y: 0.0,
                    width: 0.5,
                    height: 1.0,
                },
            )
            .unwrap();
        let transformed = graph.transform_mask(imported, crop).unwrap();
        let crop_adjusted = graph.exposure(crop, 1.0).unwrap();
        let crop_blended = graph.blend(crop, crop_adjusted, transformed).unwrap();
        graph
            .output_named(crop_blended, ColorSpace::Srgb, "geometry")
            .unwrap();
        let reshaped = graph
            .scale(
                crop,
                ScaleSettings {
                    width: 64,
                    height: 48,
                },
            )
            .unwrap();
        assert!(graph.import_mask(reshaped, &mask).is_err());

        let json = graph.canonical_bytes().unwrap();
        let loaded =
            Graph::from_json_with_masks(&json, &[], &[], std::slice::from_ref(&mask)).unwrap();
        assert_eq!(loaded.canonical_bytes().unwrap(), json);
        let loaded_geometry = loaded.output_handle("geometry").unwrap();
        let loaded_frame = engine.render(&loaded, loaded_geometry, None).unwrap();
        assert_eq!((loaded_frame.width(), loaded_frame.height()), (32, 48));
        assert!(Graph::from_json(&json, &[], &[]).is_err());
        let mismatched = graph.synthetic_pattern(32, 24).unwrap();
        assert!(graph.import_mask(mismatched, &mask).is_err());
    }
}
