use std::collections::BTreeMap;
use std::sync::Arc;

use crate::Photo;
use crate::geometry::{
    Affine2, CropSettings, RotateSettings, ScaleSettings, crop_affine, crop_pixels, rotate_affine,
    rotate_dimensions, scale_affine, scale_dimensions,
};
use crate::lut::{Lut, LutDimension};
use crate::raw::SourceIdentity;
use crate::source::Image;
use crate::{Error, Result};

pub type NodeId = u32;
pub const MAX_TONE_CURVE_POINTS: usize = 16;
pub const MAX_RGB_CURVE_POINTS: usize = 32;
pub const HUE_BAND_COUNT: usize = 8;
pub const DEFAULT_BLACK_WHITE_MIX_WEIGHTS: [f32; 3] = [0.2627, 0.677998, 0.059302];
pub const MAX_BRUSH_STROKES: usize = 256;
pub const MAX_BRUSH_POINTS: usize = 4096;
pub const MAX_MASK_BLUR_SIGMA: f32 = 0.02;
pub const MAX_SPATIAL_SIGMA: f32 = 0.02;
pub const MAX_EDGE_DENOISE_SIGMA: f32 = 0.001;
pub const BUILTIN_COLOR_PROFILE: &str = "calotype-builtin-matrix-shaper";
pub const BUILTIN_COLOR_PROFILE_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ToneZone {
    Blacks,
    Shadows,
    Highlights,
    Whites,
}

impl ToneZone {
    pub fn name(self) -> &'static str {
        match self {
            Self::Blacks => "blacks",
            Self::Shadows => "shadows",
            Self::Highlights => "highlights",
            Self::Whites => "whites",
        }
    }

    pub(crate) fn shader_id(self) -> u32 {
        match self {
            Self::Blacks => 0,
            Self::Shadows => 1,
            Self::Highlights => 2,
            Self::Whites => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaskId(NodeId);

impl MaskId {
    pub(crate) fn node_id(self) -> NodeId {
        self.0
    }

    pub(crate) fn from_node_id(id: NodeId) -> Self {
        Self(id)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SelectiveColorSettings {
    pub hue: f32,
    pub hue_range: f32,
    pub feather: f32,
    pub hue_shift: f32,
    pub saturation_shift: f32,
    pub lightness_shift: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct BlackWhitePointSettings {
    pub black_point: f32,
    pub white_point: f32,
}

#[derive(Clone, Debug)]
pub struct RgbCurveSettings {
    pub red: Vec<(f32, f32)>,
    pub green: Vec<(f32, f32)>,
    pub blue: Vec<(f32, f32)>,
}

impl RgbCurveSettings {
    pub fn identity() -> Self {
        Self {
            red: vec![(0.0, 0.0), (1.0, 1.0)],
            green: vec![(0.0, 0.0), (1.0, 1.0)],
            blue: vec![(0.0, 0.0), (1.0, 1.0)],
        }
    }

    pub fn is_identity(&self) -> bool {
        is_identity_rgb_curve(&self.red)
            && is_identity_rgb_curve(&self.green)
            && is_identity_rgb_curve(&self.blue)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OklchAdjustSettings {
    pub hue_shift: f32,
    pub chroma_scale: f32,
    pub lightness_offset: f32,
}

impl OklchAdjustSettings {
    pub fn identity() -> Self {
        Self {
            hue_shift: 0.0,
            chroma_scale: 1.0,
            lightness_offset: 0.0,
        }
    }

    pub fn is_identity(self) -> bool {
        self.hue_shift == 0.0 && self.chroma_scale == 1.0 && self.lightness_offset == 0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueBandSettings {
    pub hue_shift: f32,
    pub chroma_scale: f32,
    pub lightness_offset: f32,
}

impl HueBandSettings {
    pub fn identity() -> Self {
        Self {
            hue_shift: 0.0,
            chroma_scale: 1.0,
            lightness_offset: 0.0,
        }
    }

    pub fn is_identity(self) -> bool {
        self.hue_shift == 0.0 && self.chroma_scale == 1.0 && self.lightness_offset == 0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlackWhiteMixSettings {
    pub weights: [f32; 3],
}

impl Default for BlackWhiteMixSettings {
    fn default() -> Self {
        Self {
            weights: DEFAULT_BLACK_WHITE_MIX_WEIGHTS,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ColorWheelSettings {
    pub hue: f32,
    pub strength: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ThreeWayGradeSettings {
    pub shadows: ColorWheelSettings,
    pub midtones: ColorWheelSettings,
    pub highlights: ColorWheelSettings,
}

#[derive(Clone, Copy, Debug)]
pub struct LuminanceRangeMaskSettings {
    pub low_ev: f32,
    pub high_ev: f32,
    pub feather_ev: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct LinearGradientMaskSettings {
    pub start_x: f32,
    pub start_y: f32,
    pub end_x: f32,
    pub end_y: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct RadialMaskSettings {
    pub center_x: f32,
    pub center_y: f32,
    pub radius_x: f32,
    pub radius_y: f32,
    pub feather: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ColorRangeMaskSettings {
    pub hue: f32,
    pub hue_range: f32,
    pub hue_feather: f32,
    pub low_ev: f32,
    pub high_ev: f32,
    pub feather_ev: f32,
    pub chroma_min: f32,
    pub chroma_max: f32,
    pub chroma_feather: f32,
}

#[derive(Clone, Debug)]
pub struct BrushStroke {
    pub points: Vec<[f32; 2]>,
    pub radius: f32,
    pub hardness: f32,
    pub flow: f32,
    pub erase: bool,
}

#[derive(Clone, Debug, Default)]
pub struct BrushMaskSettings {
    pub strokes: Vec<BrushStroke>,
}

#[derive(Clone, Copy, Debug)]
pub struct MaskBlurSettings {
    pub sigma: f32,
}

impl MaskBlurSettings {
    pub(crate) fn radius(self, execution: (u32, u32)) -> u32 {
        let sigma_pixels = self.sigma * execution.0.min(execution.1) as f32;
        if sigma_pixels == 0.0 {
            0
        } else {
            (3.0 * sigma_pixels).ceil().max(1.0) as u32
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianBlurSettings {
    pub sigma: f32,
}

impl GaussianBlurSettings {
    pub fn identity() -> Self {
        Self { sigma: 0.0 }
    }

    pub fn is_identity(self) -> bool {
        self.sigma == 0.0
    }

    pub(crate) fn radius(self, execution: (u32, u32)) -> u32 {
        spatial_radius(self.sigma, execution)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalContrastSettings {
    pub amount: f32,
    pub sigma: f32,
}

impl LocalContrastSettings {
    pub fn identity() -> Self {
        Self {
            amount: 0.0,
            sigma: 0.01,
        }
    }

    pub fn is_identity(self) -> bool {
        self.amount == 0.0
    }

    pub(crate) fn radius(self, execution: (u32, u32)) -> u32 {
        spatial_radius(self.sigma, execution)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeAwareDenoiseSettings {
    pub amount: f32,
    pub sigma: f32,
}

impl EdgeAwareDenoiseSettings {
    pub fn identity() -> Self {
        Self {
            amount: 0.0,
            sigma: 0.0005,
        }
    }

    pub fn is_identity(self) -> bool {
        self.amount == 0.0
    }

    pub(crate) fn radius(self, execution: (u32, u32)) -> u32 {
        spatial_radius(self.sigma, execution)
    }
}

fn spatial_radius(sigma: f32, execution: (u32, u32)) -> u32 {
    let sigma_pixels = sigma * execution.0.min(execution.1) as f32;
    if sigma_pixels == 0.0 {
        0
    } else {
        (3.0 * sigma_pixels).ceil().max(1.0) as u32
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaskCombineOp {
    Add,
    Multiply,
    Subtract,
}

impl MaskCombineOp {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "add" => Ok(Self::Add),
            "multiply" => Ok(Self::Multiply),
            "subtract" => Ok(Self::Subtract),
            _ => Err(Error::graph(format!(
                "unsupported mask combine operation {value:?}; available: add, multiply, subtract"
            ))),
        }
    }

    pub(crate) fn shader_id(self) -> u32 {
        match self {
            Self::Add => 0,
            Self::Multiply => 1,
            Self::Subtract => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ColorSpace {
    Rec2020Linear,
    SrgbLinear,
    DisplayP3Linear,
    Srgb,
    DisplayP3,
}

impl ColorSpace {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "rec2020-linear" => Ok(Self::Rec2020Linear),
            "srgb-linear" => Ok(Self::SrgbLinear),
            "display-p3-linear" => Ok(Self::DisplayP3Linear),
            "srgb" => Ok(Self::Srgb),
            "display-p3" => Ok(Self::DisplayP3),
            _ => Err(Error::graph(format!(
                "unsupported color space {value:?}; available: rec2020-linear, srgb-linear, display-p3-linear, srgb, display-p3"
            ))),
        }
    }

    pub fn parse_output(value: &str) -> Result<Self> {
        match value {
            "srgb" => Ok(Self::Srgb),
            "display-p3" => Ok(Self::DisplayP3),
            _ => Err(Error::graph(format!(
                "unsupported output color space {value:?}; available: srgb, display-p3"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Rec2020Linear => "rec2020-linear",
            Self::SrgbLinear => "srgb-linear",
            Self::DisplayP3Linear => "display-p3-linear",
            Self::Srgb => "srgb",
            Self::DisplayP3 => "display-p3",
        }
    }

    pub fn is_encoded(self) -> bool {
        matches!(self, Self::Srgb | Self::DisplayP3)
    }

    pub fn linear(self) -> Self {
        match self {
            Self::Rec2020Linear | Self::SrgbLinear | Self::DisplayP3Linear => self,
            Self::Srgb => Self::SrgbLinear,
            Self::DisplayP3 => Self::DisplayP3Linear,
        }
    }

    pub fn output(self) -> Result<Self> {
        if self.is_encoded() {
            Ok(self)
        } else {
            Err(Error::graph(format!(
                "output color space must be srgb or display-p3, got {:?}",
                self.name()
            )))
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlendMode {
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    Add,
    Difference,
}

impl BlendMode {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "normal" => Ok(Self::Normal),
            "multiply" => Ok(Self::Multiply),
            "screen" => Ok(Self::Screen),
            "overlay" => Ok(Self::Overlay),
            "darken" => Ok(Self::Darken),
            "lighten" => Ok(Self::Lighten),
            "add" => Ok(Self::Add),
            "difference" => Ok(Self::Difference),
            _ => Err(Error::graph(format!(
                "unsupported blend mode {value:?}; available: normal, multiply, screen, overlay, darken, lighten, add, difference"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Multiply => "multiply",
            Self::Screen => "screen",
            Self::Overlay => "overlay",
            Self::Darken => "darken",
            Self::Lighten => "lighten",
            Self::Add => "add",
            Self::Difference => "difference",
        }
    }

    pub(crate) fn shader_id(self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Multiply => 1,
            Self::Screen => 2,
            Self::Overlay => 3,
            Self::Darken => 4,
            Self::Lighten => 5,
            Self::Add => 6,
            Self::Difference => 7,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GamutMapping {
    Clip,
    Compress,
}

impl GamutMapping {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "clip" => Ok(Self::Clip),
            "compress" => Ok(Self::Compress),
            _ => Err(Error::graph(format!(
                "unsupported gamut mapping {value:?}; available: clip, compress"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Clip => "clip",
            Self::Compress => "compress",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DitherMode {
    None,
    Ordered8x8,
}

impl DitherMode {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "none" => Ok(Self::None),
            "ordered-8x8" => Ok(Self::Ordered8x8),
            _ => Err(Error::graph(format!(
                "unsupported dither mode {value:?}; available: none, ordered-8x8"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ordered8x8 => "ordered-8x8",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutputSettings {
    pub color_space: ColorSpace,
    pub gamut_mapping: GamutMapping,
    pub dither: DitherMode,
}

impl OutputSettings {
    pub fn new(color_space: ColorSpace) -> Result<Self> {
        Ok(Self {
            color_space: color_space.output()?,
            gamut_mapping: GamutMapping::Clip,
            dither: DitherMode::None,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Node {
    Synthetic {
        width: u32,
        height: u32,
    },
    Decoded {
        image: Arc<Image>,
        source: SourceIdentity,
    },
    Exposure {
        input: NodeId,
        ev: f32,
    },
    WhiteBalance {
        input: NodeId,
        temperature: f32,
        tint: f32,
    },
    Saturation {
        input: NodeId,
        amount: f32,
    },
    Contrast {
        input: NodeId,
        amount: f32,
    },
    LogToneCurve {
        input: NodeId,
        points: Vec<(f32, f32)>,
    },
    BlackWhitePoint {
        input: NodeId,
        settings: BlackWhitePointSettings,
    },
    ToneZone {
        input: NodeId,
        zone: ToneZone,
        amount: f32,
    },
    RgbCurve {
        input: NodeId,
        settings: RgbCurveSettings,
    },
    OklchAdjust {
        input: NodeId,
        settings: OklchAdjustSettings,
    },
    HueBands {
        input: NodeId,
        bands: [HueBandSettings; HUE_BAND_COUNT],
    },
    BlackWhiteMix {
        input: NodeId,
        settings: BlackWhiteMixSettings,
    },
    GaussianBlur {
        input: NodeId,
        settings: GaussianBlurSettings,
    },
    LocalContrast {
        input: NodeId,
        settings: LocalContrastSettings,
    },
    EdgeAwareDenoise {
        input: NodeId,
        settings: EdgeAwareDenoiseSettings,
    },
    Crop {
        input: NodeId,
        settings: CropSettings,
    },
    Rotate {
        input: NodeId,
        settings: RotateSettings,
    },
    Scale {
        input: NodeId,
        settings: ScaleSettings,
    },
    ThreeWayGrade {
        input: NodeId,
        settings: ThreeWayGradeSettings,
    },
    Blend {
        base: NodeId,
        adjusted: NodeId,
        mask: MaskId,
    },
    SelectiveColor {
        input: NodeId,
        settings: SelectiveColorSettings,
    },
    Scalar {
        value: f32,
    },
    LutResource {
        lut: Arc<Lut>,
    },
    Lut1d {
        input: NodeId,
        lut: NodeId,
    },
    Lut3d {
        input: NodeId,
        lut: NodeId,
    },
    ColorConvert {
        input: NodeId,
        source: ColorSpace,
        destination: ColorSpace,
    },
    Opacity {
        input: NodeId,
        opacity: NodeId,
    },
    Composite {
        base: NodeId,
        top: NodeId,
        mode: BlendMode,
        opacity: NodeId,
    },
    LuminanceRangeMask {
        input: NodeId,
        settings: LuminanceRangeMaskSettings,
    },
    LinearGradientMask {
        input: NodeId,
        settings: LinearGradientMaskSettings,
    },
    RadialMask {
        input: NodeId,
        settings: RadialMaskSettings,
    },
    ColorRangeMask {
        input: NodeId,
        settings: ColorRangeMaskSettings,
    },
    BrushMask {
        input: NodeId,
        settings: BrushMaskSettings,
    },
    RasterMask {
        frame: NodeId,
        mask: Arc<crate::RasterMask>,
    },
    MaskTransform {
        input: MaskId,
        target: NodeId,
    },
    MaskBlur {
        input: MaskId,
        settings: MaskBlurSettings,
    },
    MaskInvert {
        input: MaskId,
    },
    MaskCombine {
        left: MaskId,
        right: MaskId,
        operation: MaskCombineOp,
    },
    Output {
        input: NodeId,
        settings: OutputSettings,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResolutionSemantics {
    ScaleRelative,
    OutputEncoding,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HaloSemantics {
    None,
    Pixels(u32),
}

impl Node {
    pub(crate) fn is_image(&self) -> bool {
        matches!(
            self,
            Self::Synthetic { .. }
                | Self::Decoded { .. }
                | Self::Exposure { .. }
                | Self::WhiteBalance { .. }
                | Self::Saturation { .. }
                | Self::Contrast { .. }
                | Self::LogToneCurve { .. }
                | Self::BlackWhitePoint { .. }
                | Self::ToneZone { .. }
                | Self::RgbCurve { .. }
                | Self::OklchAdjust { .. }
                | Self::HueBands { .. }
                | Self::BlackWhiteMix { .. }
                | Self::GaussianBlur { .. }
                | Self::LocalContrast { .. }
                | Self::EdgeAwareDenoise { .. }
                | Self::Crop { .. }
                | Self::Rotate { .. }
                | Self::Scale { .. }
                | Self::ThreeWayGrade { .. }
                | Self::Blend { .. }
                | Self::SelectiveColor { .. }
                | Self::Lut1d { .. }
                | Self::Lut3d { .. }
                | Self::ColorConvert { .. }
                | Self::Opacity { .. }
                | Self::Composite { .. }
        )
    }

    pub(crate) fn resolution_semantics(&self) -> ResolutionSemantics {
        match self {
            Self::Output { .. } => ResolutionSemantics::OutputEncoding,
            _ => ResolutionSemantics::ScaleRelative,
        }
    }

    pub(crate) fn halo_semantics(&self, execution: (u32, u32)) -> HaloSemantics {
        match self {
            Self::MaskBlur { settings, .. } => HaloSemantics::Pixels(settings.radius(execution)),
            Self::GaussianBlur { settings, .. } => {
                HaloSemantics::Pixels(settings.radius(execution))
            }
            Self::LocalContrast { settings, .. } => {
                HaloSemantics::Pixels(settings.radius(execution))
            }
            Self::EdgeAwareDenoise { settings, .. } => {
                HaloSemantics::Pixels(settings.radius(execution))
            }
            _ => HaloSemantics::None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub(crate) nodes: Vec<Node>,
    pub(crate) outputs: BTreeMap<String, NodeId>,
    pub(crate) lut_nodes: BTreeMap<String, NodeId>,
    pub(crate) raster_mask_nodes: BTreeMap<String, NodeId>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn synthetic_pattern(&mut self, width: u32, height: u32) -> Result<NodeId> {
        if width == 0 || height == 0 {
            return Err(Error::graph("synthetic image dimensions must be positive"));
        }
        Ok(self.push(Node::Synthetic { width, height }))
    }

    pub fn source(&mut self, photo: &Photo) -> NodeId {
        self.push(Node::Decoded {
            image: photo.image(),
            source: photo.source_identity().clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn decoded_for_test(&mut self, image: Arc<Image>) -> NodeId {
        let source = SourceIdentity::for_test(image.id());
        self.push(Node::Decoded { image, source })
    }

    pub fn exposure(&mut self, input: NodeId, ev: f32) -> Result<NodeId> {
        self.require_working_image(input)?;
        if !ev.is_finite() {
            return Err(Error::graph("exposure EV must be finite"));
        }
        Ok(self.push(Node::Exposure { input, ev }))
    }

    pub fn white_balance(&mut self, input: NodeId, temperature: f32, tint: f32) -> Result<NodeId> {
        self.require_working_image(input)?;
        if !temperature.is_finite() || !(2000.0..=25000.0).contains(&temperature) {
            return Err(Error::graph(
                "white-balance temperature must be between 2000 and 25000 kelvin",
            ));
        }
        if !tint.is_finite() || !(-100.0..=100.0).contains(&tint) {
            return Err(Error::graph(
                "white-balance tint must be between -100 and 100",
            ));
        }
        Ok(self.push(Node::WhiteBalance {
            input,
            temperature,
            tint,
        }))
    }

    pub fn saturation(&mut self, input: NodeId, amount: f32) -> Result<NodeId> {
        self.require_working_image(input)?;
        if !amount.is_finite() || !(0.0..=4.0).contains(&amount) {
            return Err(Error::graph("saturation amount must be between 0 and 4"));
        }
        Ok(self.push(Node::Saturation { input, amount }))
    }

    pub fn contrast(&mut self, input: NodeId, amount: f32) -> Result<NodeId> {
        self.require_working_image(input)?;
        if !amount.is_finite() || !(-1.0..=1.0).contains(&amount) {
            return Err(Error::graph("contrast amount must be between -1 and 1"));
        }
        Ok(self.push(Node::Contrast { input, amount }))
    }

    pub fn log_tone_curve(&mut self, input: NodeId, points: Vec<(f32, f32)>) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_tone_curve(&points)?;
        Ok(self.push(Node::LogToneCurve { input, points }))
    }

    pub fn black_white_point(
        &mut self,
        input: NodeId,
        settings: BlackWhitePointSettings,
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_black_white_point(settings)?;
        Ok(self.push(Node::BlackWhitePoint { input, settings }))
    }

    pub fn tone_zone(&mut self, input: NodeId, zone: ToneZone, amount: f32) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_tone_zone_amount(amount)?;
        Ok(self.push(Node::ToneZone {
            input,
            zone,
            amount,
        }))
    }

    pub fn shadows(&mut self, input: NodeId, amount: f32) -> Result<NodeId> {
        self.tone_zone(input, ToneZone::Shadows, amount)
    }

    pub fn highlights(&mut self, input: NodeId, amount: f32) -> Result<NodeId> {
        self.tone_zone(input, ToneZone::Highlights, amount)
    }

    pub fn whites(&mut self, input: NodeId, amount: f32) -> Result<NodeId> {
        self.tone_zone(input, ToneZone::Whites, amount)
    }

    pub fn blacks(&mut self, input: NodeId, amount: f32) -> Result<NodeId> {
        self.tone_zone(input, ToneZone::Blacks, amount)
    }

    pub fn rgb_curve(&mut self, input: NodeId, settings: RgbCurveSettings) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_rgb_curve(&settings.red, "red")?;
        validate_rgb_curve(&settings.green, "green")?;
        validate_rgb_curve(&settings.blue, "blue")?;
        Ok(self.push(Node::RgbCurve { input, settings }))
    }

    pub fn oklch_adjust(&mut self, input: NodeId, settings: OklchAdjustSettings) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_oklch_adjust(settings)?;
        Ok(self.push(Node::OklchAdjust { input, settings }))
    }

    pub fn hue_bands(
        &mut self,
        input: NodeId,
        bands: [HueBandSettings; HUE_BAND_COUNT],
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        for (index, band) in bands.iter().enumerate() {
            validate_hue_band(*band, index)?;
        }
        Ok(self.push(Node::HueBands { input, bands }))
    }

    pub fn black_white_mix(
        &mut self,
        input: NodeId,
        settings: BlackWhiteMixSettings,
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        Ok(self.push(Node::BlackWhiteMix {
            input,
            settings: normalize_black_white_mix(settings)?,
        }))
    }

    pub fn gaussian_blur(
        &mut self,
        input: NodeId,
        settings: GaussianBlurSettings,
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_gaussian_blur(settings)?;
        Ok(self.push(Node::GaussianBlur { input, settings }))
    }

    pub fn local_contrast(
        &mut self,
        input: NodeId,
        settings: LocalContrastSettings,
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_local_contrast(settings)?;
        Ok(self.push(Node::LocalContrast { input, settings }))
    }

    pub fn edge_aware_denoise(
        &mut self,
        input: NodeId,
        settings: EdgeAwareDenoiseSettings,
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_edge_aware_denoise(settings)?;
        Ok(self.push(Node::EdgeAwareDenoise { input, settings }))
    }

    pub fn crop(&mut self, input: NodeId, settings: CropSettings) -> Result<NodeId> {
        self.require_working_image(input)?;
        crop_pixels(self.image_dimensions(input)?, settings)?;
        if settings.is_identity() {
            return Ok(input);
        }
        Ok(self.push(Node::Crop { input, settings }))
    }

    pub fn rotate(&mut self, input: NodeId, settings: RotateSettings) -> Result<NodeId> {
        self.require_working_image(input)?;
        rotate_dimensions(self.image_dimensions(input)?, settings.degrees)?;
        if settings.is_identity() {
            return Ok(input);
        }
        Ok(self.push(Node::Rotate { input, settings }))
    }

    pub fn scale(&mut self, input: NodeId, settings: ScaleSettings) -> Result<NodeId> {
        self.require_working_image(input)?;
        scale_dimensions(settings)?;
        if settings.is_identity(self.image_dimensions(input)?) {
            return Ok(input);
        }
        Ok(self.push(Node::Scale { input, settings }))
    }

    pub fn three_way_grade(
        &mut self,
        input: NodeId,
        mut settings: ThreeWayGradeSettings,
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        for wheel in [
            &mut settings.shadows,
            &mut settings.midtones,
            &mut settings.highlights,
        ] {
            validate_color_wheel(*wheel)?;
            wheel.hue = wheel.hue.rem_euclid(360.0);
        }
        Ok(self.push(Node::ThreeWayGrade { input, settings }))
    }

    pub fn luminance_range_mask(
        &mut self,
        input: NodeId,
        settings: LuminanceRangeMaskSettings,
    ) -> Result<MaskId> {
        self.require_working_image(input)?;
        validate_luminance_range_mask(settings)?;
        Ok(MaskId(
            self.push(Node::LuminanceRangeMask { input, settings }),
        ))
    }

    pub fn linear_gradient_mask(
        &mut self,
        input: NodeId,
        settings: LinearGradientMaskSettings,
    ) -> Result<MaskId> {
        self.require_working_image(input)?;
        validate_linear_gradient_mask(settings)?;
        Ok(MaskId(
            self.push(Node::LinearGradientMask { input, settings }),
        ))
    }

    pub fn radial_mask(&mut self, input: NodeId, settings: RadialMaskSettings) -> Result<MaskId> {
        self.require_working_image(input)?;
        validate_radial_mask(settings)?;
        Ok(MaskId(self.push(Node::RadialMask { input, settings })))
    }

    pub fn color_range_mask(
        &mut self,
        input: NodeId,
        mut settings: ColorRangeMaskSettings,
    ) -> Result<MaskId> {
        self.require_working_image(input)?;
        validate_color_range_mask(settings)?;
        settings.hue = settings.hue.rem_euclid(360.0);
        Ok(MaskId(self.push(Node::ColorRangeMask { input, settings })))
    }

    pub fn brush_mask(&mut self, input: NodeId, settings: BrushMaskSettings) -> Result<MaskId> {
        self.require_image(input)?;
        validate_brush_mask(&settings)?;
        Ok(MaskId(self.push(Node::BrushMask { input, settings })))
    }

    pub fn import_mask(&mut self, image: NodeId, mask: &crate::RasterMask) -> Result<MaskId> {
        let dimensions = self.image_dimensions(image)?;
        if dimensions != (mask.width(), mask.height()) {
            return Err(Error::graph(format!(
                "imported mask dimensions {}x{} do not match image dimensions {}x{}",
                mask.width(),
                mask.height(),
                dimensions.0,
                dimensions.1
            )));
        }
        if let Some(id) = self.raster_mask_nodes.get(mask.id()) {
            if self.mask_frame(MaskId(*id))? != self.image_frame(image) {
                return Err(Error::graph(
                    "the same raster mask is already bound to another coordinate frame; use transform_mask explicitly",
                ));
            }
            return Ok(MaskId(*id));
        }
        let id = self.push(Node::RasterMask {
            frame: image,
            mask: Arc::new(mask.clone()),
        });
        self.raster_mask_nodes.insert(mask.id().to_string(), id);
        Ok(MaskId(id))
    }

    pub fn transform_mask(&mut self, input: MaskId, target: NodeId) -> Result<MaskId> {
        self.require_image(target)?;
        let source_frame = self.mask_frame(input)?;
        let target_frame = self.image_frame(target);
        if source_frame == target_frame {
            if self.mask_dimensions(input)? != self.image_dimensions(target)? {
                return Err(Error::graph(
                    "mask dimensions must match the transform target image",
                ));
            }
            return Ok(input);
        }
        self.frame_affine(source_frame, target_frame)?;
        if source_frame.is_some()
            && self.mask_dimensions(input)? != self.frame_dimensions(source_frame)?
        {
            return Err(Error::graph(
                "mask dimensions do not match its declared source frame",
            ));
        }
        Ok(MaskId(self.push(Node::MaskTransform { input, target })))
    }

    pub fn blur_mask(&mut self, input: MaskId, settings: MaskBlurSettings) -> Result<MaskId> {
        self.mask_dimensions(input)?;
        validate_mask_blur(settings)?;
        Ok(MaskId(self.push(Node::MaskBlur { input, settings })))
    }

    pub fn invert_mask(&mut self, input: MaskId) -> Result<MaskId> {
        self.mask_dimensions(input)?;
        Ok(MaskId(self.push(Node::MaskInvert { input })))
    }

    pub fn combine_masks(
        &mut self,
        left: MaskId,
        right: MaskId,
        operation: MaskCombineOp,
    ) -> Result<MaskId> {
        let dimensions = self.mask_dimensions(left)?;
        if self.mask_dimensions(right)? != dimensions {
            return Err(Error::graph("combined masks must have matching dimensions"));
        }
        if self.mask_frame(left)? != self.mask_frame(right)? {
            return Err(Error::graph(
                "combined masks must be in the same coordinate frame",
            ));
        }
        Ok(MaskId(self.push(Node::MaskCombine {
            left,
            right,
            operation,
        })))
    }

    pub fn blend(&mut self, base: NodeId, adjusted: NodeId, mask: MaskId) -> Result<NodeId> {
        self.require_image(base)?;
        self.require_image(adjusted)?;
        let dimensions = self.image_dimensions(base)?;
        if self.image_dimensions(adjusted)? != dimensions {
            return Err(Error::graph(
                "masked blend image branches must have matching dimensions",
            ));
        }
        if self.image_color_space(adjusted)? != self.image_color_space(base)? {
            return Err(Error::graph(
                "masked blend image branches must have matching color spaces",
            ));
        }
        if self.image_frame(adjusted) != self.image_frame(base) {
            return Err(Error::graph(
                "masked blend image branches must be in the same coordinate frame",
            ));
        }
        if self.mask_dimensions(mask)? != dimensions {
            return Err(Error::graph(
                "mask dimensions must match the masked blend images",
            ));
        }
        if self.mask_frame(mask)? != self.image_frame(base) {
            return Err(Error::graph(
                "masked blend requires the mask to be in the image coordinate frame; use transform_mask explicitly across geometry",
            ));
        }
        Ok(self.push(Node::Blend {
            base,
            adjusted,
            mask,
        }))
    }

    pub fn selective_color(
        &mut self,
        input: NodeId,
        mut settings: SelectiveColorSettings,
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        validate_selective_color(settings)?;
        settings.hue = settings.hue.rem_euclid(360.0);
        Ok(self.push(Node::SelectiveColor { input, settings }))
    }

    pub fn lut1d(&mut self, input: NodeId, lut: &Lut) -> Result<NodeId> {
        self.require_image(input)?;
        if lut.dimension() != LutDimension::OneD {
            return Err(Error::graph("lut1d requires a one-dimensional LUT"));
        }
        self.require_lut_color_space(input, lut)?;
        let lut = self.register_lut(lut);
        self.lut1d_with_resource(input, lut)
    }

    pub fn lut3d(&mut self, input: NodeId, lut: &Lut) -> Result<NodeId> {
        self.require_image(input)?;
        if lut.dimension() != LutDimension::ThreeD {
            return Err(Error::graph("lut3d requires a three-dimensional LUT"));
        }
        self.require_lut_color_space(input, lut)?;
        let lut = self.register_lut(lut);
        self.lut3d_with_resource(input, lut)
    }

    pub(crate) fn lut1d_with_resource(&mut self, input: NodeId, lut: NodeId) -> Result<NodeId> {
        self.require_image(input)?;
        let resource = self.lut_resource(lut)?;
        if resource.dimension() != LutDimension::OneD {
            return Err(Error::graph("lut1d requires a one-dimensional LUT"));
        }
        self.require_lut_color_space(input, resource)?;
        Ok(self.push(Node::Lut1d { input, lut }))
    }

    pub(crate) fn lut3d_with_resource(&mut self, input: NodeId, lut: NodeId) -> Result<NodeId> {
        self.require_image(input)?;
        let resource = self.lut_resource(lut)?;
        if resource.dimension() != LutDimension::ThreeD {
            return Err(Error::graph("lut3d requires a three-dimensional LUT"));
        }
        self.require_lut_color_space(input, resource)?;
        Ok(self.push(Node::Lut3d { input, lut }))
    }

    pub fn convert_color_space(
        &mut self,
        input: NodeId,
        destination: ColorSpace,
    ) -> Result<NodeId> {
        self.require_image(input)?;
        let source = self.image_color_space(input)?;
        if source == destination {
            return Err(Error::graph(format!(
                "color conversion source and destination are both {:?}",
                source.name()
            )));
        }
        Ok(self.push(Node::ColorConvert {
            input,
            source,
            destination,
        }))
    }

    pub fn opacity(&mut self, input: NodeId, opacity: f32) -> Result<NodeId> {
        self.require_image(input)?;
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err(Error::graph("opacity must be finite and between 0 and 1"));
        }
        let scalar = self.push(Node::Scalar { value: opacity });
        self.opacity_with_scalar(input, scalar)
    }

    pub(crate) fn opacity_with_scalar(&mut self, input: NodeId, scalar: NodeId) -> Result<NodeId> {
        self.require_image(input)?;
        let value = self.scalar_value(scalar)?;
        if !(0.0..=1.0).contains(&value) {
            return Err(Error::graph("opacity scalar must be between 0 and 1"));
        }
        Ok(self.push(Node::Opacity {
            input,
            opacity: scalar,
        }))
    }

    pub fn composite(
        &mut self,
        base: NodeId,
        top: NodeId,
        mode: BlendMode,
        opacity: f32,
    ) -> Result<NodeId> {
        self.require_image(base)?;
        self.require_image(top)?;
        let dimensions = self.image_dimensions(base)?;
        if self.image_dimensions(top)? != dimensions {
            return Err(Error::graph(
                "composite image branches must have matching dimensions",
            ));
        }
        let base_space = self.image_color_space(base)?;
        if self.image_color_space(top)? != base_space {
            return Err(Error::graph(
                "composite image branches must have matching color spaces",
            ));
        }
        if self.image_frame(top) != self.image_frame(base) {
            return Err(Error::graph(
                "composite image branches must be in the same coordinate frame",
            ));
        }
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err(Error::graph("opacity must be finite and between 0 and 1"));
        }
        let scalar = self.push(Node::Scalar { value: opacity });
        self.composite_with_scalar(base, top, mode, scalar)
    }

    pub(crate) fn composite_with_scalar(
        &mut self,
        base: NodeId,
        top: NodeId,
        mode: BlendMode,
        scalar: NodeId,
    ) -> Result<NodeId> {
        self.require_image(base)?;
        self.require_image(top)?;
        let dimensions = self.image_dimensions(base)?;
        if self.image_dimensions(top)? != dimensions {
            return Err(Error::graph(
                "composite image branches must have matching dimensions",
            ));
        }
        let base_space = self.image_color_space(base)?;
        if self.image_color_space(top)? != base_space {
            return Err(Error::graph(
                "composite image branches must have matching color spaces",
            ));
        }
        if self.image_frame(top) != self.image_frame(base) {
            return Err(Error::graph(
                "composite image branches must be in the same coordinate frame",
            ));
        }
        let value = self.scalar_value(scalar)?;
        if !(0.0..=1.0).contains(&value) {
            return Err(Error::graph(
                "composite opacity scalar must be between 0 and 1",
            ));
        }
        Ok(self.push(Node::Composite {
            base,
            top,
            mode,
            opacity: scalar,
        }))
    }

    pub fn output(&mut self, input: NodeId, color_space: ColorSpace) -> Result<NodeId> {
        let name = self.next_output_name();
        self.output_named(input, color_space, &name)
    }

    pub fn output_with_settings(
        &mut self,
        input: NodeId,
        settings: OutputSettings,
    ) -> Result<NodeId> {
        let name = self.next_output_name();
        self.output_named_with_settings(input, settings, &name)
    }

    pub fn output_named(
        &mut self,
        input: NodeId,
        color_space: ColorSpace,
        name: &str,
    ) -> Result<NodeId> {
        self.output_named_with_settings(input, OutputSettings::new(color_space)?, name)
    }

    pub fn output_named_with_settings(
        &mut self,
        input: NodeId,
        settings: OutputSettings,
        name: &str,
    ) -> Result<NodeId> {
        self.require_working_image(input)?;
        settings.color_space.output()?;
        validate_output_name(name)?;
        if self.outputs.contains_key(name) {
            return Err(Error::graph(format!("output name {name:?} already exists")));
        }
        let id = self.push(Node::Output { input, settings });
        self.outputs.insert(name.to_string(), id);
        Ok(id)
    }

    pub fn output_handle(&self, name: &str) -> Result<NodeId> {
        self.outputs
            .get(name)
            .copied()
            .ok_or_else(|| Error::graph(format!("output {name:?} does not exist")))
    }

    pub fn output_names(&self) -> Vec<String> {
        self.outputs.keys().cloned().collect()
    }

    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        crate::graph_schema::to_bytes(self)
    }

    pub fn canonical_hash(&self) -> Result<String> {
        crate::graph_schema::graph_hash(self)
    }

    pub fn node_hash(&self, id: NodeId) -> Result<String> {
        crate::graph_schema::node_hash(self, id)
    }

    pub fn from_json(json: &[u8], sources: &[Photo], luts: &[Lut]) -> Result<Self> {
        crate::graph_schema::from_bytes(json, sources, luts, &[])
    }

    pub fn from_json_with_masks(
        json: &[u8],
        sources: &[Photo],
        luts: &[Lut],
        masks: &[crate::RasterMask],
    ) -> Result<Self> {
        crate::graph_schema::from_bytes(json, sources, luts, masks)
    }

    pub fn load(
        path: impl AsRef<std::path::Path>,
        sources: &[Photo],
        luts: &[Lut],
    ) -> Result<Self> {
        let json = std::fs::read(path)?;
        Self::from_json(&json, sources, luts)
    }

    pub fn load_with_masks(
        path: impl AsRef<std::path::Path>,
        sources: &[Photo],
        luts: &[Lut],
        masks: &[crate::RasterMask],
    ) -> Result<Self> {
        let json = std::fs::read(path)?;
        Self::from_json_with_masks(&json, sources, luts, masks)
    }

    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(path, self.canonical_bytes()?)?;
        Ok(())
    }

    pub(crate) fn node(&self, id: NodeId) -> Result<&Node> {
        self.nodes
            .get(id as usize)
            .ok_or_else(|| Error::graph(format!("node {id} does not exist")))
    }

    pub(crate) fn output_settings(&self, id: NodeId) -> Result<(NodeId, OutputSettings)> {
        match self.node(id)? {
            Node::Output { input, settings } => Ok((*input, *settings)),
            _ => Err(Error::graph(format!("node {id} is not an output node"))),
        }
    }

    pub(crate) fn image_dimensions(&self, id: NodeId) -> Result<(u32, u32)> {
        match self.node(id)? {
            Node::Synthetic { width, height } => Ok((*width, *height)),
            Node::Decoded { image, .. } => Ok((image.width(), image.height())),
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
            | Node::ThreeWayGrade { input, .. }
            | Node::Blend { base: input, .. }
            | Node::SelectiveColor { input, .. }
            | Node::Lut1d { input, .. }
            | Node::Lut3d { input, .. }
            | Node::ColorConvert { input, .. }
            | Node::Opacity { input, .. }
            | Node::Composite { base: input, .. } => self.image_dimensions(*input),
            Node::Crop { input, settings } => {
                let (_, dimensions) = crop_pixels(self.image_dimensions(*input)?, *settings)?;
                Ok(dimensions)
            }
            Node::Rotate { input, settings } => {
                rotate_dimensions(self.image_dimensions(*input)?, settings.degrees)
            }
            Node::Scale { settings, .. } => scale_dimensions(*settings),
            Node::Scalar { .. } | Node::LutResource { .. } => Err(Error::graph(format!(
                "value node {id} cannot be used as an image input"
            ))),
            Node::LuminanceRangeMask { .. }
            | Node::LinearGradientMask { .. }
            | Node::RadialMask { .. }
            | Node::ColorRangeMask { .. }
            | Node::BrushMask { .. }
            | Node::RasterMask { .. }
            | Node::MaskTransform { .. }
            | Node::MaskBlur { .. }
            | Node::MaskInvert { .. }
            | Node::MaskCombine { .. } => Err(Error::graph(format!(
                "mask node {id} cannot be used as an image input"
            ))),
            Node::Output { .. } => Err(Error::graph(format!(
                "output node {id} cannot be used as an image input"
            ))),
        }
    }

    pub(crate) fn mask_dimensions(&self, id: MaskId) -> Result<(u32, u32)> {
        match self.node(id.node_id())? {
            Node::LuminanceRangeMask { input, .. }
            | Node::LinearGradientMask { input, .. }
            | Node::RadialMask { input, .. }
            | Node::ColorRangeMask { input, .. }
            | Node::BrushMask { input, .. } => self.image_dimensions(*input),
            Node::RasterMask { mask, .. } => Ok((mask.width(), mask.height())),
            Node::MaskTransform { target, .. } => self.image_dimensions(*target),
            Node::MaskBlur { input, .. } => self.mask_dimensions(*input),
            Node::MaskInvert { input } => self.mask_dimensions(*input),
            Node::MaskCombine { left, .. } => self.mask_dimensions(*left),
            _ => Err(Error::graph(format!(
                "node {} is not a mask node",
                id.node_id()
            ))),
        }
    }

    pub(crate) fn image_frame(&self, id: NodeId) -> Option<NodeId> {
        match self.node(id) {
            Ok(Node::Crop { .. } | Node::Rotate { .. } | Node::Scale { .. }) => Some(id),
            Ok(Node::Synthetic { .. } | Node::Decoded { .. }) => None,
            Ok(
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
                | Node::ThreeWayGrade { input, .. }
                | Node::SelectiveColor { input, .. }
                | Node::Lut1d { input, .. }
                | Node::Lut3d { input, .. }
                | Node::ColorConvert { input, .. }
                | Node::Opacity { input, .. }
                | Node::Blend { base: input, .. }
                | Node::Composite { base: input, .. },
            ) => self.image_frame(*input),
            _ => None,
        }
    }

    pub(crate) fn mask_frame(&self, id: MaskId) -> Result<Option<NodeId>> {
        Ok(match self.node(id.node_id())? {
            Node::LuminanceRangeMask { input, .. }
            | Node::LinearGradientMask { input, .. }
            | Node::RadialMask { input, .. }
            | Node::ColorRangeMask { input, .. }
            | Node::BrushMask { input, .. } => self.image_frame(*input),
            Node::RasterMask { frame, .. } => self.image_frame(*frame),
            Node::MaskTransform { target, .. } => self.image_frame(*target),
            Node::MaskBlur { input, .. } | Node::MaskInvert { input } => self.mask_frame(*input)?,
            Node::MaskCombine { left, .. } => self.mask_frame(*left)?,
            _ => {
                return Err(Error::graph(format!(
                    "node {} is not a mask node",
                    id.node_id()
                )));
            }
        })
    }

    pub(crate) fn frame_dimensions(&self, frame: Option<NodeId>) -> Result<(u32, u32)> {
        match frame {
            Some(node) => self.image_dimensions(node),
            None => Err(Error::graph(
                "the shared normalized source frame has no single pixel dimension",
            )),
        }
    }

    pub(crate) fn frame_affine(
        &self,
        source: Option<NodeId>,
        target: Option<NodeId>,
    ) -> Result<Affine2> {
        if source == target {
            return Ok(Affine2::identity());
        }
        let Some(mut frame) = target else {
            return Err(Error::graph(
                "a geometry frame cannot be transformed back into the shared source frame",
            ));
        };
        let mut path = Vec::new();
        loop {
            path.push(frame);
            let parent = self.frame_parent(frame)?;
            if parent == source {
                break;
            }
            let Some(parent_frame) = parent else {
                return Err(Error::graph(
                    "mask frame is not an ancestor of the destination geometry frame",
                ));
            };
            frame = parent_frame;
        }

        let mut affine = Affine2::identity();
        for child in path.into_iter().rev() {
            affine = affine.then(self.frame_affine_from_parent(child)?);
        }
        Ok(affine)
    }

    pub(crate) fn frame_parent(&self, frame: NodeId) -> Result<Option<NodeId>> {
        let input = match self.node(frame)? {
            Node::Crop { input, .. } | Node::Rotate { input, .. } | Node::Scale { input, .. } => {
                *input
            }
            _ => {
                return Err(Error::graph(format!(
                    "node {frame} is not a geometry frame"
                )));
            }
        };
        Ok(self.image_frame(input))
    }

    pub(crate) fn frame_affine_from_parent(&self, frame: NodeId) -> Result<Affine2> {
        match self.node(frame)? {
            Node::Crop { input, settings } => {
                let input_dimensions = self.image_dimensions(*input)?;
                let (pixels, _) = crop_pixels(input_dimensions, *settings)?;
                crop_affine(input_dimensions, pixels)
            }
            Node::Rotate { input, settings } => {
                let input_dimensions = self.image_dimensions(*input)?;
                let output_dimensions = rotate_dimensions(input_dimensions, settings.degrees)?;
                rotate_affine(input_dimensions, output_dimensions, settings.degrees)
            }
            Node::Scale { input, settings } => {
                scale_affine(self.image_dimensions(*input)?, scale_dimensions(*settings)?)
            }
            _ => Err(Error::graph(format!(
                "node {frame} is not a geometry frame"
            ))),
        }
    }

    fn require_image(&self, id: NodeId) -> Result<()> {
        if self.node(id)?.is_image() {
            Ok(())
        } else {
            Err(Error::graph(format!("node {id} is not an image node")))
        }
    }

    fn require_working_image(&self, id: NodeId) -> Result<()> {
        self.require_image(id)?;
        let color_space = self.image_color_space(id)?;
        if color_space != ColorSpace::Rec2020Linear {
            return Err(Error::graph(format!(
                "node {id} is in {:?}; this operation requires rec2020-linear input",
                color_space.name()
            )));
        }
        Ok(())
    }

    pub(crate) fn image_color_space(&self, id: NodeId) -> Result<ColorSpace> {
        match self.node(id)? {
            Node::Synthetic { .. } | Node::Decoded { .. } => Ok(ColorSpace::Rec2020Linear),
            Node::Exposure { .. }
            | Node::WhiteBalance { .. }
            | Node::Saturation { .. }
            | Node::Contrast { .. }
            | Node::LogToneCurve { .. }
            | Node::BlackWhitePoint { .. }
            | Node::ToneZone { .. }
            | Node::RgbCurve { .. }
            | Node::OklchAdjust { .. }
            | Node::HueBands { .. }
            | Node::BlackWhiteMix { .. }
            | Node::GaussianBlur { .. }
            | Node::LocalContrast { .. }
            | Node::EdgeAwareDenoise { .. }
            | Node::ThreeWayGrade { .. }
            | Node::SelectiveColor { .. } => Ok(ColorSpace::Rec2020Linear),
            Node::Crop { input, .. }
            | Node::Rotate { input, .. }
            | Node::Scale { input, .. }
            | Node::Blend { base: input, .. }
            | Node::Opacity { input, .. } => self.image_color_space(*input),
            Node::Lut1d { input, .. }
            | Node::Lut3d { input, .. }
            | Node::ColorConvert { input, .. } => {
                let space = self.image_color_space(*input)?;
                match self.node(id)? {
                    Node::ColorConvert { destination, .. } => Ok(*destination),
                    Node::Lut1d { lut, .. } | Node::Lut3d { lut, .. } => {
                        let Node::LutResource { lut } = self.node(*lut)? else {
                            return Err(Error::graph(format!(
                                "node {id} references a non-LUT resource node {lut}"
                            )));
                        };
                        if lut.color_space() != space {
                            return Err(Error::graph(format!(
                                "LUT color space {:?} does not match image color space {:?}",
                                lut.color_space().name(),
                                space.name()
                            )));
                        }
                        Ok(space)
                    }
                    _ => unreachable!("node kind was matched above"),
                }
            }
            Node::Composite { base, .. } => self.image_color_space(*base),
            Node::LuminanceRangeMask { .. }
            | Node::LinearGradientMask { .. }
            | Node::RadialMask { .. }
            | Node::ColorRangeMask { .. }
            | Node::BrushMask { .. }
            | Node::RasterMask { .. }
            | Node::MaskTransform { .. }
            | Node::MaskBlur { .. }
            | Node::MaskInvert { .. }
            | Node::MaskCombine { .. } => Err(Error::graph(format!(
                "mask node {id} has no image color space"
            ))),
            Node::Scalar { .. } | Node::LutResource { .. } => Err(Error::graph(format!(
                "value node {id} has no image color space"
            ))),
            Node::Output { .. } => Err(Error::graph(format!(
                "output node {id} has no input image color space"
            ))),
        }
    }

    fn register_lut(&mut self, lut: &Lut) -> NodeId {
        if let Some(id) = self.lut_nodes.get(lut.id()) {
            return *id;
        }
        let id = self.push(Node::LutResource {
            lut: Arc::new(lut.clone()),
        });
        self.lut_nodes.insert(lut.id().to_string(), id);
        id
    }

    pub(crate) fn lut_resource(&self, id: NodeId) -> Result<&Lut> {
        match self.node(id)? {
            Node::LutResource { lut } => Ok(lut.as_ref()),
            _ => Err(Error::graph(format!(
                "node {id} is not a registered LUT resource"
            ))),
        }
    }

    fn require_lut_color_space(&self, input: NodeId, lut: &Lut) -> Result<()> {
        let image_space = self.image_color_space(input)?;
        if image_space != lut.color_space() {
            return Err(Error::graph(format!(
                "LUT color space {:?} does not match image color space {:?}",
                lut.color_space().name(),
                image_space.name()
            )));
        }
        Ok(())
    }

    pub(crate) fn scalar_value(&self, id: NodeId) -> Result<f32> {
        match self.node(id)? {
            Node::Scalar { value } => Ok(*value),
            _ => Err(Error::graph(format!(
                "node {id} is not a scalar value node"
            ))),
        }
    }

    fn push(&mut self, node: Node) -> NodeId {
        let id = self.nodes.len() as NodeId;
        self.nodes.push(node);
        id
    }

    fn next_output_name(&self) -> String {
        if !self.outputs.contains_key("main") {
            return "main".to_string();
        }
        let mut index = 2;
        loop {
            let candidate = format!("output-{index}");
            if !self.outputs.contains_key(&candidate) {
                return candidate;
            }
            index += 1;
        }
    }
}

fn validate_luminance_range_mask(settings: LuminanceRangeMaskSettings) -> Result<()> {
    if !settings.low_ev.is_finite() || !settings.high_ev.is_finite() {
        return Err(Error::graph("luminance mask EV bounds must be finite"));
    }
    if settings.low_ev >= settings.high_ev {
        return Err(Error::graph(
            "luminance mask low_ev must be less than high_ev",
        ));
    }
    if !settings.feather_ev.is_finite() || settings.feather_ev < 0.0 {
        return Err(Error::graph(
            "luminance mask feather_ev must be finite and nonnegative",
        ));
    }
    Ok(())
}

fn validate_linear_gradient_mask(settings: LinearGradientMaskSettings) -> Result<()> {
    if ![
        settings.start_x,
        settings.start_y,
        settings.end_x,
        settings.end_y,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(Error::graph(
            "linear gradient mask coordinates must be finite",
        ));
    }
    let dx = settings.end_x - settings.start_x;
    let dy = settings.end_y - settings.start_y;
    if dx * dx + dy * dy <= f32::EPSILON {
        return Err(Error::graph(
            "linear gradient mask start and end must be different",
        ));
    }
    Ok(())
}

fn validate_radial_mask(settings: RadialMaskSettings) -> Result<()> {
    if ![
        settings.center_x,
        settings.center_y,
        settings.radius_x,
        settings.radius_y,
        settings.feather,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(Error::graph("radial mask parameters must be finite"));
    }
    if settings.radius_x <= 0.0 || settings.radius_y <= 0.0 {
        return Err(Error::graph("radial mask radii must be positive"));
    }
    if !(0.0..=1.0).contains(&settings.feather) {
        return Err(Error::graph("radial mask feather must be between 0 and 1"));
    }
    Ok(())
}

fn validate_color_range_mask(settings: ColorRangeMaskSettings) -> Result<()> {
    if !settings.hue.is_finite() {
        return Err(Error::graph("color range mask hue must be finite"));
    }
    if !settings.hue_range.is_finite() || !(0.0..=360.0).contains(&settings.hue_range) {
        return Err(Error::graph(
            "color range mask hue_range must be between 0 and 360 degrees",
        ));
    }
    if !settings.hue_feather.is_finite() || !(0.0..=180.0).contains(&settings.hue_feather) {
        return Err(Error::graph(
            "color range mask hue_feather must be between 0 and 180 degrees",
        ));
    }
    if settings.hue_range + 2.0 * settings.hue_feather > 360.0 {
        return Err(Error::graph(
            "color range mask hue_range plus twice hue_feather must not exceed 360 degrees",
        ));
    }
    if !settings.low_ev.is_finite()
        || !settings.high_ev.is_finite()
        || settings.low_ev >= settings.high_ev
    {
        return Err(Error::graph(
            "color range mask low_ev must be finite and less than high_ev",
        ));
    }
    if !settings.feather_ev.is_finite() || settings.feather_ev < 0.0 {
        return Err(Error::graph(
            "color range mask feather_ev must be finite and nonnegative",
        ));
    }
    if !settings.chroma_min.is_finite()
        || !settings.chroma_max.is_finite()
        || settings.chroma_min < 0.0
        || settings.chroma_min >= settings.chroma_max
    {
        return Err(Error::graph(
            "color range mask chroma_min must be nonnegative and less than chroma_max",
        ));
    }
    if !settings.chroma_feather.is_finite() || settings.chroma_feather < 0.0 {
        return Err(Error::graph(
            "color range mask chroma_feather must be finite and nonnegative",
        ));
    }
    Ok(())
}

fn validate_brush_mask(settings: &BrushMaskSettings) -> Result<()> {
    if settings.strokes.len() > MAX_BRUSH_STROKES {
        return Err(Error::graph(format!(
            "brush mask supports at most {MAX_BRUSH_STROKES} strokes"
        )));
    }
    let total_points: usize = settings
        .strokes
        .iter()
        .map(|stroke| stroke.points.len())
        .sum();
    if total_points > MAX_BRUSH_POINTS {
        return Err(Error::graph(format!(
            "brush mask supports at most {MAX_BRUSH_POINTS} points"
        )));
    }
    for (index, stroke) in settings.strokes.iter().enumerate() {
        if stroke.points.is_empty() {
            return Err(Error::graph(format!(
                "brush stroke {index} must contain at least one point"
            )));
        }
        if stroke
            .points
            .iter()
            .flatten()
            .any(|coordinate| !coordinate.is_finite())
        {
            return Err(Error::graph(format!(
                "brush stroke {index} coordinates must be finite"
            )));
        }
        if !stroke.radius.is_finite() || stroke.radius <= 0.0 || stroke.radius > 4.0 {
            return Err(Error::graph(format!(
                "brush stroke {index} radius must be greater than 0 and at most 4 short-edge units"
            )));
        }
        if !stroke.hardness.is_finite() || !(0.0..=1.0).contains(&stroke.hardness) {
            return Err(Error::graph(format!(
                "brush stroke {index} hardness must be between 0 and 1"
            )));
        }
        if !stroke.flow.is_finite() || !(0.0..=1.0).contains(&stroke.flow) {
            return Err(Error::graph(format!(
                "brush stroke {index} flow must be between 0 and 1"
            )));
        }
    }
    Ok(())
}

fn validate_mask_blur(settings: MaskBlurSettings) -> Result<()> {
    if !settings.sigma.is_finite() || !(0.0..=MAX_MASK_BLUR_SIGMA).contains(&settings.sigma) {
        return Err(Error::graph(format!(
            "mask blur sigma must be finite and between 0 and {MAX_MASK_BLUR_SIGMA} short-edge units"
        )));
    }
    Ok(())
}

fn validate_gaussian_blur(settings: GaussianBlurSettings) -> Result<()> {
    if !settings.sigma.is_finite() || !(0.0..=MAX_SPATIAL_SIGMA).contains(&settings.sigma) {
        return Err(Error::graph(format!(
            "gaussian blur sigma must be finite and between 0 and {MAX_SPATIAL_SIGMA} short-edge units"
        )));
    }
    Ok(())
}

fn validate_local_contrast(settings: LocalContrastSettings) -> Result<()> {
    if !settings.amount.is_finite() || !(-1.0..=1.0).contains(&settings.amount) {
        return Err(Error::graph(
            "local contrast amount must be finite and between -1 and 1",
        ));
    }
    if !settings.sigma.is_finite() || !(0.0..=MAX_SPATIAL_SIGMA).contains(&settings.sigma) {
        return Err(Error::graph(format!(
            "local contrast sigma must be finite and between 0 and {MAX_SPATIAL_SIGMA} short-edge units"
        )));
    }
    Ok(())
}

fn validate_edge_aware_denoise(settings: EdgeAwareDenoiseSettings) -> Result<()> {
    if !settings.amount.is_finite() || !(0.0..=1.0).contains(&settings.amount) {
        return Err(Error::graph(
            "edge-aware denoise amount must be finite and between 0 and 1",
        ));
    }
    if !settings.sigma.is_finite() || !(0.0..=MAX_EDGE_DENOISE_SIGMA).contains(&settings.sigma) {
        return Err(Error::graph(format!(
            "edge-aware denoise sigma must be finite and between 0 and {MAX_EDGE_DENOISE_SIGMA} short-edge units"
        )));
    }
    Ok(())
}

fn validate_color_wheel(wheel: ColorWheelSettings) -> Result<()> {
    if !wheel.hue.is_finite() {
        return Err(Error::graph("three-way grade hue must be finite"));
    }
    if !wheel.strength.is_finite() || !(0.0..=1.0).contains(&wheel.strength) {
        return Err(Error::graph(
            "three-way grade strength must be between 0 and 1",
        ));
    }
    Ok(())
}

fn validate_black_white_point(settings: BlackWhitePointSettings) -> Result<()> {
    if !settings.black_point.is_finite() || !(0.0..1.0).contains(&settings.black_point) {
        return Err(Error::graph(
            "black point must be finite and between 0 and 1",
        ));
    }
    if !settings.white_point.is_finite()
        || settings.white_point <= settings.black_point
        || settings.white_point > 1.0
    {
        return Err(Error::graph(
            "white point must be finite, greater than black point, and at most 1",
        ));
    }
    Ok(())
}

fn validate_tone_zone_amount(amount: f32) -> Result<()> {
    if !amount.is_finite() || !(-1.0..=1.0).contains(&amount) {
        return Err(Error::graph(
            "tone-zone amount must be finite and between -1 and 1",
        ));
    }
    Ok(())
}

fn validate_rgb_curve(points: &[(f32, f32)], channel: &str) -> Result<()> {
    if !(2..=MAX_RGB_CURVE_POINTS).contains(&points.len()) {
        return Err(Error::graph(format!(
            "rgb curve {channel} requires between 2 and {MAX_RGB_CURVE_POINTS} points"
        )));
    }
    if points.iter().any(|(input, output)| {
        !input.is_finite() || !output.is_finite() || !(0.0..=1.0).contains(input)
    }) {
        return Err(Error::graph(format!(
            "rgb curve {channel} x values must be finite and between 0 and 1; y values must be finite"
        )));
    }
    if points.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
        return Err(Error::graph(format!(
            "rgb curve {channel} x values must be strictly increasing"
        )));
    }
    Ok(())
}

fn is_identity_rgb_curve(points: &[(f32, f32)]) -> bool {
    points == [(0.0, 0.0), (1.0, 1.0)]
}

fn validate_oklch_adjust(settings: OklchAdjustSettings) -> Result<()> {
    if !settings.hue_shift.is_finite() || !(-180.0..=180.0).contains(&settings.hue_shift) {
        return Err(Error::graph(
            "oklch hue_shift must be finite and between -180 and 180 degrees",
        ));
    }
    if !settings.chroma_scale.is_finite() || !(0.0..=4.0).contains(&settings.chroma_scale) {
        return Err(Error::graph(
            "oklch chroma_scale must be finite and between 0 and 4",
        ));
    }
    if !settings.lightness_offset.is_finite() || !(-1.0..=1.0).contains(&settings.lightness_offset)
    {
        return Err(Error::graph(
            "oklch lightness_offset must be finite and between -1 and 1",
        ));
    }
    Ok(())
}

fn validate_hue_band(settings: HueBandSettings, index: usize) -> Result<()> {
    if !settings.hue_shift.is_finite() || !(-180.0..=180.0).contains(&settings.hue_shift) {
        return Err(Error::graph(format!(
            "hue band {index} hue_shift must be finite and between -180 and 180 degrees"
        )));
    }
    if !settings.chroma_scale.is_finite() || !(0.0..=4.0).contains(&settings.chroma_scale) {
        return Err(Error::graph(format!(
            "hue band {index} chroma_scale must be finite and between 0 and 4"
        )));
    }
    if !settings.lightness_offset.is_finite() || !(-1.0..=1.0).contains(&settings.lightness_offset)
    {
        return Err(Error::graph(format!(
            "hue band {index} lightness_offset must be finite and between -1 and 1"
        )));
    }
    Ok(())
}

fn normalize_black_white_mix(settings: BlackWhiteMixSettings) -> Result<BlackWhiteMixSettings> {
    if settings
        .weights
        .iter()
        .any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Err(Error::graph(
            "black-white mix weights must be finite and nonnegative",
        ));
    }
    let total: f64 = settings
        .weights
        .iter()
        .map(|weight| f64::from(*weight))
        .sum();
    if total == 0.0 {
        return Err(Error::graph("black-white mix weights must not all be zero"));
    }
    let f32_total = settings.weights.iter().copied().sum::<f32>();
    if (f32_total - 1.0).abs() <= 4.0 * f32::EPSILON {
        return Ok(settings);
    }

    let normalized = settings
        .weights
        .map(|weight| (f64::from(weight) / total) as f32);
    Ok(BlackWhiteMixSettings {
        weights: normalized,
    })
}

fn validate_tone_curve(points: &[(f32, f32)]) -> Result<()> {
    if !(2..=MAX_TONE_CURVE_POINTS).contains(&points.len()) {
        return Err(Error::graph(format!(
            "tone curve requires between 2 and {MAX_TONE_CURVE_POINTS} points"
        )));
    }
    if points
        .iter()
        .any(|(input, output)| !input.is_finite() || !output.is_finite())
    {
        return Err(Error::graph("tone curve points must be finite"));
    }
    if points.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
        return Err(Error::graph(
            "tone curve input values must be strictly increasing",
        ));
    }
    Ok(())
}

fn validate_selective_color(settings: SelectiveColorSettings) -> Result<()> {
    if !settings.hue.is_finite() {
        return Err(Error::graph("selective-color hue must be finite"));
    }
    if !settings.hue_range.is_finite() || !(0.0..=360.0).contains(&settings.hue_range) {
        return Err(Error::graph(
            "selective-color hue_range must be between 0 and 360 degrees",
        ));
    }
    if !settings.feather.is_finite() || !(0.0..=180.0).contains(&settings.feather) {
        return Err(Error::graph(
            "selective-color feather must be between 0 and 180 degrees",
        ));
    }
    if settings.hue_range + 2.0 * settings.feather > 360.0 {
        return Err(Error::graph(
            "selective-color hue_range plus twice feather must not exceed 360 degrees",
        ));
    }
    if !settings.hue_shift.is_finite() || !(-180.0..=180.0).contains(&settings.hue_shift) {
        return Err(Error::graph(
            "selective-color hue_shift must be between -180 and 180 degrees",
        ));
    }
    if !settings.saturation_shift.is_finite()
        || !(-100.0..=100.0).contains(&settings.saturation_shift)
    {
        return Err(Error::graph(
            "selective-color saturation_shift must be between -100 and 100",
        ));
    }
    if !settings.lightness_shift.is_finite()
        || !(-100.0..=100.0).contains(&settings.lightness_shift)
    {
        return Err(Error::graph(
            "selective-color lightness_shift must be between -100 and 100",
        ));
    }
    Ok(())
}

pub(crate) fn validate_output_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::graph("output name must not be empty"));
    }
    if name.len() > 128 {
        return Err(Error::graph("output name must be at most 128 bytes"));
    }
    if name.chars().any(char::is_control) {
        return Err(Error::graph(
            "output name must not contain control characters",
        ));
    }
    Ok(())
}
