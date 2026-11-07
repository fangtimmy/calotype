use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::geometry::{CropSettings, RotateSettings, ScaleSettings};
use crate::graph::{
    BUILTIN_COLOR_PROFILE, BUILTIN_COLOR_PROFILE_VERSION, BlackWhiteMixSettings,
    BlackWhitePointSettings, BlendMode, BrushMaskSettings, BrushStroke, ColorRangeMaskSettings,
    ColorSpace, ColorWheelSettings, DitherMode, EdgeAwareDenoiseSettings, GamutMapping,
    GaussianBlurSettings, Graph, HUE_BAND_COUNT, HueBandSettings, LinearGradientMaskSettings,
    LocalContrastSettings, LuminanceRangeMaskSettings, MaskBlurSettings, MaskCombineOp, MaskId,
    Node, NodeId, OklchAdjustSettings, OutputSettings, RadialMaskSettings, RgbCurveSettings,
    SelectiveColorSettings, ThreeWayGradeSettings, ToneZone,
};
use crate::lut::{CUBE_FORMAT_VERSION, Lut};
use crate::raster_mask::{MaskInterpretation, RASTER_MASK_FORMAT_VERSION, RasterMask};
use crate::raw::{SourceIdentity, SourceProfile};
use crate::source::Image;
use crate::{Error, Photo, Result};

const SCHEMA: &str = "calotype.graph";
const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum PortKind {
    Image,
    Mask,
    Lut,
    Scalar,
    Output,
}

impl PortKind {
    fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Mask => "mask",
            Self::Lut => "lut",
            Self::Scalar => "scalar",
            Self::Output => "output",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct GraphDocument {
    schema: String,
    schema_version: u32,
    nodes: Vec<NodeDocument>,
    outputs: Vec<OutputDocument>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct NodeDocument {
    id: String,
    #[serde(rename = "type")]
    node_type: String,
    version: u32,
    inputs: Vec<InputDocument>,
    outputs: Vec<PortDocument>,
    params: Value,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct InputDocument {
    name: String,
    kind: PortKind,
    node: String,
    port: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PortDocument {
    name: String,
    kind: PortKind,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OutputDocument {
    name: String,
    node: String,
    port: String,
}

#[derive(Serialize)]
struct NodeHashDocument {
    schema: &'static str,
    schema_version: u32,
    #[serde(rename = "type")]
    node_type: String,
    version: u32,
    inputs: Vec<NodeHashInput>,
    outputs: Vec<PortDocument>,
    params: Value,
}

#[derive(Serialize)]
struct NodeHashInput {
    name: String,
    kind: PortKind,
    hash: String,
}

#[derive(Clone, Copy)]
struct InputSpec {
    name: &'static str,
    kind: PortKind,
}

struct NodeSpec {
    inputs: &'static [InputSpec],
    output: PortKind,
    version: u32,
}

const NO_INPUTS: &[InputSpec] = &[];
const IMAGE_INPUT: &[InputSpec] = &[InputSpec {
    name: "image",
    kind: PortKind::Image,
}];
const MASK_INPUT: &[InputSpec] = &[InputSpec {
    name: "mask",
    kind: PortKind::Mask,
}];
const MASK_COMBINE_INPUTS: &[InputSpec] = &[
    InputSpec {
        name: "left",
        kind: PortKind::Mask,
    },
    InputSpec {
        name: "right",
        kind: PortKind::Mask,
    },
];
const MASK_TRANSFORM_INPUTS: &[InputSpec] = &[
    InputSpec {
        name: "mask",
        kind: PortKind::Mask,
    },
    InputSpec {
        name: "target",
        kind: PortKind::Image,
    },
];
const BLEND_INPUTS: &[InputSpec] = &[
    InputSpec {
        name: "base",
        kind: PortKind::Image,
    },
    InputSpec {
        name: "adjusted",
        kind: PortKind::Image,
    },
    InputSpec {
        name: "mask",
        kind: PortKind::Mask,
    },
];
const LUT_IMAGE_INPUTS: &[InputSpec] = &[
    InputSpec {
        name: "image",
        kind: PortKind::Image,
    },
    InputSpec {
        name: "lut",
        kind: PortKind::Lut,
    },
];
const IMAGE_SCALAR_INPUTS: &[InputSpec] = &[
    InputSpec {
        name: "image",
        kind: PortKind::Image,
    },
    InputSpec {
        name: "opacity",
        kind: PortKind::Scalar,
    },
];
const COMPOSITE_INPUTS: &[InputSpec] = &[
    InputSpec {
        name: "base",
        kind: PortKind::Image,
    },
    InputSpec {
        name: "top",
        kind: PortKind::Image,
    },
    InputSpec {
        name: "opacity",
        kind: PortKind::Scalar,
    },
];

fn node_spec(node_type: &str) -> Result<NodeSpec> {
    let (inputs, output, version) = match node_type {
        "source.synthetic" | "source.photo" => (NO_INPUTS, PortKind::Image, 1),
        "resource.lut" => (NO_INPUTS, PortKind::Lut, 1),
        "resource.mask" => (IMAGE_INPUT, PortKind::Mask, 2),
        "value.scalar" => (NO_INPUTS, PortKind::Scalar, 1),
        "tone.exposure"
        | "color.white_balance"
        | "color.saturation"
        | "tone.contrast"
        | "tone.log_curve"
        | "tone.black_white_point"
        | "tone.shadows"
        | "tone.highlights"
        | "tone.whites"
        | "tone.blacks"
        | "tone.rgb_curve"
        | "color.oklch_adjust"
        | "color.hue_bands"
        | "color.black_white_mix"
        | "color.three_way_grade"
        | "color.selective" => (IMAGE_INPUT, PortKind::Image, 1),
        "spatial.gaussian_blur" | "spatial.local_contrast" | "spatial.edge_aware_denoise" => {
            (IMAGE_INPUT, PortKind::Image, 1)
        }
        "geometry.crop" | "geometry.rotate" | "geometry.scale" => (IMAGE_INPUT, PortKind::Image, 1),
        "color.convert" => (IMAGE_INPUT, PortKind::Image, 1),
        "color.lut_1d" | "color.lut_3d" => (LUT_IMAGE_INPUTS, PortKind::Image, 1),
        "composite.opacity" => (IMAGE_SCALAR_INPUTS, PortKind::Image, 1),
        "composite.blend_mode" => (COMPOSITE_INPUTS, PortKind::Image, 1),
        "mask.luminance_range"
        | "mask.linear_gradient"
        | "mask.radial"
        | "mask.color_range"
        | "mask.brush" => (IMAGE_INPUT, PortKind::Mask, 1),
        "mask.blur" | "mask.invert" => (MASK_INPUT, PortKind::Mask, 1),
        "mask.combine" => (MASK_COMBINE_INPUTS, PortKind::Mask, 1),
        "mask.transform" => (MASK_TRANSFORM_INPUTS, PortKind::Mask, 1),
        "composite.blend" => (BLEND_INPUTS, PortKind::Image, 1),
        "output.display" => (IMAGE_INPUT, PortKind::Output, 2),
        _ => {
            return Err(Error::graph(format!(
                "unsupported graph node type {node_type:?}"
            )));
        }
    };
    Ok(NodeSpec {
        inputs,
        output,
        version,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SyntheticParams {
    width: u32,
    height: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceParams {
    content_hash: String,
    decoder: String,
    decoder_version: String,
    format: String,
    profile: SourceProfileDocument,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceProfileDocument {
    kind: String,
    camera_make: String,
    camera_model: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LutResourceParams {
    id: String,
    format_version: u32,
    color_space: String,
    dimension: String,
    size: u32,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
}

impl From<&Lut> for LutResourceParams {
    fn from(lut: &Lut) -> Self {
        let descriptor = lut.descriptor();
        Self {
            id: descriptor.id,
            format_version: descriptor.format_version,
            color_space: descriptor.color_space.name().to_string(),
            dimension: descriptor.dimension.name().to_string(),
            size: descriptor.size,
            domain_min: descriptor.domain_min,
            domain_max: descriptor.domain_max,
        }
    }
}

impl LutResourceParams {
    fn matches(&self, lut: &Lut) -> bool {
        let descriptor = lut.descriptor();
        self.id == descriptor.id
            && self.format_version == descriptor.format_version
            && self.color_space == descriptor.color_space.name()
            && self.dimension == descriptor.dimension.name()
            && self.size == descriptor.size
            && self.domain_min == descriptor.domain_min
            && self.domain_max == descriptor.domain_max
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LutParams {
    id: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RasterMaskParams {
    id: String,
    format_version: u32,
    format: String,
    decoder: String,
    decoder_version: String,
    width: u32,
    height: u32,
    orientation: u16,
    interpretation: String,
}

impl From<&RasterMask> for RasterMaskParams {
    fn from(mask: &RasterMask) -> Self {
        let descriptor = mask.descriptor();
        Self {
            id: descriptor.id,
            format_version: descriptor.format_version,
            format: descriptor.format,
            decoder: descriptor.decoder,
            decoder_version: descriptor.decoder_version,
            width: descriptor.width,
            height: descriptor.height,
            orientation: descriptor.orientation,
            interpretation: descriptor.interpretation.name().to_string(),
        }
    }
}

impl RasterMaskParams {
    fn matches(&self, mask: &RasterMask) -> bool {
        let descriptor = mask.descriptor();
        self.id == descriptor.id
            && self.format_version == descriptor.format_version
            && self.format == descriptor.format
            && self.decoder == descriptor.decoder
            && self.decoder_version == descriptor.decoder_version
            && self.width == descriptor.width
            && self.height == descriptor.height
            && self.orientation == descriptor.orientation
            && self.interpretation == descriptor.interpretation.name()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScalarParams {
    value: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ColorConvertParams {
    source: String,
    destination: String,
    profile: String,
    profile_version: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpacityParams {
    profile: String,
    profile_version: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompositeParams {
    mode: String,
    profile: String,
    profile_version: u32,
}

impl From<&SourceIdentity> for SourceParams {
    fn from(source: &SourceIdentity) -> Self {
        Self {
            content_hash: source.content_hash.clone(),
            decoder: source.decoder.clone(),
            decoder_version: source.decoder_version.clone(),
            format: source.format.clone(),
            profile: SourceProfileDocument {
                kind: source.profile.kind.clone(),
                camera_make: source.profile.camera_make.clone(),
                camera_model: source.profile.camera_model.clone(),
            },
        }
    }
}

impl SourceParams {
    fn into_identity(self) -> Result<SourceIdentity> {
        if !is_sha256_identifier(&self.content_hash) {
            return Err(Error::graph(format!(
                "source content hash {:?} is not a lowercase sha256 identifier",
                self.content_hash
            )));
        }
        if self.decoder.is_empty() || self.decoder_version.is_empty() || self.format.is_empty() {
            return Err(Error::graph(
                "source decoder, decoder version, and format must not be empty",
            ));
        }
        match self.profile.kind.as_str() {
            "rawler-camera-matrix" => {
                if self.profile.camera_make.is_empty() || self.profile.camera_model.is_empty() {
                    return Err(Error::graph(
                        "RAW source profile requires camera make and model",
                    ));
                }
            }
            "builtin-srgb" | "embedded-icc-srgb" | "embedded-icc-display-p3" => {
                if !self.profile.camera_make.is_empty() || !self.profile.camera_model.is_empty() {
                    return Err(Error::graph(
                        "encoded source profile must not contain camera identity",
                    ));
                }
            }
            _ => {
                return Err(Error::graph(format!(
                    "unsupported source profile kind {:?}",
                    self.profile.kind
                )));
            }
        }
        Ok(SourceIdentity {
            content_hash: self.content_hash,
            decoder: self.decoder,
            decoder_version: self.decoder_version,
            format: self.format,
            profile: SourceProfile {
                kind: self.profile.kind,
                camera_make: self.profile.camera_make,
                camera_model: self.profile.camera_model,
            },
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExposureParams {
    ev: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WhiteBalanceParams {
    temperature: f32,
    tint: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SaturationParams {
    amount: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContrastParams {
    amount: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LogToneCurveParams {
    points: Vec<[f32; 2]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BlackWhitePointParams {
    black_point: f32,
    white_point: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ToneZoneParams {
    amount: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RgbCurveParams {
    red: Vec<[f32; 2]>,
    green: Vec<[f32; 2]>,
    blue: Vec<[f32; 2]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OklchAdjustParams {
    hue_shift: f32,
    chroma_scale: f32,
    lightness_offset: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HueBandDocument {
    hue_shift: f32,
    chroma_scale: f32,
    lightness_offset: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HueBandsParams {
    bands: Vec<HueBandDocument>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BlackWhiteMixParams {
    weights: [f32; 3],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ColorWheelDocument {
    hue: f32,
    strength: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ThreeWayGradeParams {
    shadows: ColorWheelDocument,
    midtones: ColorWheelDocument,
    highlights: ColorWheelDocument,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SelectiveColorParams {
    hue: f32,
    hue_range: f32,
    feather: f32,
    hue_shift: f32,
    saturation_shift: f32,
    lightness_shift: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LuminanceRangeMaskParams {
    low_ev: f32,
    high_ev: f32,
    feather_ev: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LinearGradientMaskParams {
    start_x: f32,
    start_y: f32,
    end_x: f32,
    end_y: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RadialMaskParams {
    center_x: f32,
    center_y: f32,
    radius_x: f32,
    radius_y: f32,
    feather: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ColorRangeMaskParams {
    hue: f32,
    hue_range: f32,
    hue_feather: f32,
    low_ev: f32,
    high_ev: f32,
    feather_ev: f32,
    chroma_min: f32,
    chroma_max: f32,
    chroma_feather: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BrushMaskParams {
    strokes: Vec<BrushStrokeDocument>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BrushStrokeDocument {
    points: Vec<[f32; 2]>,
    radius: f32,
    hardness: f32,
    flow: f32,
    erase: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MaskBlurParams {
    sigma: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GaussianBlurParams {
    sigma: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LocalContrastParams {
    amount: f32,
    sigma: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EdgeAwareDenoiseParams {
    amount: f32,
    sigma: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CropParams {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RotateParams {
    degrees: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScaleParams {
    width: u32,
    height: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MaskCombineParams {
    operation: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EmptyParams {}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputParams {
    color_space: String,
    gamut_mapping: String,
    dither: String,
    profile: String,
    profile_version: u32,
}

pub(crate) fn to_bytes(graph: &Graph) -> Result<Vec<u8>> {
    let document = to_document(graph)?;
    serde_json::to_vec(&document)
        .map_err(|error| Error::graph(format!("failed to serialize graph: {error}")))
}

pub(crate) fn graph_hash(graph: &Graph) -> Result<String> {
    Ok(sha256_identifier(&to_bytes(graph)?))
}

pub(crate) fn node_hash(graph: &Graph, id: NodeId) -> Result<String> {
    graph.node(id)?;
    let mut memo = HashMap::new();
    node_hash_inner(graph, id, &mut memo)
}

fn to_document(graph: &Graph) -> Result<GraphDocument> {
    let mut names_by_node = BTreeMap::new();
    for (name, id) in &graph.outputs {
        if !matches!(graph.node(*id)?, Node::Output { .. }) {
            return Err(Error::graph(format!(
                "named output {name:?} references non-output node {id}"
            )));
        }
        if names_by_node.insert(*id, name.clone()).is_some() {
            return Err(Error::graph(format!(
                "node {id} has more than one output name"
            )));
        }
    }

    let nodes = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let id = index as NodeId;
            if matches!(node, Node::Output { .. }) && !names_by_node.contains_key(&id) {
                return Err(Error::graph(format!("output node {id} has no name")));
            }
            encode_node(graph, node, id)
        })
        .collect::<Result<Vec<_>>>()?;

    let outputs = graph
        .outputs
        .iter()
        .map(|(name, id)| OutputDocument {
            name: name.clone(),
            node: format!("n{id}"),
            port: PortKind::Output.name().to_string(),
        })
        .collect();

    Ok(GraphDocument {
        schema: SCHEMA.to_string(),
        schema_version: SCHEMA_VERSION,
        nodes,
        outputs,
    })
}

fn encode_node(graph: &Graph, node: &Node, id: NodeId) -> Result<NodeDocument> {
    let node_id = format!("n{id}");
    let (node_type, inputs, output, params) = match node {
        Node::Synthetic { width, height } => (
            "source.synthetic",
            Vec::new(),
            PortKind::Image,
            to_params(SyntheticParams {
                width: *width,
                height: *height,
            })?,
        ),
        Node::Decoded { source, .. } => (
            "source.photo",
            Vec::new(),
            PortKind::Image,
            to_params(SourceParams::from(source))?,
        ),
        Node::LutResource { lut } => (
            "resource.lut",
            Vec::new(),
            PortKind::Lut,
            to_params(LutResourceParams::from(lut.as_ref()))?,
        ),
        Node::RasterMask { frame, mask } => (
            "resource.mask",
            vec![input_document("image", PortKind::Image, *frame)],
            PortKind::Mask,
            to_params(RasterMaskParams::from(mask.as_ref()))?,
        ),
        Node::Scalar { value } => (
            "value.scalar",
            Vec::new(),
            PortKind::Scalar,
            to_params(ScalarParams { value: *value })?,
        ),
        Node::Exposure { input, ev } => (
            "tone.exposure",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(ExposureParams { ev: *ev })?,
        ),
        Node::WhiteBalance {
            input,
            temperature,
            tint,
        } => (
            "color.white_balance",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(WhiteBalanceParams {
                temperature: *temperature,
                tint: *tint,
            })?,
        ),
        Node::Saturation { input, amount } => (
            "color.saturation",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(SaturationParams { amount: *amount })?,
        ),
        Node::Contrast { input, amount } => (
            "tone.contrast",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(ContrastParams { amount: *amount })?,
        ),
        Node::LogToneCurve { input, points } => (
            "tone.log_curve",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(LogToneCurveParams {
                points: points.iter().map(|(x, y)| [*x, *y]).collect(),
            })?,
        ),
        Node::BlackWhitePoint { input, settings } => (
            "tone.black_white_point",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(BlackWhitePointParams {
                black_point: settings.black_point,
                white_point: settings.white_point,
            })?,
        ),
        Node::ToneZone {
            input,
            zone,
            amount,
        } => (
            match zone {
                ToneZone::Blacks => "tone.blacks",
                ToneZone::Shadows => "tone.shadows",
                ToneZone::Highlights => "tone.highlights",
                ToneZone::Whites => "tone.whites",
            },
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(ToneZoneParams { amount: *amount })?,
        ),
        Node::RgbCurve { input, settings } => (
            "tone.rgb_curve",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(RgbCurveParams {
                red: settings.red.iter().map(|(x, y)| [*x, *y]).collect(),
                green: settings.green.iter().map(|(x, y)| [*x, *y]).collect(),
                blue: settings.blue.iter().map(|(x, y)| [*x, *y]).collect(),
            })?,
        ),
        Node::OklchAdjust { input, settings } => (
            "color.oklch_adjust",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(OklchAdjustParams {
                hue_shift: settings.hue_shift,
                chroma_scale: settings.chroma_scale,
                lightness_offset: settings.lightness_offset,
            })?,
        ),
        Node::HueBands { input, bands } => (
            "color.hue_bands",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(HueBandsParams {
                bands: bands
                    .iter()
                    .map(|band| HueBandDocument {
                        hue_shift: band.hue_shift,
                        chroma_scale: band.chroma_scale,
                        lightness_offset: band.lightness_offset,
                    })
                    .collect(),
            })?,
        ),
        Node::BlackWhiteMix { input, settings } => (
            "color.black_white_mix",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(BlackWhiteMixParams {
                weights: settings.weights,
            })?,
        ),
        Node::GaussianBlur { input, settings } => (
            "spatial.gaussian_blur",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(GaussianBlurParams {
                sigma: settings.sigma,
            })?,
        ),
        Node::LocalContrast { input, settings } => (
            "spatial.local_contrast",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(LocalContrastParams {
                amount: settings.amount,
                sigma: settings.sigma,
            })?,
        ),
        Node::EdgeAwareDenoise { input, settings } => (
            "spatial.edge_aware_denoise",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(EdgeAwareDenoiseParams {
                amount: settings.amount,
                sigma: settings.sigma,
            })?,
        ),
        Node::Crop { input, settings } => (
            "geometry.crop",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(CropParams {
                x: settings.x,
                y: settings.y,
                width: settings.width,
                height: settings.height,
            })?,
        ),
        Node::Rotate { input, settings } => (
            "geometry.rotate",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(RotateParams {
                degrees: settings.degrees,
            })?,
        ),
        Node::Scale { input, settings } => (
            "geometry.scale",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(ScaleParams {
                width: settings.width,
                height: settings.height,
            })?,
        ),
        Node::ThreeWayGrade { input, settings } => (
            "color.three_way_grade",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(ThreeWayGradeParams {
                shadows: settings.shadows.into(),
                midtones: settings.midtones.into(),
                highlights: settings.highlights.into(),
            })?,
        ),
        Node::Blend {
            base,
            adjusted,
            mask,
        } => (
            "composite.blend",
            vec![
                input_document("base", PortKind::Image, *base),
                input_document("adjusted", PortKind::Image, *adjusted),
                input_document("mask", PortKind::Mask, mask.node_id()),
            ],
            PortKind::Image,
            to_params(EmptyParams {})?,
        ),
        Node::SelectiveColor { input, settings } => (
            "color.selective",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(SelectiveColorParams {
                hue: settings.hue,
                hue_range: settings.hue_range,
                feather: settings.feather,
                hue_shift: settings.hue_shift,
                saturation_shift: settings.saturation_shift,
                lightness_shift: settings.lightness_shift,
            })?,
        ),
        Node::Lut1d { input, lut } => (
            "color.lut_1d",
            vec![
                input_document("image", PortKind::Image, *input),
                input_document("lut", PortKind::Lut, *lut),
            ],
            PortKind::Image,
            to_params(LutParams {
                id: lut_resource(graph, *lut)?.id().to_string(),
            })?,
        ),
        Node::Lut3d { input, lut } => (
            "color.lut_3d",
            vec![
                input_document("image", PortKind::Image, *input),
                input_document("lut", PortKind::Lut, *lut),
            ],
            PortKind::Image,
            to_params(LutParams {
                id: lut_resource(graph, *lut)?.id().to_string(),
            })?,
        ),
        Node::ColorConvert {
            input,
            source,
            destination,
        } => (
            "color.convert",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Image,
            to_params(ColorConvertParams {
                source: source.name().to_string(),
                destination: destination.name().to_string(),
                profile: BUILTIN_COLOR_PROFILE.to_string(),
                profile_version: BUILTIN_COLOR_PROFILE_VERSION,
            })?,
        ),
        Node::Opacity { input, opacity } => (
            "composite.opacity",
            vec![
                input_document("image", PortKind::Image, *input),
                input_document("opacity", PortKind::Scalar, *opacity),
            ],
            PortKind::Image,
            to_params(OpacityParams {
                profile: BUILTIN_COLOR_PROFILE.to_string(),
                profile_version: BUILTIN_COLOR_PROFILE_VERSION,
            })?,
        ),
        Node::Composite {
            base,
            top,
            mode,
            opacity,
        } => (
            "composite.blend_mode",
            vec![
                input_document("base", PortKind::Image, *base),
                input_document("top", PortKind::Image, *top),
                input_document("opacity", PortKind::Scalar, *opacity),
            ],
            PortKind::Image,
            to_params(CompositeParams {
                mode: mode.name().to_string(),
                profile: BUILTIN_COLOR_PROFILE.to_string(),
                profile_version: BUILTIN_COLOR_PROFILE_VERSION,
            })?,
        ),
        Node::LuminanceRangeMask { input, settings } => (
            "mask.luminance_range",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Mask,
            to_params(LuminanceRangeMaskParams {
                low_ev: settings.low_ev,
                high_ev: settings.high_ev,
                feather_ev: settings.feather_ev,
            })?,
        ),
        Node::LinearGradientMask { input, settings } => (
            "mask.linear_gradient",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Mask,
            to_params(LinearGradientMaskParams {
                start_x: settings.start_x,
                start_y: settings.start_y,
                end_x: settings.end_x,
                end_y: settings.end_y,
            })?,
        ),
        Node::RadialMask { input, settings } => (
            "mask.radial",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Mask,
            to_params(RadialMaskParams {
                center_x: settings.center_x,
                center_y: settings.center_y,
                radius_x: settings.radius_x,
                radius_y: settings.radius_y,
                feather: settings.feather,
            })?,
        ),
        Node::ColorRangeMask { input, settings } => (
            "mask.color_range",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Mask,
            to_params(ColorRangeMaskParams {
                hue: settings.hue,
                hue_range: settings.hue_range,
                hue_feather: settings.hue_feather,
                low_ev: settings.low_ev,
                high_ev: settings.high_ev,
                feather_ev: settings.feather_ev,
                chroma_min: settings.chroma_min,
                chroma_max: settings.chroma_max,
                chroma_feather: settings.chroma_feather,
            })?,
        ),
        Node::BrushMask { input, settings } => (
            "mask.brush",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Mask,
            to_params(BrushMaskParams {
                strokes: settings
                    .strokes
                    .iter()
                    .map(|stroke| BrushStrokeDocument {
                        points: stroke.points.clone(),
                        radius: stroke.radius,
                        hardness: stroke.hardness,
                        flow: stroke.flow,
                        erase: stroke.erase,
                    })
                    .collect(),
            })?,
        ),
        Node::MaskBlur { input, settings } => (
            "mask.blur",
            vec![input_document("mask", PortKind::Mask, input.node_id())],
            PortKind::Mask,
            to_params(MaskBlurParams {
                sigma: settings.sigma,
            })?,
        ),
        Node::MaskInvert { input } => (
            "mask.invert",
            vec![input_document("mask", PortKind::Mask, input.node_id())],
            PortKind::Mask,
            to_params(EmptyParams {})?,
        ),
        Node::MaskCombine {
            left,
            right,
            operation,
        } => (
            "mask.combine",
            vec![
                input_document("left", PortKind::Mask, left.node_id()),
                input_document("right", PortKind::Mask, right.node_id()),
            ],
            PortKind::Mask,
            to_params(MaskCombineParams {
                operation: mask_combine_name(*operation).to_string(),
            })?,
        ),
        Node::MaskTransform { input, target } => (
            "mask.transform",
            vec![
                input_document("mask", PortKind::Mask, input.node_id()),
                input_document("target", PortKind::Image, *target),
            ],
            PortKind::Mask,
            to_params(EmptyParams {})?,
        ),
        Node::Output { input, settings } => (
            "output.display",
            vec![input_document("image", PortKind::Image, *input)],
            PortKind::Output,
            to_params(OutputParams {
                color_space: settings.color_space.name().to_string(),
                gamut_mapping: settings.gamut_mapping.name().to_string(),
                dither: settings.dither.name().to_string(),
                profile: BUILTIN_COLOR_PROFILE.to_string(),
                profile_version: BUILTIN_COLOR_PROFILE_VERSION,
            })?,
        ),
    };

    let version = node_spec(node_type)?.version;
    Ok(NodeDocument {
        id: node_id,
        node_type: node_type.to_string(),
        version,
        inputs,
        outputs: vec![PortDocument {
            name: output.name().to_string(),
            kind: output,
        }],
        params,
    })
}

fn input_document(name: &str, kind: PortKind, node: NodeId) -> InputDocument {
    InputDocument {
        name: name.to_string(),
        kind,
        node: format!("n{node}"),
        port: kind.name().to_string(),
    }
}

fn lut_resource(graph: &Graph, node: NodeId) -> Result<&Lut> {
    match graph.node(node)? {
        Node::LutResource { lut } => Ok(lut.as_ref()),
        _ => Err(Error::graph(format!(
            "node {node} is not a registered LUT resource"
        ))),
    }
}

fn to_params(value: impl Serialize) -> Result<Value> {
    serde_json::to_value(value)
        .map_err(|error| Error::graph(format!("failed to serialize node parameters: {error}")))
}

pub(crate) fn from_bytes(
    json: &[u8],
    sources: &[Photo],
    luts: &[Lut],
    masks: &[RasterMask],
) -> Result<Graph> {
    let document: GraphDocument = serde_json::from_slice(json)
        .map_err(|error| Error::graph(format!("invalid graph JSON: {error}")))?;
    if document.schema != SCHEMA {
        return Err(Error::graph(format!(
            "unsupported graph schema {:?}; expected {SCHEMA:?}",
            document.schema
        )));
    }
    if document.schema_version != SCHEMA_VERSION {
        return Err(Error::graph(format!(
            "unsupported graph schema version {}; expected {SCHEMA_VERSION}",
            document.schema_version
        )));
    }

    for (index, node) in document.nodes.iter().enumerate() {
        let expected_id = format!("n{index}");
        if node.id != expected_id {
            return Err(Error::graph(format!(
                "node at position {index} has id {:?}; expected {expected_id:?}",
                node.id
            )));
        }
    }

    let mut names_by_node = BTreeMap::new();
    for output in &document.outputs {
        crate::graph::validate_output_name(&output.name)?;
        if output.port != PortKind::Output.name() {
            return Err(Error::graph(format!(
                "output {:?} uses unsupported port {:?}",
                output.name, output.port
            )));
        }
        let index = parse_node_reference(&output.node, document.nodes.len())?;
        let node = &document.nodes[index];
        if node.node_type != "output.display" {
            return Err(Error::graph(format!(
                "output {:?} references non-output node {:?}",
                output.name, output.node
            )));
        }
        if names_by_node.insert(index, output.name.clone()).is_some() {
            return Err(Error::graph(format!(
                "output node {:?} has more than one name",
                output.node
            )));
        }
    }

    let mut graph = Graph::new();
    for (index, node) in document.nodes.iter().enumerate() {
        let spec = node_spec(&node.node_type)?;
        if node.version != spec.version {
            return Err(Error::graph(format!(
                "node {} type {:?} has unsupported version {}; expected {}",
                node.id, node.node_type, node.version, spec.version
            )));
        }
        validate_node_ports(&document.nodes, index, &spec)?;

        match node.node_type.as_str() {
            "source.synthetic" => {
                let params: SyntheticParams = parse_params(&node.params, &node.id)?;
                graph.synthetic_pattern(params.width, params.height)?;
            }
            "source.photo" => {
                let params: SourceParams = parse_params(&node.params, &node.id)?;
                let source_identity = params.into_identity()?;
                let source = bind_source(&source_identity, sources)?;
                graph.nodes.push(Node::Decoded {
                    image: source,
                    source: source_identity,
                });
            }
            "resource.lut" => {
                let params: LutResourceParams = parse_params(&node.params, &node.id)?;
                if graph.lut_nodes.contains_key(&params.id) {
                    return Err(Error::graph(format!(
                        "node {} duplicates LUT resource {}",
                        node.id, params.id
                    )));
                }
                let lut = bind_lut(&params, luts)?;
                let id = graph.nodes.len() as NodeId;
                if params.matches(&lut) {
                    graph.nodes.push(Node::LutResource {
                        lut: Arc::new(lut.clone()),
                    });
                    graph.lut_nodes.insert(lut.id().to_string(), id);
                }
            }
            "resource.mask" => {
                let params: RasterMaskParams = parse_params(&node.params, &node.id)?;
                if graph.raster_mask_nodes.contains_key(&params.id) {
                    return Err(Error::graph(format!(
                        "node {} duplicates raster mask resource {}",
                        node.id, params.id
                    )));
                }
                let mask = bind_raster_mask(&params, masks)?;
                let frame = input_id(node, "image")?;
                if graph.image_dimensions(frame)? != (mask.width(), mask.height()) {
                    return Err(Error::graph(format!(
                        "node {} raster mask frame dimensions do not match the mask",
                        node.id
                    )));
                }
                let id = graph.nodes.len() as NodeId;
                graph.nodes.push(Node::RasterMask {
                    frame,
                    mask: Arc::new(mask.clone()),
                });
                graph.raster_mask_nodes.insert(mask.id().to_string(), id);
            }
            "value.scalar" => {
                let params: ScalarParams = parse_params(&node.params, &node.id)?;
                if !params.value.is_finite() {
                    return Err(Error::graph(format!(
                        "node {} scalar value must be finite",
                        node.id
                    )));
                }
                graph.nodes.push(Node::Scalar {
                    value: params.value,
                });
            }
            "tone.exposure" => {
                let params: ExposureParams = parse_params(&node.params, &node.id)?;
                graph.exposure(input_id(node, "image")?, params.ev)?;
            }
            "color.white_balance" => {
                let params: WhiteBalanceParams = parse_params(&node.params, &node.id)?;
                graph.white_balance(input_id(node, "image")?, params.temperature, params.tint)?;
            }
            "color.saturation" => {
                let params: SaturationParams = parse_params(&node.params, &node.id)?;
                graph.saturation(input_id(node, "image")?, params.amount)?;
            }
            "tone.contrast" => {
                let params: ContrastParams = parse_params(&node.params, &node.id)?;
                graph.contrast(input_id(node, "image")?, params.amount)?;
            }
            "tone.log_curve" => {
                let params: LogToneCurveParams = parse_params(&node.params, &node.id)?;
                graph.log_tone_curve(
                    input_id(node, "image")?,
                    params.points.into_iter().map(|[x, y]| (x, y)).collect(),
                )?;
            }
            "tone.black_white_point" => {
                let params: BlackWhitePointParams = parse_params(&node.params, &node.id)?;
                graph.black_white_point(
                    input_id(node, "image")?,
                    BlackWhitePointSettings {
                        black_point: params.black_point,
                        white_point: params.white_point,
                    },
                )?;
            }
            "tone.shadows" | "tone.highlights" | "tone.whites" | "tone.blacks" => {
                let params: ToneZoneParams = parse_params(&node.params, &node.id)?;
                let zone = match node.node_type.as_str() {
                    "tone.shadows" => ToneZone::Shadows,
                    "tone.highlights" => ToneZone::Highlights,
                    "tone.whites" => ToneZone::Whites,
                    "tone.blacks" => ToneZone::Blacks,
                    _ => unreachable!("tone-zone type was matched above"),
                };
                graph.tone_zone(input_id(node, "image")?, zone, params.amount)?;
            }
            "tone.rgb_curve" => {
                let params: RgbCurveParams = parse_params(&node.params, &node.id)?;
                graph.rgb_curve(
                    input_id(node, "image")?,
                    RgbCurveSettings {
                        red: params.red.into_iter().map(|[x, y]| (x, y)).collect(),
                        green: params.green.into_iter().map(|[x, y]| (x, y)).collect(),
                        blue: params.blue.into_iter().map(|[x, y]| (x, y)).collect(),
                    },
                )?;
            }
            "color.oklch_adjust" => {
                let params: OklchAdjustParams = parse_params(&node.params, &node.id)?;
                graph.oklch_adjust(
                    input_id(node, "image")?,
                    OklchAdjustSettings {
                        hue_shift: params.hue_shift,
                        chroma_scale: params.chroma_scale,
                        lightness_offset: params.lightness_offset,
                    },
                )?;
            }
            "color.hue_bands" => {
                let params: HueBandsParams = parse_params(&node.params, &node.id)?;
                let bands: [HueBandDocument; HUE_BAND_COUNT] =
                    params.bands.try_into().map_err(|bands: Vec<_>| {
                        Error::graph(format!(
                            "node {} color.hue_bands requires exactly {HUE_BAND_COUNT} bands, got {}",
                            node.id,
                            bands.len()
                        ))
                    })?;
                graph.hue_bands(
                    input_id(node, "image")?,
                    bands.map(|band| HueBandSettings {
                        hue_shift: band.hue_shift,
                        chroma_scale: band.chroma_scale,
                        lightness_offset: band.lightness_offset,
                    }),
                )?;
            }
            "color.black_white_mix" => {
                let params: BlackWhiteMixParams = parse_params(&node.params, &node.id)?;
                graph.black_white_mix(
                    input_id(node, "image")?,
                    BlackWhiteMixSettings {
                        weights: params.weights,
                    },
                )?;
            }
            "spatial.gaussian_blur" => {
                let params: GaussianBlurParams = parse_params(&node.params, &node.id)?;
                graph.gaussian_blur(
                    input_id(node, "image")?,
                    GaussianBlurSettings {
                        sigma: params.sigma,
                    },
                )?;
            }
            "spatial.local_contrast" => {
                let params: LocalContrastParams = parse_params(&node.params, &node.id)?;
                graph.local_contrast(
                    input_id(node, "image")?,
                    LocalContrastSettings {
                        amount: params.amount,
                        sigma: params.sigma,
                    },
                )?;
            }
            "spatial.edge_aware_denoise" => {
                let params: EdgeAwareDenoiseParams = parse_params(&node.params, &node.id)?;
                graph.edge_aware_denoise(
                    input_id(node, "image")?,
                    EdgeAwareDenoiseSettings {
                        amount: params.amount,
                        sigma: params.sigma,
                    },
                )?;
            }
            "geometry.crop" => {
                let params: CropParams = parse_params(&node.params, &node.id)?;
                graph.crop(
                    input_id(node, "image")?,
                    CropSettings {
                        x: params.x,
                        y: params.y,
                        width: params.width,
                        height: params.height,
                    },
                )?;
            }
            "geometry.rotate" => {
                let params: RotateParams = parse_params(&node.params, &node.id)?;
                graph.rotate(
                    input_id(node, "image")?,
                    RotateSettings {
                        degrees: params.degrees,
                    },
                )?;
            }
            "geometry.scale" => {
                let params: ScaleParams = parse_params(&node.params, &node.id)?;
                graph.scale(
                    input_id(node, "image")?,
                    ScaleSettings {
                        width: params.width,
                        height: params.height,
                    },
                )?;
            }
            "color.three_way_grade" => {
                let params: ThreeWayGradeParams = parse_params(&node.params, &node.id)?;
                graph.three_way_grade(
                    input_id(node, "image")?,
                    ThreeWayGradeSettings {
                        shadows: params.shadows.into(),
                        midtones: params.midtones.into(),
                        highlights: params.highlights.into(),
                    },
                )?;
            }
            "composite.blend" => {
                let _: EmptyParams = parse_params(&node.params, &node.id)?;
                graph.blend(
                    input_id(node, "base")?,
                    input_id(node, "adjusted")?,
                    mask_id(node, "mask")?,
                )?;
            }
            "color.selective" => {
                let params: SelectiveColorParams = parse_params(&node.params, &node.id)?;
                graph.selective_color(
                    input_id(node, "image")?,
                    SelectiveColorSettings {
                        hue: params.hue,
                        hue_range: params.hue_range,
                        feather: params.feather,
                        hue_shift: params.hue_shift,
                        saturation_shift: params.saturation_shift,
                        lightness_shift: params.lightness_shift,
                    },
                )?;
            }
            "color.lut_1d" => {
                let params: LutParams = parse_params(&node.params, &node.id)?;
                let lut = graph.lut_nodes.get(&params.id).copied().ok_or_else(|| {
                    Error::graph(format!(
                        "node {} references missing LUT resource {}",
                        node.id, params.id
                    ))
                })?;
                graph.lut1d_with_resource(input_id(node, "image")?, lut)?;
            }
            "color.lut_3d" => {
                let params: LutParams = parse_params(&node.params, &node.id)?;
                let lut = graph.lut_nodes.get(&params.id).copied().ok_or_else(|| {
                    Error::graph(format!(
                        "node {} references missing LUT resource {}",
                        node.id, params.id
                    ))
                })?;
                graph.lut3d_with_resource(input_id(node, "image")?, lut)?;
            }
            "color.convert" => {
                let params: ColorConvertParams = parse_params(&node.params, &node.id)?;
                if params.profile != BUILTIN_COLOR_PROFILE
                    || params.profile_version != BUILTIN_COLOR_PROFILE_VERSION
                {
                    return Err(Error::graph(format!(
                        "node {} uses unsupported color profile {}/{}",
                        node.id, params.profile, params.profile_version
                    )));
                }
                let source = ColorSpace::parse(&params.source)?;
                let destination = ColorSpace::parse(&params.destination)?;
                let input = input_id(node, "image")?;
                if graph.image_color_space(input)? != source {
                    return Err(Error::graph(format!(
                        "node {} declares source {:?} but its input is {:?}",
                        node.id,
                        source.name(),
                        graph.image_color_space(input)?.name()
                    )));
                }
                graph.convert_color_space(input, destination)?;
            }
            "composite.opacity" => {
                let params: OpacityParams = parse_params(&node.params, &node.id)?;
                if params.profile != BUILTIN_COLOR_PROFILE
                    || params.profile_version != BUILTIN_COLOR_PROFILE_VERSION
                {
                    return Err(Error::graph(format!(
                        "node {} uses unsupported color profile {}/{}",
                        node.id, params.profile, params.profile_version
                    )));
                }
                graph.opacity_with_scalar(input_id(node, "image")?, input_id(node, "opacity")?)?;
            }
            "composite.blend_mode" => {
                let params: CompositeParams = parse_params(&node.params, &node.id)?;
                if params.profile != BUILTIN_COLOR_PROFILE
                    || params.profile_version != BUILTIN_COLOR_PROFILE_VERSION
                {
                    return Err(Error::graph(format!(
                        "node {} uses unsupported color profile {}/{}",
                        node.id, params.profile, params.profile_version
                    )));
                }
                graph.composite_with_scalar(
                    input_id(node, "base")?,
                    input_id(node, "top")?,
                    BlendMode::parse(&params.mode)?,
                    input_id(node, "opacity")?,
                )?;
            }
            "mask.luminance_range" => {
                let params: LuminanceRangeMaskParams = parse_params(&node.params, &node.id)?;
                graph.luminance_range_mask(
                    input_id(node, "image")?,
                    LuminanceRangeMaskSettings {
                        low_ev: params.low_ev,
                        high_ev: params.high_ev,
                        feather_ev: params.feather_ev,
                    },
                )?;
            }
            "mask.linear_gradient" => {
                let params: LinearGradientMaskParams = parse_params(&node.params, &node.id)?;
                graph.linear_gradient_mask(
                    input_id(node, "image")?,
                    LinearGradientMaskSettings {
                        start_x: params.start_x,
                        start_y: params.start_y,
                        end_x: params.end_x,
                        end_y: params.end_y,
                    },
                )?;
            }
            "mask.radial" => {
                let params: RadialMaskParams = parse_params(&node.params, &node.id)?;
                graph.radial_mask(
                    input_id(node, "image")?,
                    RadialMaskSettings {
                        center_x: params.center_x,
                        center_y: params.center_y,
                        radius_x: params.radius_x,
                        radius_y: params.radius_y,
                        feather: params.feather,
                    },
                )?;
            }
            "mask.color_range" => {
                let params: ColorRangeMaskParams = parse_params(&node.params, &node.id)?;
                graph.color_range_mask(
                    input_id(node, "image")?,
                    ColorRangeMaskSettings {
                        hue: params.hue,
                        hue_range: params.hue_range,
                        hue_feather: params.hue_feather,
                        low_ev: params.low_ev,
                        high_ev: params.high_ev,
                        feather_ev: params.feather_ev,
                        chroma_min: params.chroma_min,
                        chroma_max: params.chroma_max,
                        chroma_feather: params.chroma_feather,
                    },
                )?;
            }
            "mask.brush" => {
                let params: BrushMaskParams = parse_params(&node.params, &node.id)?;
                graph.brush_mask(
                    input_id(node, "image")?,
                    BrushMaskSettings {
                        strokes: params
                            .strokes
                            .into_iter()
                            .map(|stroke| BrushStroke {
                                points: stroke.points,
                                radius: stroke.radius,
                                hardness: stroke.hardness,
                                flow: stroke.flow,
                                erase: stroke.erase,
                            })
                            .collect(),
                    },
                )?;
            }
            "mask.blur" => {
                let params: MaskBlurParams = parse_params(&node.params, &node.id)?;
                graph.blur_mask(
                    mask_id(node, "mask")?,
                    MaskBlurSettings {
                        sigma: params.sigma,
                    },
                )?;
            }
            "mask.invert" => {
                let _: EmptyParams = parse_params(&node.params, &node.id)?;
                graph.invert_mask(mask_id(node, "mask")?)?;
            }
            "mask.combine" => {
                let params: MaskCombineParams = parse_params(&node.params, &node.id)?;
                graph.combine_masks(
                    mask_id(node, "left")?,
                    mask_id(node, "right")?,
                    MaskCombineOp::parse(&params.operation)?,
                )?;
            }
            "mask.transform" => {
                let _: EmptyParams = parse_params(&node.params, &node.id)?;
                graph.transform_mask(mask_id(node, "mask")?, input_id(node, "target")?)?;
            }
            "output.display" => {
                let params: OutputParams = parse_params(&node.params, &node.id)?;
                let name = names_by_node.get(&index).ok_or_else(|| {
                    Error::graph(format!("output node {} has no output name", node.id))
                })?;
                if params.profile != BUILTIN_COLOR_PROFILE
                    || params.profile_version != BUILTIN_COLOR_PROFILE_VERSION
                {
                    return Err(Error::graph(format!(
                        "node {} uses unsupported color profile {}/{}",
                        node.id, params.profile, params.profile_version
                    )));
                }
                graph.output_named_with_settings(
                    input_id(node, "image")?,
                    OutputSettings {
                        color_space: ColorSpace::parse_output(&params.color_space)?,
                        gamut_mapping: GamutMapping::parse(&params.gamut_mapping)?,
                        dither: DitherMode::parse(&params.dither)?,
                    },
                    name,
                )?;
            }
            _ => unreachable!("node type was validated by node_spec"),
        }
    }

    Ok(graph)
}

fn validate_node_ports(nodes: &[NodeDocument], index: usize, spec: &NodeSpec) -> Result<()> {
    let node = &nodes[index];
    if node.inputs.len() != spec.inputs.len() {
        return Err(Error::graph(format!(
            "node {} type {:?} has {} inputs; expected {}",
            node.id,
            node.node_type,
            node.inputs.len(),
            spec.inputs.len()
        )));
    }
    for (input, expected) in node.inputs.iter().zip(spec.inputs) {
        if input.name != expected.name || input.kind != expected.kind {
            return Err(Error::graph(format!(
                "node {} has input {:?}/{:?}; expected {:?}/{:?}",
                node.id, input.name, input.kind, expected.name, expected.kind
            )));
        }
        let source_index = parse_node_reference(&input.node, index)?;
        let source = &nodes[source_index];
        let Some(port) = source.outputs.iter().find(|port| port.name == input.port) else {
            return Err(Error::graph(format!(
                "node {} input {:?} references missing port {:?} on {}",
                node.id, input.name, input.port, input.node
            )));
        };
        if port.kind != input.kind {
            return Err(Error::graph(format!(
                "node {} input {:?} expects {:?} but {} port {:?} is {:?}",
                node.id, input.name, input.kind, input.node, input.port, port.kind
            )));
        }
    }
    if node.outputs.len() != 1
        || node.outputs[0].name != spec.output.name()
        || node.outputs[0].kind != spec.output
    {
        return Err(Error::graph(format!(
            "node {} type {:?} has invalid output ports",
            node.id, node.node_type
        )));
    }
    Ok(())
}

fn parse_node_reference(value: &str, before: usize) -> Result<usize> {
    let digits = value
        .strip_prefix('n')
        .ok_or_else(|| Error::graph(format!("invalid node reference {value:?}")))?;
    let index = digits
        .parse::<usize>()
        .map_err(|_| Error::graph(format!("invalid node reference {value:?}")))?;
    if format!("n{index}") != value {
        return Err(Error::graph(format!("invalid node reference {value:?}")));
    }
    if index >= before {
        return Err(Error::graph(format!(
            "node reference {value:?} does not point to an earlier node"
        )));
    }
    Ok(index)
}

fn input_id(node: &NodeDocument, name: &str) -> Result<NodeId> {
    node.inputs
        .iter()
        .find(|input| input.name == name)
        .ok_or_else(|| Error::graph(format!("node {} is missing input {name:?}", node.id)))
        .and_then(|input| parse_node_reference(&input.node, usize::MAX).map(|id| id as NodeId))
}

fn mask_id(node: &NodeDocument, name: &str) -> Result<MaskId> {
    input_id(node, name).map(MaskId::from_node_id)
}

fn parse_params<T>(value: &Value, node_id: &str) -> Result<T>
where
    T: for<'de> Deserialize<'de>,
{
    serde_json::from_value(value.clone())
        .map_err(|error| Error::graph(format!("node {node_id} has invalid parameters: {error}")))
}

fn bind_source(source: &SourceIdentity, photos: &[Photo]) -> Result<Arc<Image>> {
    let matching_hash: Vec<_> = photos
        .iter()
        .filter(|photo| photo.source_identity().content_hash == source.content_hash)
        .collect();
    if matching_hash.is_empty() {
        return Err(Error::graph(format!(
            "missing source binding for {}",
            source.content_hash
        )));
    }

    let matching_identity: Vec<_> = matching_hash
        .iter()
        .copied()
        .filter(|photo| photo.source_identity() == source)
        .collect();
    match matching_identity.as_slice() {
        [photo] => Ok(photo.image()),
        [] => {
            let found = matching_hash[0].source_identity();
            Err(Error::graph(format!(
                "source binding for {} is incompatible: expected decoder {}/{}, format {:?}, profile {}; found decoder {}/{}, format {:?}, profile {}",
                source.content_hash,
                source.decoder,
                source.decoder_version,
                source.format,
                source.profile,
                found.decoder,
                found.decoder_version,
                found.format,
                found.profile
            )))
        }
        _ => Err(Error::graph(format!(
            "ambiguous source binding for {}: more than one supplied photo has the same decoder and profile identity",
            source.content_hash
        ))),
    }
}

fn bind_lut(params: &LutResourceParams, luts: &[Lut]) -> Result<Lut> {
    if !is_sha256_identifier(&params.id) {
        return Err(Error::graph(format!(
            "LUT resource id {:?} is not a lowercase sha256 identifier",
            params.id
        )));
    }
    if params.format_version != CUBE_FORMAT_VERSION {
        return Err(Error::graph(format!(
            "LUT resource {} uses unsupported format version {}; expected {}",
            params.id, params.format_version, CUBE_FORMAT_VERSION
        )));
    }
    let matching: Vec<_> = luts.iter().filter(|lut| lut.id() == params.id).collect();
    match matching.as_slice() {
        [lut] if params.matches(lut) => Ok((*lut).clone()),
        [] => Err(Error::graph(format!(
            "missing LUT binding for {}",
            params.id
        ))),
        [_] => Err(Error::graph(format!(
            "LUT binding for {} has metadata incompatible with the graph document",
            params.id
        ))),
        _ => Err(Error::graph(format!(
            "ambiguous LUT binding for {}",
            params.id
        ))),
    }
}

fn bind_raster_mask(params: &RasterMaskParams, masks: &[RasterMask]) -> Result<RasterMask> {
    if !is_sha256_identifier(&params.id) {
        return Err(Error::graph(format!(
            "raster mask resource id {:?} is not a lowercase sha256 identifier",
            params.id
        )));
    }
    if params.format_version != RASTER_MASK_FORMAT_VERSION {
        return Err(Error::graph(format!(
            "raster mask resource {} uses unsupported format version {}; expected {}",
            params.id, params.format_version, RASTER_MASK_FORMAT_VERSION
        )));
    }
    if MaskInterpretation::from_name(&params.interpretation).is_none() {
        return Err(Error::graph(format!(
            "raster mask resource {} has unsupported interpretation {:?}",
            params.id, params.interpretation
        )));
    }
    let matching: Vec<_> = masks.iter().filter(|mask| mask.id() == params.id).collect();
    match matching.as_slice() {
        [mask] if params.matches(mask) => Ok((*mask).clone()),
        [] => Err(Error::graph(format!(
            "missing raster mask binding for {}",
            params.id
        ))),
        [_] => Err(Error::graph(format!(
            "raster mask binding for {} has metadata incompatible with the graph document",
            params.id
        ))),
        _ => Err(Error::graph(format!(
            "ambiguous raster mask binding for {}",
            params.id
        ))),
    }
}

fn node_hash_inner(
    graph: &Graph,
    id: NodeId,
    memo: &mut HashMap<NodeId, String>,
) -> Result<String> {
    if let Some(hash) = memo.get(&id) {
        return Ok(hash.clone());
    }
    let document = encode_node(graph, graph.node(id)?, id)?;
    let inputs = document
        .inputs
        .iter()
        .map(|input| {
            let input_id = parse_node_reference(&input.node, usize::MAX)? as NodeId;
            Ok(NodeHashInput {
                name: input.name.clone(),
                kind: input.kind,
                hash: node_hash_inner(graph, input_id, memo)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let hash_document = NodeHashDocument {
        schema: SCHEMA,
        schema_version: SCHEMA_VERSION,
        node_type: document.node_type,
        version: document.version,
        inputs,
        outputs: document.outputs,
        params: document.params,
    };
    let hash = hash_node_document(&hash_document)
        .map_err(|error| Error::graph(format!("failed to hash node {id}: {error}")))?;
    memo.insert(id, hash.clone());
    Ok(hash)
}

fn hash_node_document(
    document: &NodeHashDocument,
) -> std::result::Result<String, serde_json::Error> {
    let bytes = serde_json::to_vec(document)?;
    Ok(sha256_identifier(&bytes))
}

fn sha256_identifier(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn is_sha256_identifier(value: &str) -> bool {
    let Some(hex) = value.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64
        && hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn mask_combine_name(operation: MaskCombineOp) -> &'static str {
    match operation {
        MaskCombineOp::Add => "add",
        MaskCombineOp::Multiply => "multiply",
        MaskCombineOp::Subtract => "subtract",
    }
}

impl From<ColorWheelSettings> for ColorWheelDocument {
    fn from(settings: ColorWheelSettings) -> Self {
        Self {
            hue: settings.hue,
            strength: settings.strength,
        }
    }
}

impl From<ColorWheelDocument> for ColorWheelSettings {
    fn from(document: ColorWheelDocument) -> Self {
        Self {
            hue: document.hue,
            strength: document.strength,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::MAX_TONE_CURVE_POINTS;

    fn test_image(width: u32, height: u32) -> Image {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&[
                    x as f32 / width as f32,
                    y as f32 / height as f32,
                    0.5,
                    1.0,
                ]);
            }
        }
        Image::new(width, height, pixels).unwrap()
    }

    fn test_photo() -> Photo {
        Photo::for_test(
            test_image(32, 24),
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        )
    }

    fn complete_graph(photo: &Photo) -> Graph {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(32, 24).unwrap();
        let decoded = graph.source(photo);

        let mut image = graph.white_balance(source, 5100.0, 8.0).unwrap();
        image = graph.saturation(image, 1.15).unwrap();
        image = graph.exposure(image, 0.35).unwrap();
        image = graph.contrast(image, 0.12).unwrap();
        image = graph
            .log_tone_curve(
                image,
                vec![(-8.0, -8.0), (-2.0, -2.3), (0.0, 0.0), (8.0, 7.2)],
            )
            .unwrap();
        image = graph
            .black_white_point(
                image,
                BlackWhitePointSettings {
                    black_point: 0.005,
                    white_point: 0.95,
                },
            )
            .unwrap();
        image = graph.shadows(image, 0.15).unwrap();
        image = graph.highlights(image, -0.1).unwrap();
        image = graph.whites(image, 0.2).unwrap();
        image = graph.blacks(image, -0.05).unwrap();
        image = graph
            .rgb_curve(
                image,
                RgbCurveSettings {
                    red: vec![(0.0, 0.0), (0.5, 0.52), (1.0, 1.05)],
                    green: vec![(0.0, 0.0), (1.0, 1.0)],
                    blue: vec![(0.0, 0.01), (0.4, 0.35), (1.0, 0.98)],
                },
            )
            .unwrap();
        image = graph
            .oklch_adjust(
                image,
                OklchAdjustSettings {
                    hue_shift: 12.0,
                    chroma_scale: 1.1,
                    lightness_offset: -0.02,
                },
            )
            .unwrap();
        image = graph
            .hue_bands(
                image,
                std::array::from_fn(|index| HueBandSettings {
                    hue_shift: index as f32 * 2.0 - 7.0,
                    chroma_scale: 1.0 + index as f32 * 0.02,
                    lightness_offset: (index as f32 - 3.5) * 0.002,
                }),
            )
            .unwrap();
        image = graph
            .black_white_mix(
                image,
                BlackWhiteMixSettings {
                    weights: [0.35, 0.5, 0.15],
                },
            )
            .unwrap();
        image = graph
            .three_way_grade(
                image,
                ThreeWayGradeSettings {
                    shadows: ColorWheelSettings {
                        hue: 220.0,
                        strength: 0.15,
                    },
                    midtones: ColorWheelSettings {
                        hue: 30.0,
                        strength: 0.05,
                    },
                    highlights: ColorWheelSettings {
                        hue: 50.0,
                        strength: 0.1,
                    },
                },
            )
            .unwrap();
        image = graph
            .selective_color(
                image,
                SelectiveColorSettings {
                    hue: 145.0,
                    hue_range: 45.0,
                    feather: 8.0,
                    hue_shift: 2.0,
                    saturation_shift: 10.0,
                    lightness_shift: -4.0,
                },
            )
            .unwrap();
        image = graph
            .gaussian_blur(image, GaussianBlurSettings { sigma: 0.006 })
            .unwrap();
        image = graph
            .local_contrast(
                image,
                LocalContrastSettings {
                    amount: 0.2,
                    sigma: 0.004,
                },
            )
            .unwrap();
        image = graph
            .edge_aware_denoise(
                image,
                EdgeAwareDenoiseSettings {
                    amount: 0.25,
                    sigma: 0.0005,
                },
            )
            .unwrap();

        let cropped = graph
            .crop(
                image,
                CropSettings {
                    x: 0.1,
                    y: 0.1,
                    width: 0.8,
                    height: 0.8,
                },
            )
            .unwrap();
        let rotated = graph
            .rotate(cropped, RotateSettings { degrees: 17.0 })
            .unwrap();
        let scaled = graph
            .scale(
                rotated,
                ScaleSettings {
                    width: 18,
                    height: 14,
                },
            )
            .unwrap();
        let cropped_mask = graph
            .linear_gradient_mask(
                cropped,
                LinearGradientMaskSettings {
                    start_x: 0.1,
                    start_y: 0.2,
                    end_x: 0.9,
                    end_y: 0.8,
                },
            )
            .unwrap();
        let transformed_mask = graph.transform_mask(cropped_mask, scaled).unwrap();
        let geometry_adjusted = graph.exposure(scaled, -0.2).unwrap();
        let geometry_mix = graph
            .blend(scaled, geometry_adjusted, transformed_mask)
            .unwrap();

        let adjusted = graph.exposure(image, -0.4).unwrap();
        let luminance = graph
            .luminance_range_mask(
                image,
                LuminanceRangeMaskSettings {
                    low_ev: -1.0,
                    high_ev: 3.0,
                    feather_ev: 0.4,
                },
            )
            .unwrap();
        let gradient = graph
            .linear_gradient_mask(
                decoded,
                LinearGradientMaskSettings {
                    start_x: 0.1,
                    start_y: 0.2,
                    end_x: 0.9,
                    end_y: 0.8,
                },
            )
            .unwrap();
        let radial = graph
            .radial_mask(
                source,
                RadialMaskSettings {
                    center_x: 0.5,
                    center_y: 0.5,
                    radius_x: 0.3,
                    radius_y: 0.2,
                    feather: 0.4,
                },
            )
            .unwrap();
        let color_range = graph
            .color_range_mask(
                image,
                ColorRangeMaskSettings {
                    hue: 25.0,
                    hue_range: 40.0,
                    hue_feather: 10.0,
                    low_ev: -4.0,
                    high_ev: 2.0,
                    feather_ev: 0.5,
                    chroma_min: 0.01,
                    chroma_max: 0.4,
                    chroma_feather: 0.02,
                },
            )
            .unwrap();
        let brush = graph
            .brush_mask(
                image,
                BrushMaskSettings {
                    strokes: vec![
                        BrushStroke {
                            points: vec![[0.2, 0.3], [0.7, 0.6]],
                            radius: 0.08,
                            hardness: 0.5,
                            flow: 0.8,
                            erase: false,
                        },
                        BrushStroke {
                            points: vec![[0.5, 0.5]],
                            radius: 0.02,
                            hardness: 1.0,
                            flow: 1.0,
                            erase: true,
                        },
                    ],
                },
            )
            .unwrap();
        let combined = graph
            .combine_masks(luminance, gradient, MaskCombineOp::Multiply)
            .unwrap();
        let combined = graph
            .combine_masks(combined, radial, MaskCombineOp::Add)
            .unwrap();
        let combined = graph
            .combine_masks(combined, color_range, MaskCombineOp::Subtract)
            .unwrap();
        let combined = graph
            .combine_masks(combined, brush, MaskCombineOp::Multiply)
            .unwrap();
        let inverted = graph.invert_mask(combined).unwrap();
        let blurred = graph
            .blur_mask(inverted, MaskBlurSettings { sigma: 0.012 })
            .unwrap();

        let source_blend = graph.blend(image, decoded, blurred).unwrap();
        let localized = graph.blend(source_blend, adjusted, combined).unwrap();
        graph
            .output_named(localized, ColorSpace::DisplayP3, "main")
            .unwrap();
        graph
            .output_named(image, ColorSpace::Srgb, "linear-proof")
            .unwrap();
        graph
            .output_named(geometry_mix, ColorSpace::Srgb, "geometry")
            .unwrap();
        graph
    }

    fn b08_graph(one_d: &Lut, three_d: &Lut) -> (Graph, NodeId, NodeId) {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(32, 24).unwrap();
        let base = graph.lut3d(source, three_d).unwrap();
        let encoded = graph.convert_color_space(base, ColorSpace::Srgb).unwrap();
        let mapped = graph.lut1d(encoded, one_d).unwrap();
        let working = graph
            .convert_color_space(mapped, ColorSpace::Rec2020Linear)
            .unwrap();
        let top = graph.opacity(working, 0.6).unwrap();
        let composed = graph
            .composite(source, top, BlendMode::Multiply, 0.8)
            .unwrap();
        let output = graph
            .output_with_settings(
                composed,
                OutputSettings {
                    color_space: ColorSpace::DisplayP3,
                    gamut_mapping: GamutMapping::Compress,
                    dither: DitherMode::Ordered8x8,
                },
            )
            .unwrap();
        (graph, mapped, output)
    }

    #[test]
    fn every_node_round_trips_with_byte_stable_json() {
        let photo = test_photo();
        let graph = complete_graph(&photo);
        let first = graph.canonical_bytes().unwrap();
        let second = graph.canonical_bytes().unwrap();
        assert_eq!(first, second);

        let loaded = Graph::from_json(&first, std::slice::from_ref(&photo), &[]).unwrap();
        assert_eq!(loaded.canonical_bytes().unwrap(), first);
        assert_eq!(
            loaded.output_names(),
            vec!["geometry", "linear-proof", "main"]
        );
        assert!(loaded.output_handle("main").is_ok());
        assert!(loaded.output_handle("missing").is_err());

        let mut appended = loaded.clone();
        let appended_source = appended.synthetic_pattern(8, 8).unwrap();
        let appended_image = appended.exposure(appended_source, 0.25).unwrap();
        appended
            .output_named(appended_image, ColorSpace::Srgb, "appended")
            .unwrap();
        let appended_bytes = appended.canonical_bytes().unwrap();
        let reloaded =
            Graph::from_json(&appended_bytes, std::slice::from_ref(&photo), &[]).unwrap();
        assert_eq!(reloaded.canonical_bytes().unwrap(), appended_bytes);
        assert!(reloaded.output_handle("appended").is_ok());

        let document: serde_json::Value = serde_json::from_slice(&first).unwrap();
        assert!(
            document["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .all(|node| node["version"]
                    == node_spec(node["type"].as_str().unwrap()).unwrap().version)
        );
        let types: std::collections::BTreeSet<_> = document["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|node| node["type"].as_str().unwrap())
            .collect();
        assert_eq!(types.len(), 35);
        assert!(types.contains("source.photo"));
        assert!(types.contains("color.white_balance"));
        assert!(types.contains("color.saturation"));
        assert!(types.contains("tone.shadows"));
        assert!(types.contains("tone.highlights"));
        assert!(types.contains("tone.whites"));
        assert!(types.contains("tone.blacks"));
        assert!(types.contains("tone.rgb_curve"));
        assert!(types.contains("color.oklch_adjust"));
        assert!(types.contains("color.hue_bands"));
        assert!(types.contains("color.black_white_mix"));
        assert!(types.contains("spatial.gaussian_blur"));
        assert!(types.contains("spatial.local_contrast"));
        assert!(types.contains("spatial.edge_aware_denoise"));
        assert!(types.contains("geometry.crop"));
        assert!(types.contains("geometry.rotate"));
        assert!(types.contains("geometry.scale"));
        assert!(types.contains("mask.transform"));
    }

    #[test]
    fn source_round_trip_requires_one_exact_content_binding() {
        let photo = test_photo();
        let mut graph = Graph::new();
        let source = graph.source(&photo);
        graph.output(source, ColorSpace::Srgb).unwrap();
        let bytes = graph.canonical_bytes().unwrap();

        assert!(matches!(
            Graph::from_json(&bytes, &[], &[]),
            Err(Error::Graph(message)) if message.contains("missing source binding")
        ));
        assert!(matches!(
            Graph::from_json(&bytes, &[photo.clone(), photo.clone()], &[]),
            Err(Error::Graph(message)) if message.contains("ambiguous source binding")
        ));

        let incompatible = String::from_utf8(bytes.clone()).unwrap().replace(
            "\"decoder_version\":\"0.8.0\"",
            "\"decoder_version\":\"0.7.0\"",
        );
        assert!(matches!(
            Graph::from_json(incompatible.as_bytes(), std::slice::from_ref(&photo), &[]),
            Err(Error::Graph(message)) if message.contains("incompatible")
        ));

        let incompatible_format = String::from_utf8(bytes.clone())
            .unwrap()
            .replace("\"format\":\"TEST\"", "\"format\":\"DNG\"");
        assert!(matches!(
            Graph::from_json(
                incompatible_format.as_bytes(),
                std::slice::from_ref(&photo),
                &[],
            ),
            Err(Error::Graph(message)) if message.contains("incompatible")
        ));

        let incompatible_profile = String::from_utf8(bytes).unwrap().replace(
            "\"camera_model\":\"synthetic fixture\"",
            "\"camera_model\":\"different fixture\"",
        );
        assert!(matches!(
            Graph::from_json(
                incompatible_profile.as_bytes(),
                std::slice::from_ref(&photo),
                &[],
            ),
            Err(Error::Graph(message)) if message.contains("incompatible")
        ));

        assert!(Graph::from_json(b"{}", &[], &[]).is_err());
    }

    #[test]
    fn invalid_documents_fail_with_explicit_graph_errors() {
        let mut graph = Graph::new();
        let source = graph.synthetic_pattern(8, 8).unwrap();
        graph.output(source, ColorSpace::Srgb).unwrap();
        let original = graph.canonical_bytes().unwrap();
        let mutate = |edit: &dyn Fn(&mut Value)| {
            let mut value: Value = serde_json::from_slice(&original).unwrap();
            edit(&mut value);
            Graph::from_json(&serde_json::to_vec(&value).unwrap(), &[], &[])
        };

        assert!(matches!(
            mutate(&|value| value["schema"] = Value::String("other".to_string())),
            Err(Error::Graph(message)) if message.contains("unsupported graph schema")
        ));
        assert!(matches!(
            mutate(&|value| value["schema_version"] = Value::from(2)),
            Err(Error::Graph(message)) if message.contains("unsupported graph schema version")
        ));
        assert!(matches!(
            mutate(&|value| value["unknown"] = Value::Bool(true)),
            Err(Error::Graph(message)) if message.contains("unknown field")
        ));
        assert!(matches!(
            mutate(&|value| value["nodes"][0]["type"] = Value::String("tone.unknown".to_string())),
            Err(Error::Graph(message)) if message.contains("unsupported graph node type")
        ));
        assert!(matches!(
            mutate(&|value| value["nodes"][0]["version"] = Value::from(2)),
            Err(Error::Graph(message)) if message.contains("unsupported version")
        ));
        assert!(matches!(
            mutate(&|value| value["nodes"][1]["inputs"][0]["kind"] = Value::String("audio".to_string())),
            Err(Error::Graph(message)) if message.contains("unknown variant")
        ));
        assert!(matches!(
            mutate(&|value| value["nodes"][1]["inputs"][0]["node"] = Value::String("n1".to_string())),
            Err(Error::Graph(message)) if message.contains("earlier node")
        ));
        assert!(matches!(
            mutate(&|value| value["nodes"][1]["params"]["extra"] = Value::Bool(true)),
            Err(Error::Graph(message)) if message.contains("unknown field")
        ));

        let oversized_curve = format!(
            "{}",
            serde_json::json!({
                "schema": SCHEMA,
                "schema_version": SCHEMA_VERSION,
                "nodes": [
                    {
                        "id": "n0",
                        "type": "source.synthetic",
                        "version": 1,
                        "inputs": [],
                        "outputs": [{"name": "image", "kind": "image"}],
                        "params": {"width": 8, "height": 8}
                    },
                    {
                        "id": "n1",
                        "type": "tone.log_curve",
                        "version": 1,
                        "inputs": [{"name": "image", "kind": "image", "node": "n0", "port": "image"}],
                        "outputs": [{"name": "image", "kind": "image"}],
                        "params": {"points": vec![[0.0_f32, 0.0_f32]; MAX_TONE_CURVE_POINTS + 1]}
                    }
                ],
                "outputs": []
            })
        );
        assert!(Graph::from_json(oversized_curve.as_bytes(), &[], &[]).is_err());
    }

    #[test]
    fn node_hash_is_content_addressed_and_changes_with_parameters() {
        let mut first = Graph::new();
        let source = first.synthetic_pattern(8, 8).unwrap();
        let exposure = first.exposure(source, 0.5).unwrap();

        let mut second = Graph::new();
        let second_source = second.synthetic_pattern(8, 8).unwrap();
        second.exposure(second_source, -1.0).unwrap();
        let second_exposure = second.exposure(second_source, 0.5).unwrap();
        assert_eq!(
            first.node_hash(exposure).unwrap(),
            second.node_hash(second_exposure).unwrap()
        );

        let mut changed = Graph::new();
        let changed_source = changed.synthetic_pattern(8, 8).unwrap();
        let changed_exposure = changed.exposure(changed_source, 0.6).unwrap();
        assert_ne!(
            first.node_hash(exposure).unwrap(),
            changed.node_hash(changed_exposure).unwrap()
        );
        assert!(first.canonical_hash().unwrap().starts_with("sha256:"));
    }

    #[test]
    fn node_hash_changes_when_only_upstream_source_content_changes() {
        let first_photo = test_photo();
        let second_photo = Photo::for_test(
            test_image(32, 24),
            "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        );

        let mut first = Graph::new();
        let first_source = first.source(&first_photo);
        let first_exposure = first.exposure(first_source, 0.5).unwrap();

        let mut second = Graph::new();
        let second_source = second.source(&second_photo);
        let second_exposure = second.exposure(second_source, 0.5).unwrap();

        assert_ne!(
            first.node_hash(first_exposure).unwrap(),
            second.node_hash(second_exposure).unwrap()
        );
    }

    #[test]
    fn node_hash_covers_decoder_version_format_and_camera_profile() {
        fn exposure_hash(photo: &Photo) -> String {
            let mut graph = Graph::new();
            let source = graph.source(photo);
            let exposure = graph.exposure(source, 0.5).unwrap();
            graph.node_hash(exposure).unwrap()
        }

        let content_hash =
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let photo = |decoder: &str, decoder_version: &str, format: &str, camera_model: &str| {
            Photo::for_test_identity(
                test_image(32, 24),
                SourceIdentity {
                    content_hash: content_hash.to_string(),
                    decoder: decoder.to_string(),
                    decoder_version: decoder_version.to_string(),
                    format: format.to_string(),
                    profile: SourceProfile {
                        kind: "rawler-camera-matrix".to_string(),
                        camera_make: "Example".to_string(),
                        camera_model: camera_model.to_string(),
                    },
                },
            )
        };
        let baseline = photo("rawler", "0.8.0", "ARW", "Camera");
        let decoder = photo("other", "0.8.0", "ARW", "Camera");
        let decoder_version = photo("rawler", "0.9.0", "ARW", "Camera");
        let format = photo("rawler", "0.8.0", "DNG", "Camera");
        let profile = photo("rawler", "0.8.0", "ARW", "Camera II");

        let baseline_hash = exposure_hash(&baseline);
        assert_ne!(baseline_hash, exposure_hash(&decoder));
        assert_ne!(baseline_hash, exposure_hash(&decoder_version));
        assert_ne!(baseline_hash, exposure_hash(&format));
        assert_ne!(baseline_hash, exposure_hash(&profile));
    }

    #[test]
    fn node_hash_covers_implementation_version() {
        let document = |version| NodeHashDocument {
            schema: SCHEMA,
            schema_version: SCHEMA_VERSION,
            node_type: "tone.exposure".to_string(),
            version,
            inputs: vec![NodeHashInput {
                name: "image".to_string(),
                kind: PortKind::Image,
                hash: "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                    .to_string(),
            }],
            outputs: vec![PortDocument {
                name: "image".to_string(),
                kind: PortKind::Image,
            }],
            params: serde_json::json!({"ev": 0.5}),
        };

        assert_ne!(
            hash_node_document(&document(1)).unwrap(),
            hash_node_document(&document(2)).unwrap()
        );
    }

    #[test]
    fn b08_resources_profiles_and_output_policy_round_trip_and_hash() {
        let one_d = Lut::identity_1d(7, ColorSpace::Srgb).unwrap();
        let three_d = Lut::identity_3d(5, ColorSpace::Rec2020Linear).unwrap();
        let (graph, mapped, output) = b08_graph(&one_d, &three_d);
        let bytes = graph.canonical_bytes().unwrap();
        let document: Value = serde_json::from_slice(&bytes).unwrap();
        let serialized = String::from_utf8(bytes.clone()).unwrap();
        assert!(serialized.contains(&format!("\"id\":\"{}\"", one_d.id())));
        assert!(serialized.contains("\"format_version\":1"));
        assert!(serialized.contains("\"profile\":\"calotype-builtin-matrix-shaper\""));
        assert!(serialized.contains("\"profile_version\":1"));
        assert!(serialized.contains("\"gamut_mapping\":\"compress\""));
        assert!(serialized.contains("\"dither\":\"ordered-8x8\""));
        assert!(
            document["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|node| node["type"] == "resource.lut")
        );
        assert!(
            document["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|node| node["type"] == "output.display" && node["version"] == 2)
        );

        let loaded = Graph::from_json(&bytes, &[], &[one_d.clone(), three_d.clone()]).unwrap();
        assert_eq!(loaded.canonical_bytes().unwrap(), bytes);
        assert!(matches!(
            Graph::from_json(&bytes, &[], &[]),
            Err(Error::Graph(message)) if message.contains("missing LUT binding")
        ));

        let alternate = Lut::identity_1d(9, ColorSpace::Srgb).unwrap();
        assert_ne!(one_d.id(), alternate.id());
        let (alternate_graph, alternate_mapped, _) = b08_graph(&alternate, &three_d);
        assert_ne!(
            graph.node_hash(mapped).unwrap(),
            alternate_graph.node_hash(alternate_mapped).unwrap()
        );

        let mut output_policy_graph = graph.clone();
        let Node::Output {
            input: composed, ..
        } = graph.node(output).unwrap()
        else {
            panic!("expected output node");
        };
        let policy_output = output_policy_graph
            .output_named_with_settings(
                *composed,
                OutputSettings {
                    color_space: ColorSpace::Srgb,
                    gamut_mapping: GamutMapping::Clip,
                    dither: DitherMode::None,
                },
                "alternate-policy",
            )
            .unwrap();
        assert_ne!(
            graph.node_hash(output).unwrap(),
            output_policy_graph.node_hash(policy_output).unwrap()
        );
    }

    #[test]
    fn profile_version_is_part_of_node_hash_material() {
        let document = |version| NodeHashDocument {
            schema: SCHEMA,
            schema_version: SCHEMA_VERSION,
            node_type: "output.display".to_string(),
            version: 2,
            inputs: vec![NodeHashInput {
                name: "image".to_string(),
                kind: PortKind::Image,
                hash: "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                    .to_string(),
            }],
            outputs: vec![PortDocument {
                name: "output".to_string(),
                kind: PortKind::Output,
            }],
            params: serde_json::json!({
                "color_space": "srgb",
                "gamut_mapping": "clip",
                "dither": "none",
                "profile": BUILTIN_COLOR_PROFILE,
                "profile_version": version
            }),
        };

        assert_ne!(
            hash_node_document(&document(1)).unwrap(),
            hash_node_document(&document(2)).unwrap()
        );
    }
}
