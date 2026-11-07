//! Python bindings for calotype.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use calotype_core::{
    AnalysisDiagnostics as CoreAnalysisDiagnostics, AnalysisOptions, AnalysisPatch,
    BlackWhiteMixSettings, BlackWhitePointSettings, BlendMode, BrushMaskSettings,
    BrushStroke as CoreBrushStroke, CUBE_FORMAT_VERSION, ColorRangeMaskSettings, ColorSpace,
    ColorWheelSettings, CropSettings, DEFAULT_BLACK_WHITE_MIX_WEIGHTS, DitherMode,
    EdgeAwareDenoiseSettings, Engine as CoreEngine, Frame, FrameStats, GamutMapping,
    GaussianBlurSettings, GpuCapabilities, Graph as CoreGraph, HUE_BAND_COUNT, HueBandSettings,
    ImageAnalysis as CoreImageAnalysis, LinearGradientMaskSettings, LocalContrastSettings,
    LuminanceRangeMaskSettings, Lut as CoreLut, MaskAnalysis as CoreMaskAnalysis, MaskBlurSettings,
    MaskCombineOp, MaskId, MaskInterpretation, NodeId, OklchAdjustSettings, OutputSettings,
    PatchStatistics as CorePatchStatistics, Photo as CorePhoto, RadialMaskSettings,
    RasterMask as CoreRasterMask, RenderDiagnostics as CoreRenderDiagnostics, RgbCurveSettings,
    RotateSettings, ScaleSettings, SelectiveColorSettings, ThreeWayGradeSettings, ToneZone,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyByteArray, PyString, PyTuple};

pyo3::create_exception!(
    _native,
    CapabilityError,
    PyRuntimeError,
    "The selected GPU adapter lacks a required execution capability."
);
pyo3::create_exception!(
    _native,
    ImageTooLargeError,
    CapabilityError,
    "The source image exceeds the current GPU execution limit."
);
pyo3::create_exception!(
    _native,
    DecodeError,
    PyRuntimeError,
    "The input file could not be decoded."
);
pyo3::create_exception!(
    _native,
    DecodeLimitError,
    DecodeError,
    "The input file exceeds the decoder's allocation limits."
);
pyo3::create_exception!(
    _native,
    UnsupportedFormatError,
    DecodeError,
    "The input file format is unsupported or ambiguous."
);
pyo3::create_exception!(
    _native,
    UnsupportedProfileError,
    DecodeError,
    "The embedded input color profile is unsupported."
);
pyo3::create_exception!(
    _native,
    GraphError,
    PyValueError,
    "A graph document or source binding is invalid."
);
pyo3::create_exception!(
    _native,
    AnalysisError,
    PyValueError,
    "Inspection parameters or analysis targets are invalid."
);
pyo3::create_exception!(
    _native,
    LutError,
    PyValueError,
    "A LUT file or resource binding is invalid."
);
pyo3::create_exception!(
    _native,
    MaskError,
    PyValueError,
    "A raster mask file or resource is invalid."
);

#[pyclass(module = "calotype._native")]
struct Engine {
    inner: Option<CoreEngine>,
    adapter_info: BTreeMap<String, String>,
    capabilities: GpuCapabilities,
    memory_budget_bytes: u64,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (*, memory_budget_mb=1024))]
    fn new(memory_budget_mb: u64) -> PyResult<Self> {
        let memory_budget_bytes = memory_budget_mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| PyValueError::new_err("memory_budget_mb is too large"))?;
        if memory_budget_bytes == 0 {
            return Err(PyValueError::new_err("memory_budget_mb must be positive"));
        }
        let engine =
            CoreEngine::with_memory_budget(memory_budget_bytes).map_err(to_runtime_error)?;
        let info = engine.adapter_info();
        let capabilities = *engine.capabilities();
        let adapter_info = BTreeMap::from([
            ("name".to_string(), info.name.clone()),
            ("backend".to_string(), info.backend.clone()),
            ("device_type".to_string(), info.device_type.clone()),
            ("driver".to_string(), info.driver.clone()),
        ]);
        Ok(Self {
            inner: Some(engine),
            adapter_info,
            capabilities,
            memory_budget_bytes,
        })
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exception_type: &Bound<'_, PyAny>,
        _exception: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> bool {
        self.close();
        false
    }

    fn close(&mut self) {
        self.inner = None;
    }

    #[getter]
    fn adapter_info(&self) -> BTreeMap<String, String> {
        self.adapter_info.clone()
    }

    #[getter]
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            inner: self.capabilities,
        }
    }

    #[getter]
    fn memory_budget_bytes(&self) -> u64 {
        self.memory_budget_bytes
    }

    #[getter]
    fn cache_used_bytes(&self) -> PyResult<u64> {
        Ok(self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("engine is closed"))?
            .cache_used_bytes())
    }

    fn open(&self, py: Python<'_>, path: PathBuf) -> PyResult<Photo> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("engine is closed"))?;
        let photo = py
            .detach(|| CorePhoto::open(path))
            .map_err(to_runtime_error)?;
        Ok(Photo { inner: photo })
    }

    #[pyo3(signature = (output, *, long_edge=None, cache=true))]
    fn render(
        &self,
        py: Python<'_>,
        output: &Node,
        long_edge: Option<u32>,
        cache: bool,
    ) -> PyResult<RenderResult> {
        let engine = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("engine is closed"))?;
        let graph = output
            .graph
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .clone();
        let output_id = output.id;
        let frame = py
            .detach(|| engine.render_with_cache(&graph, output_id, long_edge, cache))
            .map_err(to_runtime_error)?;
        Ok(RenderResult {
            inner: frame,
            stats: OnceLock::new(),
        })
    }

    #[pyo3(signature = (
        target,
        *,
        bins=256,
        waveform_width=256,
        waveform_levels=256,
        vectorscope_size=256,
        patches=None,
        long_edge=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn analyze<'py>(
        &self,
        py: Python<'py>,
        target: &Bound<'py, PyAny>,
        bins: i64,
        waveform_width: i64,
        waveform_levels: i64,
        vectorscope_size: i64,
        patches: Option<Vec<(f32, f32, f32, f32)>>,
        long_edge: Option<i64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("engine is closed"))?;
        let options = AnalysisOptions {
            bins: analysis_u32("bins", bins)?,
            waveform_width: analysis_u32("waveform_width", waveform_width)?,
            waveform_levels: analysis_u32("waveform_levels", waveform_levels)?,
            vectorscope_size: analysis_u32("vectorscope_size", vectorscope_size)?,
            patches: patches
                .unwrap_or_default()
                .into_iter()
                .map(|(x, y, width, height)| AnalysisPatch {
                    x,
                    y,
                    width,
                    height,
                })
                .collect(),
        };
        let long_edge = long_edge
            .map(|value| analysis_u32("long_edge", value))
            .transpose()?;

        if let Ok(node) = target.cast::<Node>() {
            let (graph, id) = {
                let node = node.try_borrow()?;
                (Arc::clone(&node.graph), node.id)
            };
            let graph = graph
                .lock()
                .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
                .clone();
            let analysis = py
                .detach(|| engine.analyze_image(&graph, id, &options, long_edge))
                .map_err(to_analysis_error)?;
            return Ok(Py::new(py, ImageAnalysis { inner: analysis })?
                .into_bound(py)
                .into_any());
        }

        if let Ok(mask) = target.cast::<Mask>() {
            let (graph, id) = {
                let mask = mask.try_borrow()?;
                (Arc::clone(&mask.graph), mask.id)
            };
            let graph = graph
                .lock()
                .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
                .clone();
            let analysis = py
                .detach(|| engine.analyze_mask(&graph, id, &options, long_edge))
                .map_err(to_analysis_error)?;
            return Ok(Py::new(py, MaskAnalysis { inner: analysis })?
                .into_bound(py)
                .into_any());
        }

        Err(pyo3::exceptions::PyTypeError::new_err(
            "analysis target must be a calotype.Node or calotype.Mask",
        ))
    }
}

#[pyclass(module = "calotype._native")]
struct Capabilities {
    inner: GpuCapabilities,
}

#[pymethods]
impl Capabilities {
    #[getter]
    fn max_texture_dimension_2d(&self) -> u32 {
        self.inner.max_texture_dimension_2d
    }

    #[getter]
    fn max_storage_buffer_binding_size(&self) -> u64 {
        self.inner.max_storage_buffer_binding_size
    }

    #[getter]
    fn max_compute_workgroup_size_x(&self) -> u32 {
        self.inner.max_compute_workgroup_size_x
    }

    #[getter]
    fn max_compute_workgroup_size_y(&self) -> u32 {
        self.inner.max_compute_workgroup_size_y
    }

    #[getter]
    fn max_compute_workgroup_size_z(&self) -> u32 {
        self.inner.max_compute_workgroup_size_z
    }

    #[getter]
    fn max_compute_invocations_per_workgroup(&self) -> u32 {
        self.inner.max_compute_invocations_per_workgroup
    }

    #[getter]
    fn max_compute_workgroups_per_dimension(&self) -> u32 {
        self.inner.max_compute_workgroups_per_dimension
    }

    #[getter]
    fn rgba32float_storage(&self) -> bool {
        self.inner.rgba32float_storage
    }

    #[getter]
    fn r32float_storage(&self) -> bool {
        self.inner.r32float_storage
    }

    #[getter]
    fn rgba8unorm_storage(&self) -> bool {
        self.inner.rgba8unorm_storage
    }

    #[getter]
    fn rgba32float_filterable(&self) -> bool {
        self.inner.rgba32float_filterable
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.Capabilities max_texture_dimension_2d={} max_compute_workgroups_per_dimension={}>",
            self.inner.max_texture_dimension_2d, self.inner.max_compute_workgroups_per_dimension
        )
    }
}

#[pyclass(module = "calotype._native")]
#[derive(Clone)]
struct BrushStroke {
    inner: CoreBrushStroke,
}

#[pymethods]
impl BrushStroke {
    #[new]
    #[pyo3(signature = (points, *, radius=0.1, hardness=0.5, flow=1.0, erase=false))]
    fn new(points: Vec<(f32, f32)>, radius: f32, hardness: f32, flow: f32, erase: bool) -> Self {
        Self {
            inner: CoreBrushStroke {
                points: points.into_iter().map(|(x, y)| [x, y]).collect(),
                radius,
                hardness,
                flow,
                erase,
            },
        }
    }

    #[getter]
    fn points(&self) -> Vec<(f32, f32)> {
        self.inner.points.iter().map(|[x, y]| (*x, *y)).collect()
    }

    #[getter]
    fn radius(&self) -> f32 {
        self.inner.radius
    }

    #[getter]
    fn hardness(&self) -> f32 {
        self.inner.hardness
    }

    #[getter]
    fn flow(&self) -> f32 {
        self.inner.flow
    }

    #[getter]
    fn erase(&self) -> bool {
        self.inner.erase
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.BrushStroke points={} radius={} hardness={} flow={} erase={}>",
            self.inner.points.len(),
            self.inner.radius,
            self.inner.hardness,
            self.inner.flow,
            self.inner.erase
        )
    }
}

#[pyclass(module = "calotype._native")]
#[derive(Clone)]
struct Lut {
    inner: CoreLut,
}

#[pymethods]
impl Lut {
    #[staticmethod]
    #[pyo3(signature = (path, *, color_space="rec2020-linear"))]
    fn from_cube(py: Python<'_>, path: PathBuf, color_space: &str) -> PyResult<Self> {
        let color_space = ColorSpace::parse(color_space).map_err(to_value_error)?;
        let inner = py
            .detach(move || CoreLut::from_cube(path, color_space))
            .map_err(to_lut_error)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (size, *, color_space="rec2020-linear"))]
    fn identity_1d(size: u32, color_space: &str) -> PyResult<Self> {
        let color_space = ColorSpace::parse(color_space).map_err(to_value_error)?;
        let inner = CoreLut::identity_1d(size, color_space).map_err(to_lut_error)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (size, *, color_space="rec2020-linear"))]
    fn identity_3d(size: u32, color_space: &str) -> PyResult<Self> {
        let color_space = ColorSpace::parse(color_space).map_err(to_value_error)?;
        let inner = CoreLut::identity_3d(size, color_space).map_err(to_lut_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn id(&self) -> &str {
        self.inner.id()
    }

    #[getter]
    fn format_version(&self) -> u32 {
        CUBE_FORMAT_VERSION
    }

    #[getter]
    fn color_space(&self) -> &'static str {
        self.inner.color_space().name()
    }

    #[getter]
    fn dimension(&self) -> &'static str {
        self.inner.dimension().name()
    }

    #[getter]
    fn size(&self) -> u32 {
        self.inner.size()
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.Lut dimension={} size={} color_space={} id={}>",
            self.inner.dimension().name(),
            self.inner.size(),
            self.inner.color_space().name(),
            self.inner.id()
        )
    }
}

#[pyclass(module = "calotype._native")]
#[derive(Clone)]
struct RasterMask {
    inner: CoreRasterMask,
}

#[pymethods]
impl RasterMask {
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = py
            .detach(|| CoreRasterMask::from_file(path))
            .map_err(to_mask_error)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: Vec<u8>) -> PyResult<Self> {
        let inner = py
            .detach(|| CoreRasterMask::from_bytes(&data))
            .map_err(to_mask_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn id(&self) -> &str {
        self.inner.id()
    }

    #[getter]
    fn format_version(&self) -> u32 {
        calotype_core::RASTER_MASK_FORMAT_VERSION
    }

    #[getter]
    fn format(&self) -> &str {
        self.inner.format()
    }

    #[getter]
    fn width(&self) -> u32 {
        self.inner.width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn orientation(&self) -> u16 {
        self.inner.orientation()
    }

    #[getter]
    fn interpretation(&self) -> &'static str {
        match self.inner.interpretation() {
            MaskInterpretation::Grayscale => "grayscale",
            MaskInterpretation::Alpha => "alpha",
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.RasterMask format={} size={}x{} interpretation={} id={}>",
            self.inner.format(),
            self.inner.width(),
            self.inner.height(),
            match self.inner.interpretation() {
                MaskInterpretation::Grayscale => "grayscale",
                MaskInterpretation::Alpha => "alpha",
            },
            self.inner.id()
        )
    }
}

#[pyclass(module = "calotype._native")]
#[derive(Clone)]
struct Graph {
    inner: Arc<Mutex<CoreGraph>>,
}

#[pymethods]
impl Graph {
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(CoreGraph::new())),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (document, *, sources=None, luts=None, masks=None))]
    fn from_json(
        py: Python<'_>,
        document: &str,
        sources: Option<Vec<Py<Photo>>>,
        luts: Option<Vec<Py<Lut>>>,
        masks: Option<Vec<Py<RasterMask>>>,
    ) -> PyResult<Self> {
        let bindings = source_bindings(py, sources)?;
        let lut_bindings = lut_bindings(py, luts);
        let mask_bindings = raster_mask_bindings(py, masks);
        let document = document.as_bytes().to_vec();
        let graph = py
            .detach(move || {
                CoreGraph::from_json_with_masks(&document, &bindings, &lut_bindings, &mask_bindings)
            })
            .map_err(to_graph_error)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(graph)),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, *, sources=None, luts=None, masks=None))]
    fn load(
        py: Python<'_>,
        path: PathBuf,
        sources: Option<Vec<Py<Photo>>>,
        luts: Option<Vec<Py<Lut>>>,
        masks: Option<Vec<Py<RasterMask>>>,
    ) -> PyResult<Self> {
        let bindings = source_bindings(py, sources)?;
        let lut_bindings = lut_bindings(py, luts);
        let mask_bindings = raster_mask_bindings(py, masks);
        let graph = py
            .detach(move || {
                CoreGraph::load_with_masks(path, &bindings, &lut_bindings, &mask_bindings)
            })
            .map_err(to_graph_error)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(graph)),
        })
    }

    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        let graph = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .clone();
        let bytes = py
            .detach(move || graph.canonical_bytes())
            .map_err(to_graph_error)?;
        String::from_utf8(bytes)
            .map_err(|error| GraphError::new_err(format!("serialized graph is not UTF-8: {error}")))
    }

    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let bytes = {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
                .canonical_bytes()
                .map_err(to_graph_error)?
        };
        py.detach(move || std::fs::write(path, bytes))
            .map_err(|error| to_graph_error(error.into()))
    }

    #[pyo3(signature = (*, width=1600, height=1000))]
    fn synthetic_pattern(&self, width: u32, height: u32) -> PyResult<Node> {
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .synthetic_pattern(width, height)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    fn source(&self, photo: &Photo) -> PyResult<Node> {
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .source(&photo.inner);
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, ev))]
    fn exposure(&self, image: &Node, ev: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .exposure(image.id, ev)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, temperature=6500.0, tint=0.0))]
    fn white_balance(&self, image: &Node, temperature: f32, tint: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .white_balance(image.id, temperature, tint)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, amount=1.0))]
    fn saturation(&self, image: &Node, amount: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .saturation(image.id, amount)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, amount=0.0))]
    fn contrast(&self, image: &Node, amount: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .contrast(image.id, amount)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, amount=0.0))]
    fn shadows(&self, image: &Node, amount: f32) -> PyResult<Node> {
        self.tone_zone(image, ToneZone::Shadows, amount)
    }

    #[pyo3(signature = (image, *, amount=0.0))]
    fn highlights(&self, image: &Node, amount: f32) -> PyResult<Node> {
        self.tone_zone(image, ToneZone::Highlights, amount)
    }

    #[pyo3(signature = (image, *, amount=0.0))]
    fn whites(&self, image: &Node, amount: f32) -> PyResult<Node> {
        self.tone_zone(image, ToneZone::Whites, amount)
    }

    #[pyo3(signature = (image, *, amount=0.0))]
    fn blacks(&self, image: &Node, amount: f32) -> PyResult<Node> {
        self.tone_zone(image, ToneZone::Blacks, amount)
    }

    #[pyo3(signature = (image, *, red, green, blue))]
    fn rgb_curve(
        &self,
        image: &Node,
        red: Vec<(f32, f32)>,
        green: Vec<(f32, f32)>,
        blue: Vec<(f32, f32)>,
    ) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .rgb_curve(image.id, RgbCurveSettings { red, green, blue })
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (
        image,
        *,
        hue_shift=0.0,
        chroma_scale=1.0,
        lightness_offset=0.0
    ))]
    fn oklch_adjust(
        &self,
        image: &Node,
        hue_shift: f32,
        chroma_scale: f32,
        lightness_offset: f32,
    ) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .oklch_adjust(
                image.id,
                OklchAdjustSettings {
                    hue_shift,
                    chroma_scale,
                    lightness_offset,
                },
            )
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, bands))]
    fn hue_bands(&self, image: &Node, bands: Vec<(f32, f32, f32)>) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let bands: [(f32, f32, f32); HUE_BAND_COUNT] =
            bands.try_into().map_err(|bands: Vec<_>| {
                PyValueError::new_err(format!(
                    "hue bands requires exactly {HUE_BAND_COUNT} (hue_shift, chroma_scale, lightness_offset) entries; got {}",
                    bands.len()
                ))
            })?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .hue_bands(
                image.id,
                bands.map(
                    |(hue_shift, chroma_scale, lightness_offset)| HueBandSettings {
                        hue_shift,
                        chroma_scale,
                        lightness_offset,
                    },
                ),
            )
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, weights=None))]
    fn black_white_mix(&self, image: &Node, weights: Option<Vec<f32>>) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let weights = weights.unwrap_or_else(|| DEFAULT_BLACK_WHITE_MIX_WEIGHTS.to_vec());
        let weights: [f32; 3] = weights.try_into().map_err(|weights: Vec<_>| {
            PyValueError::new_err(format!(
                "black-white mix requires exactly 3 weights; got {}",
                weights.len()
            ))
        })?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .black_white_mix(image.id, BlackWhiteMixSettings { weights })
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, sigma=0.0))]
    fn gaussian_blur(&self, image: &Node, sigma: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .gaussian_blur(image.id, GaussianBlurSettings { sigma })
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, amount=0.0, sigma=0.01))]
    fn local_contrast(&self, image: &Node, amount: f32, sigma: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .local_contrast(image.id, LocalContrastSettings { amount, sigma })
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, amount=0.0, sigma=0.0005))]
    fn edge_aware_denoise(&self, image: &Node, amount: f32, sigma: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .edge_aware_denoise(image.id, EdgeAwareDenoiseSettings { amount, sigma })
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, x, y, width, height))]
    fn crop(&self, image: &Node, x: f32, y: f32, width: f32, height: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .crop(
                image.id,
                CropSettings {
                    x,
                    y,
                    width,
                    height,
                },
            )
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, degrees=0.0))]
    fn rotate(&self, image: &Node, degrees: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .rotate(image.id, RotateSettings { degrees })
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, width, height))]
    fn scale(&self, image: &Node, width: u32, height: u32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .scale(image.id, ScaleSettings { width, height })
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, points))]
    fn log_tone_curve(&self, image: &Node, points: Vec<(f32, f32)>) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .log_tone_curve(image.id, points)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, black_point=0.0, white_point=1.0))]
    fn black_white_point(
        &self,
        image: &Node,
        black_point: f32,
        white_point: f32,
    ) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .black_white_point(
                image.id,
                BlackWhitePointSettings {
                    black_point,
                    white_point,
                },
            )
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (
        image,
        *,
        shadows_hue=0.0,
        shadows_strength=0.0,
        midtones_hue=0.0,
        midtones_strength=0.0,
        highlights_hue=0.0,
        highlights_strength=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn three_way_grade(
        &self,
        image: &Node,
        shadows_hue: f32,
        shadows_strength: f32,
        midtones_hue: f32,
        midtones_strength: f32,
        highlights_hue: f32,
        highlights_strength: f32,
    ) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .three_way_grade(
                image.id,
                ThreeWayGradeSettings {
                    shadows: ColorWheelSettings {
                        hue: shadows_hue,
                        strength: shadows_strength,
                    },
                    midtones: ColorWheelSettings {
                        hue: midtones_hue,
                        strength: midtones_strength,
                    },
                    highlights: ColorWheelSettings {
                        hue: highlights_hue,
                        strength: highlights_strength,
                    },
                },
            )
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (image, *, low_ev=-4.0, high_ev=2.0, feather_ev=0.5))]
    fn luminance_range_mask(
        &self,
        image: &Node,
        low_ev: f32,
        high_ev: f32,
        feather_ev: f32,
    ) -> PyResult<Mask> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .luminance_range_mask(
                image.id,
                LuminanceRangeMaskSettings {
                    low_ev,
                    high_ev,
                    feather_ev,
                },
            )
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    #[pyo3(signature = (
        image,
        *,
        start_x=0.5,
        start_y=0.0,
        end_x=0.5,
        end_y=1.0
    ))]
    fn linear_gradient_mask(
        &self,
        image: &Node,
        start_x: f32,
        start_y: f32,
        end_x: f32,
        end_y: f32,
    ) -> PyResult<Mask> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .linear_gradient_mask(
                image.id,
                LinearGradientMaskSettings {
                    start_x,
                    start_y,
                    end_x,
                    end_y,
                },
            )
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    #[pyo3(signature = (
        image,
        *,
        center_x=0.5,
        center_y=0.5,
        radius_x=0.25,
        radius_y=0.25,
        feather=0.5
    ))]
    fn radial_mask(
        &self,
        image: &Node,
        center_x: f32,
        center_y: f32,
        radius_x: f32,
        radius_y: f32,
        feather: f32,
    ) -> PyResult<Mask> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .radial_mask(
                image.id,
                RadialMaskSettings {
                    center_x,
                    center_y,
                    radius_x,
                    radius_y,
                    feather,
                },
            )
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    #[pyo3(signature = (
        image,
        *,
        hue,
        hue_range=60.0,
        hue_feather=10.0,
        low_ev=-4.0,
        high_ev=2.0,
        feather_ev=0.5,
        chroma_min=0.01,
        chroma_max=0.4,
        chroma_feather=0.02
    ))]
    #[allow(clippy::too_many_arguments)]
    fn color_range_mask(
        &self,
        image: &Node,
        hue: f32,
        hue_range: f32,
        hue_feather: f32,
        low_ev: f32,
        high_ev: f32,
        feather_ev: f32,
        chroma_min: f32,
        chroma_max: f32,
        chroma_feather: f32,
    ) -> PyResult<Mask> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .color_range_mask(
                image.id,
                ColorRangeMaskSettings {
                    hue,
                    hue_range,
                    hue_feather,
                    low_ev,
                    high_ev,
                    feather_ev,
                    chroma_min,
                    chroma_max,
                    chroma_feather,
                },
            )
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    #[pyo3(signature = (image, *, strokes))]
    fn brush_mask(
        &self,
        py: Python<'_>,
        image: &Node,
        strokes: Vec<Py<BrushStroke>>,
    ) -> PyResult<Mask> {
        self.ensure_same_graph(image)?;
        let settings = BrushMaskSettings {
            strokes: strokes
                .iter()
                .map(|stroke| stroke.borrow(py).inner.clone())
                .collect(),
        };
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .brush_mask(image.id, settings)
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    fn import_mask(&self, image: &Node, mask: &RasterMask) -> PyResult<Mask> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .import_mask(image.id, &mask.inner)
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    fn transform_mask(&self, mask: &Mask, target_image: &Node) -> PyResult<Mask> {
        self.ensure_same_mask(mask)?;
        self.ensure_same_graph(target_image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .transform_mask(mask.id, target_image.id)
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    fn invert_mask(&self, mask: &Mask) -> PyResult<Mask> {
        self.ensure_same_mask(mask)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .invert_mask(mask.id)
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    #[pyo3(signature = (mask, *, sigma=0.01))]
    fn blur_mask(&self, mask: &Mask, sigma: f32) -> PyResult<Mask> {
        self.ensure_same_mask(mask)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .blur_mask(mask.id, MaskBlurSettings { sigma })
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    #[pyo3(signature = (left, right, *, operation="multiply"))]
    fn combine_masks(&self, left: &Mask, right: &Mask, operation: &str) -> PyResult<Mask> {
        self.ensure_same_mask(left)?;
        self.ensure_same_mask(right)?;
        let operation = MaskCombineOp::parse(operation).map_err(to_value_error)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .combine_masks(left.id, right.id, operation)
            .map_err(to_value_error)?;
        Ok(self.mask(id))
    }

    fn blend(&self, base: &Node, adjusted: &Node, mask: &Mask) -> PyResult<Node> {
        self.ensure_same_graph(base)?;
        self.ensure_same_graph(adjusted)?;
        self.ensure_same_mask(mask)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .blend(base.id, adjusted.id, mask.id)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (
        image,
        *,
        hue,
        hue_range=60.0,
        feather=10.0,
        hue_shift=0.0,
        saturation_shift=0.0,
        lightness_shift=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn selective_color(
        &self,
        image: &Node,
        hue: f32,
        hue_range: f32,
        feather: f32,
        hue_shift: f32,
        saturation_shift: f32,
        lightness_shift: f32,
    ) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .selective_color(
                image.id,
                SelectiveColorSettings {
                    hue,
                    hue_range,
                    feather,
                    hue_shift,
                    saturation_shift,
                    lightness_shift,
                },
            )
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    fn lut1d(&self, image: &Node, lut: &Lut) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .lut1d(image.id, &lut.inner)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    fn lut3d(&self, image: &Node, lut: &Lut) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .lut3d(image.id, &lut.inner)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    fn convert_color_space(&self, image: &Node, color_space: &str) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let color_space = ColorSpace::parse(color_space).map_err(to_value_error)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .convert_color_space(image.id, color_space)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    fn opacity(&self, image: &Node, opacity: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .opacity(image.id, opacity)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (base, top, *, mode="normal", opacity=1.0))]
    fn composite(&self, base: &Node, top: &Node, mode: &str, opacity: f32) -> PyResult<Node> {
        self.ensure_same_graph(base)?;
        self.ensure_same_graph(top)?;
        let mode = BlendMode::parse(mode).map_err(to_value_error)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .composite(base.id, top.id, mode, opacity)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[pyo3(signature = (
        image,
        *,
        color_space="srgb",
        gamut_mapping="clip",
        dither="none",
        name=None
    ))]
    fn output(
        &self,
        image: &Node,
        color_space: &str,
        gamut_mapping: &str,
        dither: &str,
        name: Option<&str>,
    ) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let settings = OutputSettings {
            color_space: ColorSpace::parse_output(color_space).map_err(to_value_error)?,
            gamut_mapping: GamutMapping::parse(gamut_mapping).map_err(to_value_error)?,
            dither: DitherMode::parse(dither).map_err(to_value_error)?,
        };
        let mut graph = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?;
        let id = match name {
            Some(name) => graph.output_named_with_settings(image.id, settings, name),
            None => graph.output_with_settings(image.id, settings),
        }
        .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    fn output_handle(&self, name: &str) -> PyResult<Node> {
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .output_handle(name)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    #[getter]
    fn output_names(&self) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .output_names())
    }
}

impl Graph {
    fn tone_zone(&self, image: &Node, zone: ToneZone, amount: f32) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let id = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?
            .tone_zone(image.id, zone, amount)
            .map_err(to_value_error)?;
        Ok(self.node(id))
    }

    fn node(&self, id: NodeId) -> Node {
        Node {
            graph: Arc::clone(&self.inner),
            id,
        }
    }

    fn mask(&self, id: MaskId) -> Mask {
        Mask {
            graph: Arc::clone(&self.inner),
            id,
        }
    }

    fn ensure_same_graph(&self, node: &Node) -> PyResult<()> {
        self.ensure_graph(&node.graph)
    }

    fn ensure_same_mask(&self, mask: &Mask) -> PyResult<()> {
        self.ensure_graph(&mask.graph)
    }

    fn ensure_graph(&self, graph: &Arc<Mutex<CoreGraph>>) -> PyResult<()> {
        if Arc::ptr_eq(&self.inner, graph) {
            Ok(())
        } else {
            Err(PyValueError::new_err(
                "object belongs to a different graph instance",
            ))
        }
    }
}

#[pyclass(module = "calotype._native")]
#[derive(Clone)]
struct Photo {
    inner: CorePhoto,
}

#[pymethods]
impl Photo {
    #[getter]
    fn width(&self) -> u32 {
        self.inner.width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn format(&self) -> &str {
        self.inner.format()
    }

    #[getter]
    fn decoder(&self) -> String {
        self.inner.decoder()
    }

    #[getter]
    fn source_hash(&self) -> &str {
        self.inner.source_hash()
    }

    #[getter]
    fn color_profile(&self) -> &str {
        self.inner.color_profile()
    }

    #[getter]
    fn camera_profile(&self) -> Option<&str> {
        self.inner.camera_profile()
    }

    #[getter]
    fn camera_make(&self) -> Option<&str> {
        self.inner.camera_make()
    }

    #[getter]
    fn camera_model(&self) -> Option<&str> {
        self.inner.camera_model()
    }

    #[getter]
    fn lens_model(&self) -> Option<&str> {
        self.inner.lens_model()
    }

    #[getter]
    fn orientation(&self) -> Option<u16> {
        self.inner.orientation()
    }

    #[getter]
    fn metadata(&self) -> BTreeMap<String, String> {
        let mut metadata = BTreeMap::from([
            ("decoder".to_string(), self.inner.decoder().to_string()),
            ("format".to_string(), self.inner.format().to_string()),
            (
                "source_hash".to_string(),
                self.inner.source_hash().to_string(),
            ),
            (
                "color_profile".to_string(),
                self.inner.color_profile().to_string(),
            ),
        ]);
        if let Some(camera_profile) = self.inner.camera_profile() {
            metadata.insert("camera_profile".to_string(), camera_profile.to_string());
        }
        if let Some(camera_make) = self.inner.camera_make() {
            metadata.insert("camera_make".to_string(), camera_make.to_string());
        }
        if let Some(camera_model) = self.inner.camera_model() {
            metadata.insert("camera_model".to_string(), camera_model.to_string());
        }
        if let Some(lens_model) = self.inner.lens_model() {
            metadata.insert("lens_model".to_string(), lens_model.to_string());
        }
        if let Some(orientation) = self.inner.orientation() {
            metadata.insert("orientation".to_string(), orientation.to_string());
        }
        metadata
    }

    fn __repr__(&self) -> String {
        match (self.inner.camera_make(), self.inner.camera_model()) {
            (Some(make), Some(model)) => format!(
                "<calotype.Photo format={} camera={make} {model} size={}x{}>",
                self.inner.format(),
                self.inner.width(),
                self.inner.height()
            ),
            _ => format!(
                "<calotype.Photo format={} profile={} size={}x{}>",
                self.inner.format(),
                self.inner.color_profile(),
                self.inner.width(),
                self.inner.height()
            ),
        }
    }
}

#[pyclass(module = "calotype._native")]
struct Node {
    graph: Arc<Mutex<CoreGraph>>,
    id: NodeId,
}

#[pymethods]
impl Node {
    fn __repr__(&self) -> String {
        format!("<calotype.Node id={}>", self.id)
    }
}

#[pyclass(module = "calotype._native")]
struct Mask {
    graph: Arc<Mutex<CoreGraph>>,
    id: MaskId,
}

#[pymethods]
impl Mask {
    fn __repr__(&self) -> String {
        "<calotype.Mask>".to_string()
    }
}

#[pyclass(module = "calotype._native")]
struct RenderDiagnostics {
    inner: CoreRenderDiagnostics,
}

#[pymethods]
impl RenderDiagnostics {
    #[getter]
    fn definition_width(&self) -> u32 {
        self.inner.definition_width
    }

    #[getter]
    fn definition_height(&self) -> u32 {
        self.inner.definition_height
    }

    #[getter]
    fn execution_width(&self) -> u32 {
        self.inner.execution_width
    }

    #[getter]
    fn execution_height(&self) -> u32 {
        self.inner.execution_height
    }

    #[getter]
    fn resampling_policy(&self) -> &'static str {
        self.inner.resampling_policy.name()
    }

    #[getter]
    fn cache_hits(&self) -> u32 {
        self.inner.cache_hits
    }

    #[getter]
    fn cache_misses(&self) -> u32 {
        self.inner.cache_misses
    }

    #[getter]
    fn cache_evictions(&self) -> u64 {
        self.inner.cache_evictions
    }

    #[getter]
    fn cache_used_bytes(&self) -> u64 {
        self.inner.cache_used_bytes
    }

    #[getter]
    fn cache_budget_bytes(&self) -> u64 {
        self.inner.cache_budget_bytes
    }

    #[getter]
    fn cache_bypassed(&self) -> bool {
        self.inner.cache_bypassed
    }

    #[getter]
    fn execution_mode(&self) -> &'static str {
        self.inner.execution_mode.name()
    }

    #[getter]
    fn tile_width(&self) -> u32 {
        self.inner.tile_width
    }

    #[getter]
    fn tile_height(&self) -> u32 {
        self.inner.tile_height
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.RenderDiagnostics definition={}x{} execution={}x{} resampling={} mode={} tile={}x{} cache_hits={} cache_misses={} cache_used_bytes={}>",
            self.inner.definition_width,
            self.inner.definition_height,
            self.inner.execution_width,
            self.inner.execution_height,
            self.inner.resampling_policy.name(),
            self.inner.execution_mode.name(),
            self.inner.tile_width,
            self.inner.tile_height,
            self.inner.cache_hits,
            self.inner.cache_misses,
            self.inner.cache_used_bytes
        )
    }
}

#[pyclass(module = "calotype._native")]
struct RenderResult {
    inner: Frame,
    stats: OnceLock<FrameStats>,
}

#[pymethods]
impl RenderResult {
    #[getter]
    fn width(&self) -> u32 {
        self.inner.width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn color_space(&self) -> &'static str {
        self.inner.color_space().name()
    }

    #[getter]
    fn render_time_ms(&self) -> f64 {
        self.inner.render_time_ms()
    }

    #[getter]
    fn diagnostics(&self) -> RenderDiagnostics {
        RenderDiagnostics {
            inner: self.inner.diagnostics(),
        }
    }

    #[getter]
    fn stats(&self, py: Python<'_>) -> Statistics {
        if let Some(stats) = self.stats.get() {
            return Statistics { inner: *stats };
        }
        let stats = py.detach(|| self.inner.stats());
        let _ = self.stats.set(stats);
        Statistics {
            inner: *self.stats.get().expect("stats were initialized"),
        }
    }

    #[pyo3(signature = (*, max_edge=1024))]
    fn to_numpy<'py>(&self, py: Python<'py>, max_edge: u32) -> PyResult<Bound<'py, PyAny>> {
        if max_edge == 0 {
            return Err(PyValueError::new_err("max_edge must be positive"));
        }
        let rgb = py
            .detach(|| self.inner.to_rgb8(Some(max_edge)))
            .map_err(to_runtime_error)?;
        let numpy = py.import("numpy")?;
        let buffer = PyByteArray::new(py, rgb.pixels());
        let array = numpy.call_method1("frombuffer", (buffer, PyString::new(py, "uint8")))?;
        array.call_method1(
            "reshape",
            ((rgb.height() as usize, rgb.width() as usize, 3usize),),
        )
    }

    #[pyo3(signature = (path, *, quality=90))]
    fn save(&self, path: PathBuf, quality: u8) -> PyResult<()> {
        self.inner.save(path, quality).map_err(to_runtime_error)
    }
}

#[pyclass(module = "calotype._native")]
struct Statistics {
    inner: FrameStats,
}

#[pyclass(module = "calotype._native")]
struct AnalysisDiagnostics {
    inner: CoreAnalysisDiagnostics,
}

#[pymethods]
impl AnalysisDiagnostics {
    #[getter]
    fn definition_width(&self) -> u32 {
        self.inner.definition_width
    }

    #[getter]
    fn definition_height(&self) -> u32 {
        self.inner.definition_height
    }

    #[getter]
    fn execution_width(&self) -> u32 {
        self.inner.execution_width
    }

    #[getter]
    fn execution_height(&self) -> u32 {
        self.inner.execution_height
    }

    #[getter]
    fn resampling_policy(&self) -> &'static str {
        self.inner.resampling_policy.name()
    }

    #[getter]
    fn analysis_space(&self) -> &str {
        &self.inner.analysis_space
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.AnalysisDiagnostics definition={}x{} execution={}x{} resampling={} space={}>",
            self.inner.definition_width,
            self.inner.definition_height,
            self.inner.execution_width,
            self.inner.execution_height,
            self.inner.resampling_policy.name(),
            self.inner.analysis_space
        )
    }
}

#[pyclass(module = "calotype._native")]
struct PatchStatistics {
    inner: CorePatchStatistics,
}

#[pymethods]
impl PatchStatistics {
    #[getter]
    fn x(&self) -> f32 {
        self.inner.x
    }

    #[getter]
    fn y(&self) -> f32 {
        self.inner.y
    }

    #[getter]
    fn width(&self) -> f32 {
        self.inner.width
    }

    #[getter]
    fn height(&self) -> f32 {
        self.inner.height
    }

    #[getter]
    fn pixel_count(&self) -> u64 {
        self.inner.pixel_count
    }

    #[getter]
    fn rgb_mean(&self) -> (f64, f64, f64) {
        self.inner.rgb_mean.into()
    }

    #[getter]
    fn rgb_min(&self) -> (f64, f64, f64) {
        self.inner.rgb_min.into()
    }

    #[getter]
    fn rgb_max(&self) -> (f64, f64, f64) {
        self.inner.rgb_max.into()
    }

    #[getter]
    fn luminance_mean(&self) -> f64 {
        self.inner.luminance_mean
    }

    #[getter]
    fn luminance_min(&self) -> f64 {
        self.inner.luminance_min
    }

    #[getter]
    fn luminance_max(&self) -> f64 {
        self.inner.luminance_max
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.PatchStatistics xy=({:.4},{:.4}) size=({:.4},{:.4}) pixels={} rgb_mean=({:.4},{:.4},{:.4})>",
            self.inner.x,
            self.inner.y,
            self.inner.width,
            self.inner.height,
            self.inner.pixel_count,
            self.inner.rgb_mean[0],
            self.inner.rgb_mean[1],
            self.inner.rgb_mean[2]
        )
    }
}

#[pyclass(module = "calotype._native")]
struct ImageAnalysis {
    inner: CoreImageAnalysis,
}

#[pymethods]
impl ImageAnalysis {
    #[getter]
    fn target_kind(&self) -> &'static str {
        self.inner.target_kind
    }

    #[getter]
    fn diagnostics(&self) -> AnalysisDiagnostics {
        AnalysisDiagnostics {
            inner: self.inner.diagnostics.clone(),
        }
    }

    #[getter]
    fn bins(&self) -> u32 {
        self.inner.bins
    }

    #[getter]
    fn pixel_count(&self) -> u64 {
        self.inner.pixel_count
    }

    #[getter]
    fn rgb_histogram<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_u64(
            py,
            &self.inner.rgb_histogram,
            &[3, self.inner.bins as usize],
        )
    }

    #[getter]
    fn luminance_histogram<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_u64(
            py,
            &self.inner.luminance_histogram,
            &[self.inner.bins as usize],
        )
    }

    #[getter]
    fn low_clipping_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_u64(py, &self.inner.low_clipping_counts, &[3])
    }

    #[getter]
    fn high_clipping_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_u64(py, &self.inner.high_clipping_counts, &[3])
    }

    #[getter]
    fn low_clipping_percent<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_f64(py, &self.inner.low_clipping_percent, &[3])
    }

    #[getter]
    fn high_clipping_percent<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_f64(py, &self.inner.high_clipping_percent, &[3])
    }

    #[getter]
    fn percentile_levels(&self) -> (f64, f64, f64) {
        self.inner.percentile_levels.into()
    }

    #[getter]
    fn rgb_percentiles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_f64(py, self.inner.rgb_percentiles.as_flattened(), &[3, 3])
    }

    #[getter]
    fn luminance_percentiles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_f64(py, &self.inner.luminance_percentiles, &[3])
    }

    #[getter]
    fn waveform_width(&self) -> u32 {
        self.inner.waveform_width
    }

    #[getter]
    fn waveform_levels(&self) -> u32 {
        self.inner.waveform_levels
    }

    #[getter]
    fn waveform<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_u64(
            py,
            &self.inner.waveform,
            &[
                self.inner.waveform_levels as usize,
                self.inner.waveform_width as usize,
            ],
        )
    }

    #[getter]
    fn vectorscope_size(&self) -> u32 {
        self.inner.vectorscope_size
    }

    #[getter]
    fn vectorscope<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_u64(
            py,
            &self.inner.vectorscope,
            &[
                self.inner.vectorscope_size as usize,
                self.inner.vectorscope_size as usize,
            ],
        )
    }

    #[getter]
    fn patches(&self, py: Python<'_>) -> PyResult<Vec<Py<PatchStatistics>>> {
        self.inner
            .patches
            .iter()
            .cloned()
            .map(|inner| Py::new(py, PatchStatistics { inner }))
            .collect()
    }

    #[getter]
    fn analysis_time_ms(&self) -> f64 {
        self.inner.analysis_time_ms
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.ImageAnalysis target={} space={} bins={} pixels={} time_ms={:.2}>",
            self.inner.target_kind,
            self.inner.diagnostics.analysis_space,
            self.inner.bins,
            self.inner.pixel_count,
            self.inner.analysis_time_ms
        )
    }
}

#[pyclass(module = "calotype._native")]
struct MaskAnalysis {
    inner: CoreMaskAnalysis,
}

#[pymethods]
impl MaskAnalysis {
    #[getter]
    fn diagnostics(&self) -> AnalysisDiagnostics {
        AnalysisDiagnostics {
            inner: self.inner.diagnostics.clone(),
        }
    }

    #[getter]
    fn bins(&self) -> u32 {
        self.inner.bins
    }

    #[getter]
    fn pixel_count(&self) -> u64 {
        self.inner.pixel_count
    }

    #[getter]
    fn coverage_min(&self) -> f64 {
        self.inner.coverage_min
    }

    #[getter]
    fn coverage_max(&self) -> f64 {
        self.inner.coverage_max
    }

    #[getter]
    fn coverage_mean(&self) -> f64 {
        self.inner.coverage_mean
    }

    #[getter]
    fn coverage_histogram<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_u64(
            py,
            &self.inner.coverage_histogram,
            &[self.inner.bins as usize],
        )
    }

    #[getter]
    fn analysis_time_ms(&self) -> f64 {
        self.inner.analysis_time_ms
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.MaskAnalysis space=mask-coverage min={:.4} max={:.4} mean={:.4} pixels={}>",
            self.inner.coverage_min,
            self.inner.coverage_max,
            self.inner.coverage_mean,
            self.inner.pixel_count
        )
    }
}

#[pymethods]
impl Statistics {
    #[getter]
    fn width(&self) -> u32 {
        self.inner.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height
    }

    #[getter]
    fn color_space(&self) -> &'static str {
        self.inner.color_space.name()
    }

    #[getter]
    fn channel_min(&self) -> (u8, u8, u8) {
        self.inner.channel_min.into()
    }

    #[getter]
    fn channel_max(&self) -> (u8, u8, u8) {
        self.inner.channel_max.into()
    }

    #[getter]
    fn mean_luminance(&self) -> f64 {
        self.inner.mean_luminance
    }

    #[getter]
    fn low_clipping_percent(&self) -> f64 {
        self.inner.low_clipping_percent
    }

    #[getter]
    fn high_clipping_percent(&self) -> f64 {
        self.inner.high_clipping_percent
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.Statistics color_space={} mean_luminance={:.4} low_clip={:.2}% high_clip={:.2}%>",
            self.inner.color_space.name(),
            self.inner.mean_luminance,
            self.inner.low_clipping_percent,
            self.inner.high_clipping_percent
        )
    }
}

fn numpy_u64<'py>(py: Python<'py>, values: &[u64], shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    numpy_from_buffer(py, &bytes, "uint64", shape)
}

fn numpy_f64<'py>(py: Python<'py>, values: &[f64], shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    numpy_from_buffer(py, &bytes, "float64", shape)
}

fn numpy_from_buffer<'py>(
    py: Python<'py>,
    bytes: &[u8],
    dtype: &str,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let buffer = PyByteArray::new(py, bytes);
    let array = numpy.call_method1("frombuffer", (buffer, PyString::new(py, dtype)))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    array.call_method1("reshape", (shape,))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<AnalysisDiagnostics>()?;
    module.add_class::<BrushStroke>()?;
    module.add_class::<Capabilities>()?;
    module.add_class::<Engine>()?;
    module.add_class::<Graph>()?;
    module.add_class::<ImageAnalysis>()?;
    module.add_class::<Lut>()?;
    module.add_class::<Mask>()?;
    module.add_class::<MaskAnalysis>()?;
    module.add_class::<Node>()?;
    module.add_class::<PatchStatistics>()?;
    module.add_class::<Photo>()?;
    module.add_class::<RasterMask>()?;
    module.add_class::<RenderDiagnostics>()?;
    module.add_class::<RenderResult>()?;
    module.add_class::<Statistics>()?;
    module.add("CapabilityError", module.py().get_type::<CapabilityError>())?;
    module.add(
        "ImageTooLargeError",
        module.py().get_type::<ImageTooLargeError>(),
    )?;
    module.add("DecodeError", module.py().get_type::<DecodeError>())?;
    module.add(
        "DecodeLimitError",
        module.py().get_type::<DecodeLimitError>(),
    )?;
    module.add(
        "UnsupportedFormatError",
        module.py().get_type::<UnsupportedFormatError>(),
    )?;
    module.add(
        "UnsupportedProfileError",
        module.py().get_type::<UnsupportedProfileError>(),
    )?;
    module.add("GraphError", module.py().get_type::<GraphError>())?;
    module.add("AnalysisError", module.py().get_type::<AnalysisError>())?;
    module.add("LutError", module.py().get_type::<LutError>())?;
    module.add("MaskError", module.py().get_type::<MaskError>())?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

fn to_runtime_error(error: calotype_core::Error) -> PyErr {
    match &error {
        calotype_core::Error::Capability(_) => CapabilityError::new_err(error.to_string()),
        calotype_core::Error::ImageTooLarge(_) => ImageTooLargeError::new_err(error.to_string()),
        calotype_core::Error::Decode(_) => DecodeError::new_err(error.to_string()),
        calotype_core::Error::DecodeLimit(_) => DecodeLimitError::new_err(error.to_string()),
        calotype_core::Error::UnsupportedFormat(_) => {
            UnsupportedFormatError::new_err(error.to_string())
        }
        calotype_core::Error::UnsupportedProfile(_) => {
            UnsupportedProfileError::new_err(error.to_string())
        }
        calotype_core::Error::Lut(_) => LutError::new_err(error.to_string()),
        calotype_core::Error::Mask(_) => MaskError::new_err(error.to_string()),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

fn to_value_error(error: calotype_core::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn to_graph_error(error: calotype_core::Error) -> PyErr {
    GraphError::new_err(error.to_string())
}

fn to_lut_error(error: calotype_core::Error) -> PyErr {
    LutError::new_err(error.to_string())
}

fn to_mask_error(error: calotype_core::Error) -> PyErr {
    MaskError::new_err(error.to_string())
}

fn to_analysis_error(error: calotype_core::Error) -> PyErr {
    match &error {
        calotype_core::Error::Analysis(_) => AnalysisError::new_err(error.to_string()),
        _ => to_runtime_error(error),
    }
}

fn analysis_u32(name: &str, value: i64) -> PyResult<u32> {
    u32::try_from(value).map_err(|_| {
        AnalysisError::new_err(format!("{name} must be a non-negative 32-bit integer"))
    })
}

fn source_bindings(py: Python<'_>, sources: Option<Vec<Py<Photo>>>) -> PyResult<Vec<CorePhoto>> {
    Ok(sources
        .unwrap_or_default()
        .iter()
        .map(|source| source.borrow(py).inner.clone())
        .collect())
}

fn lut_bindings(py: Python<'_>, luts: Option<Vec<Py<Lut>>>) -> Vec<CoreLut> {
    luts.unwrap_or_default()
        .iter()
        .map(|lut| lut.borrow(py).inner.clone())
        .collect()
}

fn raster_mask_bindings(py: Python<'_>, masks: Option<Vec<Py<RasterMask>>>) -> Vec<CoreRasterMask> {
    masks
        .unwrap_or_default()
        .iter()
        .map(|mask| mask.borrow(py).inner.clone())
        .collect()
}
