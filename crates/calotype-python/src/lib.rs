//! Python bindings for calotype.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use calotype_core::{
    BlackWhitePointSettings, BrushMaskSettings, BrushStroke as CoreBrushStroke,
    ColorRangeMaskSettings, ColorSpace, ColorWheelSettings, Engine as CoreEngine, Frame,
    FrameStats, GpuCapabilities, Graph as CoreGraph, LinearGradientMaskSettings,
    LuminanceRangeMaskSettings, MaskBlurSettings, MaskCombineOp, MaskId, NodeId,
    Photo as CorePhoto, RadialMaskSettings, RenderDiagnostics as CoreRenderDiagnostics,
    SelectiveColorSettings, ThreeWayGradeSettings,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyByteArray, PyString};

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
    GraphError,
    PyValueError,
    "A graph document or source binding is invalid."
);

#[pyclass(module = "calotype._native")]
struct Engine {
    inner: Option<CoreEngine>,
    adapter_info: BTreeMap<String, String>,
    capabilities: GpuCapabilities,
}

#[pymethods]
impl Engine {
    #[new]
    fn new() -> PyResult<Self> {
        let engine = CoreEngine::new().map_err(to_runtime_error)?;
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

    fn open(&self, py: Python<'_>, path: PathBuf) -> PyResult<Photo> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("engine is closed"))?;
        let photo = py
            .detach(|| CorePhoto::open(path))
            .map_err(to_runtime_error)?;
        Ok(Photo { inner: photo })
    }

    #[pyo3(signature = (output, *, long_edge=None))]
    fn render(
        &self,
        py: Python<'_>,
        output: &Node,
        long_edge: Option<u32>,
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
            .detach(|| engine.render(&graph, output_id, long_edge))
            .map_err(to_runtime_error)?;
        Ok(RenderResult {
            inner: frame,
            stats: OnceLock::new(),
        })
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
    #[pyo3(signature = (document, *, sources=None))]
    fn from_json(
        py: Python<'_>,
        document: &str,
        sources: Option<Vec<Py<Photo>>>,
    ) -> PyResult<Self> {
        let bindings = source_bindings(py, sources)?;
        let document = document.as_bytes().to_vec();
        let graph = py
            .detach(move || CoreGraph::from_json(&document, &bindings))
            .map_err(to_graph_error)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(graph)),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, *, sources=None))]
    fn load(py: Python<'_>, path: PathBuf, sources: Option<Vec<Py<Photo>>>) -> PyResult<Self> {
        let bindings = source_bindings(py, sources)?;
        let graph = py
            .detach(move || CoreGraph::load(path, &bindings))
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

    #[pyo3(signature = (image, *, color_space="srgb", name=None))]
    fn output(&self, image: &Node, color_space: &str, name: Option<&str>) -> PyResult<Node> {
        self.ensure_same_graph(image)?;
        let color_space = ColorSpace::parse(color_space).map_err(to_value_error)?;
        let mut graph = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("graph lock is poisoned"))?;
        let id = match name {
            Some(name) => graph.output_named(image.id, color_space, name),
            None => graph.output(image.id, color_space),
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
    fn camera_make(&self) -> &str {
        self.inner.camera_make()
    }

    #[getter]
    fn camera_model(&self) -> &str {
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
                "camera_make".to_string(),
                self.inner.camera_make().to_string(),
            ),
            (
                "camera_model".to_string(),
                self.inner.camera_model().to_string(),
            ),
        ]);
        if let Some(lens_model) = self.inner.lens_model() {
            metadata.insert("lens_model".to_string(), lens_model.to_string());
        }
        if let Some(orientation) = self.inner.orientation() {
            metadata.insert("orientation".to_string(), orientation.to_string());
        }
        metadata
    }

    fn __repr__(&self) -> String {
        format!(
            "<calotype.Photo format={} camera={} {} size={}x{}>",
            self.inner.format(),
            self.inner.camera_make(),
            self.inner.camera_model(),
            self.inner.width(),
            self.inner.height()
        )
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

    fn __repr__(&self) -> String {
        format!(
            "<calotype.RenderDiagnostics definition={}x{} execution={}x{} resampling={}>",
            self.inner.definition_width,
            self.inner.definition_height,
            self.inner.execution_width,
            self.inner.execution_height,
            self.inner.resampling_policy.name()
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

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BrushStroke>()?;
    module.add_class::<Capabilities>()?;
    module.add_class::<Engine>()?;
    module.add_class::<Graph>()?;
    module.add_class::<Mask>()?;
    module.add_class::<Node>()?;
    module.add_class::<Photo>()?;
    module.add_class::<RenderDiagnostics>()?;
    module.add_class::<RenderResult>()?;
    module.add_class::<Statistics>()?;
    module.add("CapabilityError", module.py().get_type::<CapabilityError>())?;
    module.add(
        "ImageTooLargeError",
        module.py().get_type::<ImageTooLargeError>(),
    )?;
    module.add("GraphError", module.py().get_type::<GraphError>())?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

fn to_runtime_error(error: calotype_core::Error) -> PyErr {
    match &error {
        calotype_core::Error::Capability(_) => CapabilityError::new_err(error.to_string()),
        calotype_core::Error::ImageTooLarge(_) => ImageTooLargeError::new_err(error.to_string()),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

fn to_value_error(error: calotype_core::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn to_graph_error(error: calotype_core::Error) -> PyErr {
    GraphError::new_err(error.to_string())
}

fn source_bindings(py: Python<'_>, sources: Option<Vec<Py<Photo>>>) -> PyResult<Vec<CorePhoto>> {
    Ok(sources
        .unwrap_or_default()
        .iter()
        .map(|source| source.borrow(py).inner.clone())
        .collect())
}
