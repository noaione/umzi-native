mod model_info;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use model_info::{
    FiGSRModel, GFISRv2Model, GateRV2Model, GateRV3Model, MoESRModel, MoSRModel, ModelInfo,
    ModelSection, SMoSRModel, peek_model, to_py_path,
};
use numpy::npyffi::PY_ARRAY_API;
use numpy::{
    IntoPyArray, PyArray3, PyArray4, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods,
    PyUntypedArray, PyUntypedArrayMethods, dtype, ndarray,
};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use umzi_common::model::Dtype;
use umzi_common::tiling::{OverlapMethod, PageFormat, TileLayout, TilingOptions};
use umzi_infer::{
    CacheStatus, InferError, InferenceSession as RustSession, Precision,
    SessionOptions as RustOptions, Shape,
};

/// Reads `output_dtype`: `True` for float32 output, `False` for uint8 or when omitted.
fn raw_output(output_dtype: Option<Bound<'_, PyAny>>) -> PyResult<bool> {
    let Some(dt) = output_dtype else {
        return Ok(false);
    };
    let py = dt.py();
    let requested = PyArrayDescr::new(py, &dt)?;
    if requested.is_equiv_to(&dtype::<f32>(py)) {
        Ok(true)
    } else if requested.is_equiv_to(&dtype::<u8>(py)) {
        Ok(false)
    } else {
        Err(PyValueError::new_err(
            "output_dtype must be uint8 or float32",
        ))
    }
}

/// Turns any array-like (NumPy array, torch tensor, nested list) into an ndarray
/// with its own dtype, as `np.asarray` does; the caller checks the dtype.
fn as_ndarray<'py>(ob: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyUntypedArray>> {
    if let Ok(array) = ob.cast::<PyUntypedArray>() {
        return Ok(array.clone());
    }
    let py = ob.py();
    // SAFETY: `ob` is a live object; a null dtype and zero flags ask NumPy for a
    // plain conversion, and the returned new reference is owned by the `Bound`.
    let converted = unsafe {
        let ptr = PY_ARRAY_API.PyArray_FromAny(
            py,
            ob.as_ptr(),
            std::ptr::null_mut(),
            0,
            0,
            0,
            std::ptr::null_mut(),
        );
        Bound::from_owned_ptr_or_err(py, ptr)?
    };
    Ok(converted.cast_into::<PyUntypedArray>()?)
}

/// The error for tiling arguments that are negative or too large for the tiler.
fn invalid_tiling() -> PyErr {
    PyValueError::new_err("Invalid GPU tiling dimensions or overlap")
}

/// Shape of a NumPy input as the `u32` dimensions the runtime takes.
fn array_dims(shape: &[usize]) -> PyResult<Vec<u32>> {
    shape
        .iter()
        .map(|&d| {
            u32::try_from(d).map_err(|_| PyValueError::new_err("input dimension is out of range"))
        })
        .collect()
}

fn to_py_err(err: InferError) -> PyErr {
    match err {
        InferError::OutOfMemory(msg) => PyMemoryError::new_err(msg),
        InferError::InvalidArgument(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

#[pyclass(module = "umzi_native_rs", frozen)]
pub struct TensorInfo {
    #[pyo3(get)]
    pub name: String,
    shape: Py<PyTuple>,
    #[pyo3(get, name = "type")]
    pub tensor_type: String,
}

#[pymethods]
impl TensorInfo {
    #[getter]
    fn shape(&self, py: Python<'_>) -> Py<PyTuple> {
        self.shape.clone_ref(py)
    }
}

#[pyclass(module = "umzi_native_rs", from_py_object)]
#[derive(Clone)]
pub struct SessionOptions {
    #[pyo3(get, set)]
    pub precision: String,
    #[pyo3(get, set)]
    pub device_id: i32,
    #[pyo3(get, set)]
    pub cache_dir: Option<PathBuf>,
    #[pyo3(get, set)]
    pub enable_cuda_graph: bool,
    #[pyo3(get, set)]
    pub dll_path: Option<PathBuf>,
    #[pyo3(get, set)]
    pub dll_dirs: Vec<PathBuf>,
    #[pyo3(get, set)]
    pub kernel_options: BTreeMap<String, i64>,
}

#[pymethods]
impl SessionOptions {
    #[new]
    #[pyo3(signature = (
        precision = "mixed".to_string(),
        device_id = 0,
        cache_dir = None,
        enable_cuda_graph = true,
        dll_path = None,
        dll_dirs = Vec::new(),
        kernel_options = BTreeMap::new()
    ))]
    fn new(
        precision: String,
        device_id: i32,
        cache_dir: Option<PathBuf>,
        enable_cuda_graph: bool,
        dll_path: Option<PathBuf>,
        dll_dirs: Vec<PathBuf>,
        kernel_options: BTreeMap<String, i64>,
    ) -> Self {
        Self {
            precision,
            device_id,
            cache_dir,
            enable_cuda_graph,
            dll_path,
            dll_dirs,
            kernel_options,
        }
    }
}

#[pyclass(module = "umzi_native_rs")]
pub struct InferenceSession {
    inner: Mutex<Option<RustSession>>,
}

impl InferenceSession {
    fn lock_session(&self) -> PyResult<MutexGuard<'_, Option<RustSession>>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("The Umzi session lock is poisoned"))
    }
}

fn open_ref(guard: &Option<RustSession>) -> PyResult<&RustSession> {
    guard
        .as_ref()
        .ok_or_else(|| PyRuntimeError::new_err("The Umzi session is closed"))
}

fn open_mut(guard: &mut Option<RustSession>) -> PyResult<&mut RustSession> {
    guard
        .as_mut()
        .ok_or_else(|| PyRuntimeError::new_err("The Umzi session is closed"))
}

fn cache_status_str(status: CacheStatus) -> &'static str {
    match status {
        CacheStatus::Disabled => "disabled",
        CacheStatus::Miss => "miss",
        CacheStatus::Hit => "hit",
        CacheStatus::Rebuilt => "rebuilt",
        CacheStatus::Unavailable => "unavailable",
    }
}

fn tensor_info_py(py: Python<'_>, name: &str, dims: &[u32], dtype: Dtype) -> PyResult<TensorInfo> {
    let dynamic_names = ["batch", "channels", "height", "width"];
    let mut shape = Vec::with_capacity(dims.len());
    for (i, &dim) in dims.iter().enumerate() {
        if dim == 0 {
            let label = if dims.len() == 4 {
                dynamic_names[i].to_string()
            } else {
                format!("dim{i}")
            };
            shape.push(label.into_pyobject(py)?.into_any().unbind());
        } else {
            shape.push(dim.into_pyobject(py)?.into_any().unbind());
        }
    }
    let shape = PyTuple::new(py, shape)?.unbind();
    let tensor_type = match dtype {
        Dtype::Float32 => "tensor(float)",
        Dtype::Float16 => "tensor(float16)",
    };
    Ok(TensorInfo {
        name: name.to_string(),
        shape,
        tensor_type: tensor_type.to_string(),
    })
}

#[pymethods]
impl InferenceSession {
    #[new]
    #[pyo3(signature = (model_path, sess_options = None))]
    fn new(model_path: PathBuf, sess_options: Option<SessionOptions>) -> PyResult<Self> {
        let opts = sess_options.unwrap_or_else(|| {
            SessionOptions::new(
                "mixed".to_string(),
                0,
                None,
                true,
                None,
                Vec::new(),
                BTreeMap::new(),
            )
        });
        if opts.dll_path.is_some() {
            return Err(PyValueError::new_err(
                "SessionOptions.dll_path is not supported with the built-in Rust runtime",
            ));
        }
        let precision = match opts.precision.as_str() {
            "mixed" => Precision::Mixed,
            "fp16" => Precision::Fp16,
            "fp32" => Precision::Fp32,
            _ => {
                return Err(PyValueError::new_err(
                    "precision must be 'mixed', 'fp16', or 'fp32'",
                ));
            }
        };
        let rust_opts = RustOptions {
            device_id: opts.device_id,
            precision,
            enable_cuda_graph: opts.enable_cuda_graph,
            cache_dir: opts.cache_dir,
            dll_dirs: opts.dll_dirs,
            kernel_options: opts.kernel_options,
        };
        let session = RustSession::open(model_path, rust_opts).map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(Some(session)),
        })
    }

    fn close(&self) -> PyResult<()> {
        *self.lock_session()? = None;
        Ok(())
    }

    fn __enter__(slf: Py<Self>) -> PyResult<Py<Self>> {
        Ok(slf)
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: Vec<Py<PyAny>>) -> PyResult<()> {
        self.close()
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        Ok(self.lock_session()?.is_none())
    }

    #[getter]
    fn kernel(&self) -> PyResult<&'static str> {
        let guard = self.lock_session()?;
        Ok(open_ref(&guard)?.model_info().kernel)
    }

    #[getter]
    fn scale_factor(&self) -> PyResult<u32> {
        let guard = self.lock_session()?;
        Ok(open_ref(&guard)?.model_info().scale)
    }

    #[getter]
    fn context(&self) -> PyResult<u32> {
        let guard = self.lock_session()?;
        Ok(open_ref(&guard)?.model_info().context)
    }

    fn get_inputs(&self, py: Python<'_>) -> PyResult<Vec<TensorInfo>> {
        let io = {
            let guard = self.lock_session()?;
            open_ref(&guard)?.tensors()
        };
        Ok(vec![tensor_info_py(
            py,
            io.input.name,
            io.input.shape.as_slice(),
            io.input.dtype,
        )?])
    }

    fn get_outputs(&self, py: Python<'_>) -> PyResult<Vec<TensorInfo>> {
        let io = {
            let guard = self.lock_session()?;
            open_ref(&guard)?.tensors()
        };
        Ok(vec![tensor_info_py(
            py,
            io.output.name,
            io.output.shape.as_slice(),
            io.output.dtype,
        )?])
    }

    fn prepare(&self, shape: Vec<u32>) -> PyResult<()> {
        let shape = Shape::from_dims(&shape).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut guard = self.lock_session()?;
        open_mut(&mut guard)?.prepare(shape).map_err(to_py_err)
    }

    fn estimate_memory<'py>(
        &self,
        py: Python<'py>,
        shape: Vec<u32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let shape = Shape::from_dims(&shape).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mem = {
            let guard = self.lock_session()?;
            open_ref(&guard)?
                .estimate_memory(shape)
                .map_err(to_py_err)?
        };
        let buffers = PyDict::new(py);
        buffers.set_item("weights", mem.buffer_bytes[0])?;
        buffers.set_item("activations", mem.buffer_bytes[1])?;
        buffers.set_item("workspace", mem.buffer_bytes[2])?;
        buffers.set_item("rgb_io", mem.buffer_bytes[3])?;
        let shape_bytes = mem.buffer_bytes[1] + mem.buffer_bytes[2] + mem.buffer_bytes[3];

        let dict = PyDict::new(py);
        dict.set_item("shape", PyTuple::new(py, shape.as_slice())?)?;
        dict.set_item("buffer_bytes", buffers)?;
        dict.set_item("shape_bytes", shape_bytes)?;
        dict.set_item("total_bytes", mem.buffer_bytes[0] + shape_bytes)?;
        dict.set_item("device_free_bytes", mem.device_free)?;
        dict.set_item("device_total_bytes", mem.device_total)?;
        Ok(dict)
    }

    fn get_session_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let guard = self.lock_session()?;
        let sess = open_ref(&guard)?;
        let info = sess.session_info();
        let stages = PyDict::new(py);
        stages.set_item("model", info.model_load_ms)?;
        stages.set_item("shape_allocation", info.shape_setup_ms[0])?;
        stages.set_item("plans", info.shape_setup_ms[1])?;
        stages.set_item("allocation_warmup", info.shape_setup_ms[2])?;
        stages.set_item("capture", info.shape_setup_ms[3])?;

        let diagnostics = PyDict::new(py);
        for (name, val) in sess.diagnostics() {
            diagnostics.set_item(name, val)?;
        }

        let buffers = PyDict::new(py);
        buffers.set_item("weights", info.buffer_bytes[0])?;
        buffers.set_item("activations", info.buffer_bytes[1])?;
        buffers.set_item("workspace", info.buffer_bytes[2])?;
        buffers.set_item("rgb_io", info.buffer_bytes[3])?;

        let dict = PyDict::new(py);
        dict.set_item("stages_ms", stages)?;
        dict.set_item("cache_status", cache_status_str(info.cache_status))?;
        dict.set_item("cache_message", sess.cache_message())?;
        dict.set_item("kernel_message", sess.kernel_message())?;
        dict.set_item("diagnostics", diagnostics)?;
        dict.set_item("kernel", sess.model_info().kernel)?;
        dict.set_item(
            "padded_shape",
            match info.prepared_input {
                Some(s) => PyTuple::new(py, s.as_slice())?.into_any(),
                None => py.None().into_bound(py),
            },
        )?;
        dict.set_item("buffer_bytes", buffers)?;
        if info.prepared_input.is_some() {
            let used = PyDict::new(py);
            used.set_item("context", info.startup_device_used_bytes[0])?;
            used.set_item("tuning_workspace", info.startup_device_used_bytes[1])?;
            used.set_item("tuned", info.startup_device_used_bytes[2])?;
            used.set_item("captured", info.startup_device_used_bytes[3])?;
            dict.set_item("startup_device_used_bytes", used)?;
        } else {
            dict.set_item("startup_device_used_bytes", py.None())?;
        }
        Ok(dict)
    }

    #[pyo3(signature = (output_names, input_feed))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        output_names: Option<Vec<String>>,
        input_feed: BTreeMap<String, Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let mut guard = self.lock_session()?;
        let sess = open_mut(&mut guard)?;
        let io_meta = sess.tensors();
        if let Some(names) = &output_names
            && !names.is_empty()
            && names.as_slice() != [io_meta.output.name]
        {
            return Err(PyValueError::new_err(format!(
                "output_names must be None, [], or ['{}']",
                io_meta.output.name
            )));
        }
        if input_feed.len() != 1 || !input_feed.contains_key(io_meta.input.name) {
            return Err(PyValueError::new_err(format!(
                "input_feed must contain one entry named '{}'",
                io_meta.input.name
            )));
        }
        let sample = as_ndarray(&input_feed[io_meta.input.name])?;

        match io_meta.input.dtype {
            Dtype::Float32 => {
                let arr = sample.cast::<PyArray4<f32>>().map_err(|_| {
                    PyTypeError::new_err("input must be a 4D float32 NumPy ndarray")
                })?;
                let ro = arr.readonly();
                let view = ro.as_array();
                let dims = array_dims(view.shape())?;
                let shape =
                    Shape::from_dims(&dims).map_err(|e| PyValueError::new_err(e.to_string()))?;
                let io = sess.describe(shape).map_err(to_py_err)?;
                let contiguous = view.as_standard_layout();
                let in_slice = contiguous
                    .as_slice()
                    .ok_or_else(|| PyValueError::new_err("input must be contiguous"))?;
                let in_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        in_slice.as_ptr().cast(),
                        std::mem::size_of_val(in_slice),
                    )
                };
                let od = io.output.shape.dimensions;
                let mut out_vec = vec![0f32; (od[0] * od[1] * od[2] * od[3]) as usize];
                let out_bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(out_vec.as_mut_ptr().cast(), out_vec.len() * 4)
                };
                sess.run(shape, in_bytes, out_bytes).map_err(to_py_err)?;
                let out_arr = ndarray::Array4::from_shape_vec(
                    (
                        od[0] as usize,
                        od[1] as usize,
                        od[2] as usize,
                        od[3] as usize,
                    ),
                    out_vec,
                )
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py)
                .into_any()
                .unbind();
                Ok(vec![out_arr])
            }
            Dtype::Float16 => {
                let arr = sample.cast::<PyArray4<half::f16>>().map_err(|_| {
                    PyTypeError::new_err("input must be a 4D float16 NumPy ndarray")
                })?;
                let ro = arr.readonly();
                let view = ro.as_array();
                let dims = array_dims(view.shape())?;
                let shape =
                    Shape::from_dims(&dims).map_err(|e| PyValueError::new_err(e.to_string()))?;
                let io = sess.describe(shape).map_err(to_py_err)?;
                let contiguous = view.as_standard_layout();
                let in_slice = contiguous
                    .as_slice()
                    .ok_or_else(|| PyValueError::new_err("input must be contiguous"))?;
                let in_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        in_slice.as_ptr().cast(),
                        std::mem::size_of_val(in_slice),
                    )
                };
                let od = io.output.shape.dimensions;
                let mut out_vec = vec![half::f16::ZERO; (od[0] * od[1] * od[2] * od[3]) as usize];
                let out_bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(out_vec.as_mut_ptr().cast(), out_vec.len() * 2)
                };
                sess.run(shape, in_bytes, out_bytes).map_err(to_py_err)?;
                let out_arr = ndarray::Array4::from_shape_vec(
                    (
                        od[0] as usize,
                        od[1] as usize,
                        od[2] as usize,
                        od[3] as usize,
                    ),
                    out_vec,
                )
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py)
                .into_any()
                .unbind();
                Ok(vec![out_arr])
            }
        }
    }

    #[pyo3(signature = (
        image,
        *,
        tile_size,
        batch_size,
        overlap = 0,
        tiling = "fixed".to_string(),
        overlap_method = "centered".to_string(),
        background = "white".to_string(),
        output_dtype = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_tiled<'py>(
        &self,
        py: Python<'py>,
        image: Bound<'py, PyAny>,
        tile_size: i64,
        batch_size: i64,
        overlap: i64,
        tiling: String,
        overlap_method: String,
        background: String,
        output_dtype: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let layout = match tiling.as_str() {
            "fixed" | "variable" => TileLayout::Default,
            "even" => TileLayout::Even,
            "fewest-even" => TileLayout::FewestEven,
            _ => {
                return Err(PyValueError::new_err(
                    "tiling must be 'fixed', 'variable', 'even', or 'fewest-even'",
                ));
            }
        };
        let variable = tiling == "variable";
        let ov_method = match overlap_method.as_str() {
            "centered" => OverlapMethod::Centered,
            "linear" => OverlapMethod::Linear,
            _ => {
                return Err(PyValueError::new_err(
                    "overlap_method must be 'centered' or 'linear'",
                ));
            }
        };
        let bg = match background.as_str() {
            "white" => 255u32,
            "black" => 0u32,
            _ => {
                return Err(PyValueError::new_err(
                    "background must be 'white' or 'black'",
                ));
            }
        };
        let raw_out = raw_output(output_dtype)?;

        let arr = image
            .cast::<PyArray3<u8>>()
            .map_err(|_| PyTypeError::new_err("The GPU tiler expects a uint8 NumPy image"))?;
        let ro = arr.readonly();
        let shape = ro.shape();
        let mut guard = self.lock_session()?;
        let sess = open_mut(&mut guard)?;
        let io_meta = sess.tensors();
        let in_ch = io_meta.input.shape.dimensions[1] as usize;
        let out_ch = io_meta.output.shape.dimensions[1] as usize;
        if shape.len() != 3 || shape[2] != in_ch {
            return Err(PyValueError::new_err(
                "The GPU tiler expects a contiguous HWC image with the model's input channels",
            ));
        }
        let in_slice = ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("The GPU tiler expects a contiguous HWC image"))?;
        let height = u32::try_from(shape[0]).map_err(|_| invalid_tiling())?;
        let width = u32::try_from(shape[1]).map_err(|_| invalid_tiling())?;
        let info = sess.model_info();
        if tile_size < 1
            || batch_size < 1
            || overlap < 0
            || height == 0
            || width == 0
            || (ov_method == OverlapMethod::Linear
                && overlap >= tile_size - 2 * (info.context as i64))
        {
            return Err(invalid_tiling());
        }

        let opts = TilingOptions {
            tile_size: u32::try_from(tile_size).map_err(|_| invalid_tiling())?,
            batch_size: u32::try_from(batch_size).map_err(|_| invalid_tiling())?,
            overlap: u32::try_from(overlap).map_err(|_| invalid_tiling())?,
            background: bg,
            output_format: if raw_out {
                PageFormat::Float32
            } else {
                PageFormat::U8
            },
            overlap_method: ov_method,
            layout,
        };
        let out_h = (height * info.scale) as usize;
        let out_w = (width * info.scale) as usize;
        if raw_out {
            let mut out_vec = vec![0f32; out_h * out_w * out_ch];
            let out_bytes: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(out_vec.as_mut_ptr().cast(), out_vec.len() * 4)
            };
            sess.run_tiled(height, width, opts, in_slice, out_bytes, variable)
                .map_err(to_py_err)?;
            let out_arr = ndarray::Array3::from_shape_vec((out_h, out_w, out_ch), out_vec)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py)
                .into_any()
                .unbind();
            Ok(out_arr)
        } else {
            let mut out_vec = vec![0u8; out_h * out_w * out_ch];
            sess.run_tiled(height, width, opts, in_slice, &mut out_vec, variable)
                .map_err(to_py_err)?;
            let out_arr = ndarray::Array3::from_shape_vec((out_h, out_w, out_ch), out_vec)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py)
                .into_any()
                .unbind();
            Ok(out_arr)
        }
    }

    #[pyo3(signature = (
        height,
        width,
        *,
        tile_size,
        batch_size,
        overlap = 0,
        tiling = "fixed".to_string(),
        overlap_method = "centered".to_string(),
        output_dtype = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn estimate_tiled_memory<'py>(
        &self,
        py: Python<'py>,
        height: i64,
        width: i64,
        tile_size: i64,
        batch_size: i64,
        overlap: i64,
        tiling: String,
        overlap_method: String,
        output_dtype: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !matches!(
            tiling.as_str(),
            "fixed" | "variable" | "even" | "fewest-even"
        ) {
            return Err(PyValueError::new_err(
                "tiling must be 'fixed', 'variable', 'even', or 'fewest-even'",
            ));
        }
        if !matches!(overlap_method.as_str(), "centered" | "linear") {
            return Err(PyValueError::new_err(
                "overlap_method must be 'centered' or 'linear'",
            ));
        }
        let raw = raw_output(output_dtype)?;

        let guard = self.lock_session()?;
        let sess = open_ref(&guard)?;
        let info = sess.model_info();
        let scale = info.scale as i64;
        let context = info.context as i64;
        if height.min(width).min(tile_size).min(batch_size).min(scale) < 1
            || height.max(width).max(tile_size) * scale >= i32::MAX as i64
            || batch_size >= i32::MAX as i64
            || overlap < 0
            || (overlap_method == "linear" && overlap >= tile_size - 2 * context)
        {
            return Err(invalid_tiling());
        }
        // Everything below is a signed product of values the check above bounded;
        // `to_u32` and `to_u64` reject any that came out negative or too large.
        let to_u32 = |v: i64| u32::try_from(v).map_err(|_| invalid_tiling());
        let to_u64 = |v: i64| u64::try_from(v).map_err(|_| invalid_tiling());

        let io = sess.tensors();
        let in_channels = i64::from(io.input.shape.dimensions[1]);
        let out_channels = i64::from(io.output.shape.dimensions[1]);
        let elem_bytes =
            i64::try_from(io.input.dtype.element_bytes()).map_err(|_| invalid_tiling())?;

        let core = tile_size - 2 * context;
        let eff_overlap = if overlap_method == "centered" {
            overlap.min(core / 2)
        } else {
            overlap
        };
        let step = 1.max(core - eff_overlap);
        let cols = if width <= eff_overlap {
            1
        } else {
            1 + (width - eff_overlap - 1) / step
        };
        let rows = if height <= eff_overlap {
            1
        } else {
            1 + (height - eff_overlap - 1) / step
        };

        let (tile_h, tile_w, actual_batch) = if matches!(tiling.as_str(), "even" | "fewest-even") {
            let minimum = if info.kernel == "gaterv3" {
                tile_size.min(128)
            } else {
                1
            };
            let even_edge = |length: i64, count: i64| -> i64 {
                let needed = minimum
                    .max((length + (count - 1) * eff_overlap + count - 1) / count + 2 * context);
                if tiling == "even" {
                    let aligned = ((needed + 15) / 16) * 16;
                    if aligned <= tile_size {
                        aligned
                    } else {
                        needed
                    }
                } else {
                    needed
                }
            };
            (
                even_edge(height, rows),
                even_edge(width, cols),
                batch_size.min(rows * cols),
            )
        } else {
            (tile_size, tile_size, batch_size)
        };

        let tile_shape = Shape::nchw(
            to_u32(actual_batch)?,
            io.input.shape.dimensions[1],
            to_u32(tile_h)?,
            to_u32(tile_w)?,
        );
        let mem = sess.estimate_memory(tile_shape).map_err(to_py_err)?;
        let model_shape_bytes = mem.buffer_bytes[1] + mem.buffer_bytes[2] + mem.buffer_bytes[3];

        let align_up = |v: u64| -> u64 { v.next_multiple_of(256) };
        let core_h = tile_h - 2 * context;
        let core_w = tile_w - 2 * context;
        let out_tile_h = core_h * scale;
        let out_tile_w = core_w * scale;
        let source_size = to_u64(width * height * in_channels)?;
        let max_input = to_u64(actual_batch * in_channels * tile_h * tile_w * elem_bytes)?;
        let max_output =
            to_u64(actual_batch * out_channels * out_tile_h * out_tile_w * elem_bytes)?;
        let out_width = width * scale;
        let out_height = height * scale;
        let num_pixels = to_u64(out_width * out_height)?;
        let out_channels_n = u64::from(io.output.shape.dimensions[1]);
        let result_size = num_pixels * out_channels_n * if raw { 4 } else { 1 };

        let (sum_size, weight_size) = if eff_overlap > 0 {
            let accum_pixels = if !raw {
                let out_step_y = 1.max(core_h - eff_overlap) * scale;
                let max_batch_rows = if actual_batch > 1 {
                    1 + (actual_batch - 2) / cols
                } else {
                    0
                };
                let strip_h = out_height.min(max_batch_rows * out_step_y + out_tile_h);
                to_u64(out_width * strip_h)?
            } else {
                num_pixels
            };
            (accum_pixels * out_channels_n * 4, accum_pixels * 4)
        } else {
            (0, 0)
        };

        let mut arena_bytes = 0u64;
        for sz in [
            source_size,
            max_input,
            max_output,
            sum_size,
            weight_size,
            if raw && eff_overlap > 0 {
                0
            } else {
                result_size
            },
        ] {
            if sz > 0 {
                arena_bytes += align_up(sz);
            }
        }
        let needed_bytes = model_shape_bytes + arena_bytes;

        let buffers = PyDict::new(py);
        buffers.set_item("weights", mem.buffer_bytes[0])?;
        buffers.set_item("activations", mem.buffer_bytes[1])?;
        buffers.set_item("workspace", mem.buffer_bytes[2])?;
        buffers.set_item("rgb_io", mem.buffer_bytes[3])?;

        let dict = PyDict::new(py);
        let tile_tuple = PyTuple::new(py, tile_shape.as_slice())?;
        dict.set_item("shape", &tile_tuple)?;
        dict.set_item("buffer_bytes", buffers)?;
        dict.set_item("shape_bytes", model_shape_bytes)?;
        dict.set_item("total_bytes", mem.buffer_bytes[0] + model_shape_bytes)?;
        dict.set_item("device_free_bytes", mem.device_free)?;
        dict.set_item("device_total_bytes", mem.device_total)?;
        dict.set_item("tile_shape", &tile_tuple)?;
        dict.set_item("tiling_arena_bytes", arena_bytes)?;
        dict.set_item("needed_bytes", needed_bytes)?;
        Ok(dict)
    }

    #[pyo3(signature = (
        height,
        width,
        *,
        default_tile,
        batch_size = 1,
        overlap = 0,
        candidates = vec![1024, 768],
        whole_page = false,
        max_whole_tile = 2048,
        tiling = "even".to_string(),
        overlap_method = "centered".to_string(),
        output_dtype = None,
        headroom_fraction = 0.125
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fit_tile_size<'py>(
        &self,
        py: Python<'py>,
        height: i64,
        width: i64,
        default_tile: i64,
        batch_size: i64,
        overlap: i64,
        candidates: Vec<i64>,
        whole_page: bool,
        max_whole_tile: i64,
        tiling: String,
        overlap_method: String,
        output_dtype: Option<Bound<'py, PyAny>>,
        headroom_fraction: f64,
    ) -> PyResult<i64> {
        if !(0.0..1.0).contains(&headroom_fraction) {
            return Err(PyValueError::new_err("headroom_fraction must be in [0, 1)"));
        }
        if whole_page {
            let min_whole = candidates.iter().copied().max().unwrap_or(default_tile);
            if let Some(whole) = whole_page_tile(height.max(width), min_whole, max_whole_tile, 16)
                && let Ok(est) = self.estimate_tiled_memory(
                    py,
                    height,
                    width,
                    whole,
                    batch_size,
                    overlap,
                    tiling.clone(),
                    overlap_method.clone(),
                    output_dtype.clone(),
                )
            {
                let needed: u64 = est.get_item("needed_bytes")?.unwrap().extract()?;
                let free: u64 = est.get_item("device_free_bytes")?.unwrap().extract()?;
                if needed <= free {
                    return Ok(whole);
                }
            }
        }
        let mut filtered: Vec<i64> = candidates
            .into_iter()
            .filter(|&t| t > default_tile)
            .collect();
        filtered.sort_unstable_by(|a, b| b.cmp(a));
        for candidate in filtered {
            if let Ok(est) = self.estimate_tiled_memory(
                py,
                height,
                width,
                candidate,
                batch_size,
                overlap,
                tiling.clone(),
                overlap_method.clone(),
                output_dtype.clone(),
            ) {
                let needed: u64 = est.get_item("needed_bytes")?.unwrap().extract()?;
                let free: u64 = est.get_item("device_free_bytes")?.unwrap().extract()?;
                let total: u64 = est.get_item("device_total_bytes")?.unwrap().extract()?;
                // `headroom_fraction` is in [0, 1), so this is in [0, total); float-to-int
                // casts saturate and never wrap.
                let headroom = (total as f64 * headroom_fraction) as u64;
                if needed <= free.saturating_sub(headroom) {
                    return Ok(candidate);
                }
            }
        }
        Ok(default_tile)
    }
}

#[pyfunction]
#[pyo3(signature = (side, *, min_tile = 1024, max_tile = 2048, alignment = 16))]
fn whole_page_tile(side: i64, min_tile: i64, max_tile: i64, alignment: i64) -> Option<i64> {
    if side > min_tile && side <= max_tile {
        Some(((side + alignment - 1) / alignment) * alignment)
    } else {
        None
    }
}

#[pyfunction]
#[pyo3(signature = (*directories, include_cufft = false))]
fn load_cuda_libraries<'py>(
    py: Python<'py>,
    directories: Vec<PathBuf>,
    include_cufft: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let refs: Vec<&Path> = directories.iter().map(PathBuf::as_path).collect();
    let paths = umzi_infer::load_cuda_libraries(&refs, include_cufft)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let loaded = PyDict::new(py);
    for path in paths {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            loaded.set_item(name, to_py_path(py, &path)?)?;
        }
    }
    Ok(loaded)
}

#[pymodule]
fn umzi_native_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<SessionOptions>()?;
    m.add_class::<TensorInfo>()?;
    m.add_class::<InferenceSession>()?;
    m.add_class::<ModelSection>()?;
    m.add_class::<ModelInfo>()?;
    m.add_class::<GateRV3Model>()?;
    m.add_class::<GateRV2Model>()?;
    m.add_class::<MoESRModel>()?;
    m.add_class::<GFISRv2Model>()?;
    m.add_class::<SMoSRModel>()?;
    m.add_class::<FiGSRModel>()?;
    m.add_class::<MoSRModel>()?;
    m.add_function(wrap_pyfunction!(load_cuda_libraries, m)?)?;
    m.add_function(wrap_pyfunction!(peek_model, m)?)?;
    m.add_function(wrap_pyfunction!(whole_page_tile, m)?)?;
    Ok(())
}
