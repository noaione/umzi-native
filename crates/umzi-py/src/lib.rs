use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use numpy::{IntoPyArray, PyArray4, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use umzi_common::model::Dtype;
use umzi_cuda::CudaError;
use umzi_infer::{
    CacheStatus, InferError, InferenceSession as RustSession, Precision, SessionOptions as RustOptions,
    Shape,
};

fn to_py_err(err: InferError) -> PyErr {
    match err {
        InferError::OutOfMemory(msg) => PyMemoryError::new_err(msg),
        InferError::Cuda(CudaError::OutOfMemory { operation }) => {
            PyMemoryError::new_err(format!("{operation}: out of memory; try a smaller tile or batch"))
        }
        InferError::InvalidArgument(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

#[pyclass(module = "umzi_native", frozen)]
#[derive(Clone)]
pub struct TensorInfo {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub shape: Vec<Py<PyAny>>,
    #[pyo3(get, name = "type")]
    pub tensor_type: String,
}

#[pyclass(module = "umzi_native")]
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
        dll_dirs = Vec::new(),
        kernel_options = BTreeMap::new()
    ))]
    fn new(
        precision: String,
        device_id: i32,
        cache_dir: Option<PathBuf>,
        enable_cuda_graph: bool,
        dll_dirs: Vec<PathBuf>,
        kernel_options: BTreeMap<String, i64>,
    ) -> Self {
        Self {
            precision,
            device_id,
            cache_dir,
            enable_cuda_graph,
            dll_dirs,
            kernel_options,
        }
    }
}

#[pyclass(module = "umzi_native")]
pub struct InferenceSession {
    inner: Option<RustSession>,
}

impl InferenceSession {
    fn session(&self) -> PyResult<&RustSession> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("The Umzi session is closed"))
    }

    fn session_mut(&mut self) -> PyResult<&mut RustSession> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("The Umzi session is closed"))
    }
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
                Vec::new(),
                BTreeMap::new(),
            )
        });
        let precision = match opts.precision.as_str() {
            "mixed" => Precision::Mixed,
            "fp16" => Precision::Fp16,
            "fp32" => Precision::Fp32,
            _ => return Err(PyValueError::new_err("precision must be 'mixed', 'fp16', or 'fp32'")),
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
            inner: Some(session),
        })
    }

    fn close(&mut self) {
        self.inner = None;
    }

    fn __enter__(slf: Py<Self>) -> PyResult<Py<Self>> {
        Ok(slf)
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, _args: Vec<Py<PyAny>>) {
        self.close();
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_none()
    }

    #[getter]
    fn kernel(&self) -> PyResult<&'static str> {
        Ok(self.session()?.model_info().kernel)
    }

    #[getter]
    fn scale_factor(&self) -> PyResult<u32> {
        Ok(self.session()?.model_info().scale)
    }

    #[getter]
    fn context(&self) -> PyResult<u32> {
        Ok(self.session()?.model_info().context)
    }

    fn get_inputs(&self, py: Python<'_>) -> PyResult<Vec<TensorInfo>> {
        let io = self.session()?.tensors();
        Ok(vec![tensor_info_py(
            py,
            io.input.name,
            io.input.shape.as_slice(),
            io.input.dtype,
        )?])
    }

    fn get_outputs(&self, py: Python<'_>) -> PyResult<Vec<TensorInfo>> {
        let io = self.session()?.tensors();
        Ok(vec![tensor_info_py(
            py,
            io.output.name,
            io.output.shape.as_slice(),
            io.output.dtype,
        )?])
    }

    fn prepare(&mut self, shape: Vec<u32>) -> PyResult<()> {
        let shape = Shape::from_dims(&shape).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.session_mut()?.prepare(shape).map_err(to_py_err)
    }

    fn estimate_memory<'py>(&self, py: Python<'py>, shape: Vec<u32>) -> PyResult<Bound<'py, PyDict>> {
        let shape = Shape::from_dims(&shape).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mem = self.session()?.estimate_memory(shape).map_err(to_py_err)?;
        let buffers = PyDict::new(py);
        buffers.set_item("weights", mem.buffer_bytes[0])?;
        buffers.set_item("activations", mem.buffer_bytes[1])?;
        buffers.set_item("workspace", mem.buffer_bytes[2])?;
        buffers.set_item("rgb_io", mem.buffer_bytes[3])?;
        let shape_bytes = mem.buffer_bytes[1] + mem.buffer_bytes[2] + mem.buffer_bytes[3];

        let dict = PyDict::new(py);
        dict.set_item("shape", shape.as_slice().to_vec())?;
        dict.set_item("buffer_bytes", buffers)?;
        dict.set_item("shape_bytes", shape_bytes)?;
        dict.set_item("total_bytes", mem.buffer_bytes[0] + shape_bytes)?;
        dict.set_item("device_free_bytes", mem.device_free)?;
        dict.set_item("device_total_bytes", mem.device_total)?;
        Ok(dict)
    }

    fn get_session_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let sess = self.session()?;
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
            info.prepared_input.map(|s| s.as_slice().to_vec()),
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
        &mut self,
        py: Python<'py>,
        output_names: Option<Vec<String>>,
        input_feed: BTreeMap<String, Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let sess = self.session_mut()?;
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
        let sample = &input_feed[io_meta.input.name];
        let np = py.import("numpy")?;
        let sample = np.call_method1("ascontiguousarray", (sample,))?;

        match io_meta.input.dtype {
            Dtype::Float32 => {
                let arr = sample
                    .cast::<PyArray4<f32>>()
                    .map_err(|_| PyTypeError::new_err("input must be a 4D float32 NumPy ndarray"))?;
                let ro = arr.readonly();
                let dims: Vec<u32> = ro.shape().iter().map(|&d| d as u32).collect();
                let shape = Shape::from_dims(&dims).map_err(|e| PyValueError::new_err(e.to_string()))?;
                let io = sess.describe(shape).map_err(to_py_err)?;
                let in_slice = ro.as_slice().map_err(|_| PyValueError::new_err("input must be contiguous"))?;
                let in_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(in_slice.as_ptr().cast(), std::mem::size_of_val(in_slice))
                };
                let od = io.output.shape.dimensions;
                let mut out_vec = vec![0f32; (od[0] * od[1] * od[2] * od[3]) as usize];
                let out_bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(out_vec.as_mut_ptr().cast(), out_vec.len() * 4)
                };
                sess.run(shape, in_bytes, out_bytes).map_err(to_py_err)?;
                let out_arr = ndarray::Array4::from_shape_vec(
                    (od[0] as usize, od[1] as usize, od[2] as usize, od[3] as usize),
                    out_vec,
                )
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py)
                .into_any()
                .unbind();
                Ok(vec![out_arr])
            }
            Dtype::Float16 => {
                let arr = sample
                    .cast::<PyArray4<half::f16>>()
                    .map_err(|_| PyTypeError::new_err("input must be a 4D float16 NumPy ndarray"))?;
                let ro = arr.readonly();
                let dims: Vec<u32> = ro.shape().iter().map(|&d| d as u32).collect();
                let shape = Shape::from_dims(&dims).map_err(|e| PyValueError::new_err(e.to_string()))?;
                let io = sess.describe(shape).map_err(to_py_err)?;
                let in_slice = ro.as_slice().map_err(|_| PyValueError::new_err("input must be contiguous"))?;
                let in_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(in_slice.as_ptr().cast(), std::mem::size_of_val(in_slice))
                };
                let od = io.output.shape.dimensions;
                let mut out_vec = vec![half::f16::ZERO; (od[0] * od[1] * od[2] * od[3]) as usize];
                let out_bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(out_vec.as_mut_ptr().cast(), out_vec.len() * 2)
                };
                sess.run(shape, in_bytes, out_bytes).map_err(to_py_err)?;
                let out_arr = ndarray::Array4::from_shape_vec(
                    (od[0] as usize, od[1] as usize, od[2] as usize, od[3] as usize),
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
}

use numpy::ndarray;

#[pyfunction]
#[pyo3(signature = (*directories, include_cufft = false))]
fn load_cuda_libraries(directories: Vec<PathBuf>, include_cufft: bool) -> PyResult<Vec<PathBuf>> {
    let refs: Vec<&Path> = directories.iter().map(PathBuf::as_path).collect();
    umzi_infer::load_cuda_libraries(&refs, include_cufft)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pymodule]
fn umzi_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SessionOptions>()?;
    m.add_class::<TensorInfo>()?;
    m.add_class::<InferenceSession>()?;
    m.add_function(wrap_pyfunction!(load_cuda_libraries, m)?)?;
    Ok(())
}
