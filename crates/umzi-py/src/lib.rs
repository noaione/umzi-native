use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use umzi_infer::{InferError, InferenceSession as RustSession, Precision, SessionOptions as RustOptions};

fn to_py_err(err: InferError) -> PyErr {
    match err {
        InferError::OutOfMemory(msg) => PyMemoryError::new_err(msg),
        InferError::InvalidArgument(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

#[pyclass(module = "umzi_native")]
#[derive(Clone, Default)]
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

    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_none()
    }
}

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
    m.add_class::<InferenceSession>()?;
    m.add_function(wrap_pyfunction!(load_cuda_libraries, m)?)?;
    Ok(())
}
