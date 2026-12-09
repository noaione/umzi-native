use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use umzi_common::model::IoDesc;
use umzi_common::{ModelInfo, ModelPackage, Precision, Shape, TilingOptions};
use umzi_cuda::load_cuda_libraries;

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::open_kernel;
use crate::tiler::PageTiler;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum CacheStatus {
    #[default]
    Disabled = 0,
    Miss = 1,
    Hit = 2,
    Rebuilt = 3,
    Unavailable = 4,
}

#[derive(Debug, Clone, Default)]
pub struct SessionInfo {
    pub cache_status: CacheStatus,
    pub prepared_input: Option<Shape>,
    pub buffer_bytes: [u64; 4],
    pub startup_device_used_bytes: [u64; 4],
    pub model_load_ms: f64,
    pub shape_setup_ms: [f64; 4],
}

#[derive(Debug, Clone, Default)]
pub struct MemoryInfo {
    pub buffer_bytes: [u64; 4],
    pub device_free: u64,
    pub device_total: u64,
}

#[derive(Debug, Clone)]
pub struct SessionOptions {
    pub device_id: i32,
    pub precision: Precision,
    pub enable_cuda_graph: bool,
    pub cache_dir: Option<PathBuf>,
    pub dll_dirs: Vec<PathBuf>,
    pub kernel_options: BTreeMap<String, i64>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            device_id: 0,
            precision: Precision::Mixed,
            enable_cuda_graph: true,
            cache_dir: None,
            dll_dirs: Vec::new(),
            kernel_options: BTreeMap::new(),
        }
    }
}

pub struct InferenceSession {
    kernel: Box<dyn KernelSession>,
    _tiler: Option<PageTiler>,
    model_load_ms: f64,
}

impl InferenceSession {
    pub fn open(model_path: impl AsRef<Path>, options: SessionOptions) -> Result<Self> {
        if options.device_id < 0 {
            return Err(InferError::InvalidArgument(
                "device_id must be a non-negative CUDA device index".into(),
            ));
        }
        let start = Instant::now();
        let package = ModelPackage::open(model_path)?;
        if !options.dll_dirs.is_empty() {
            let dirs: Vec<&Path> = options.dll_dirs.iter().map(PathBuf::as_path).collect();
            load_cuda_libraries(&dirs, package.family.requires_cufft())?;
        }
        let kernel = open_kernel(&package, &options)?;
        let model_load_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            kernel,
            _tiler: None,
            model_load_ms,
        })
    }

    pub fn model_info(&self) -> ModelInfo {
        self.kernel.model_info()
    }

    pub fn tensors(&self) -> IoDesc {
        self.kernel.tensors()
    }

    pub fn describe(&self, shape: Shape) -> Result<IoDesc> {
        self.kernel.describe(shape)
    }

    pub fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        self.kernel.estimate_memory(shape)
    }

    pub fn prepare(&mut self, shape: Shape) -> Result<()> {
        self.kernel.prepare_shape(shape)
    }

    pub fn run(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let io = self.kernel.describe(shape)?;
        if (input.len() as u64) < io.input.bytes || (output.len() as u64) < io.output.bytes {
            return Err(InferError::InvalidArgument(format!(
                "Contiguous input and output require {} and {} bytes, respectively",
                io.input.bytes, io.output.bytes
            )));
        }
        self.kernel.run_host(shape, input, output)
    }

    pub fn run_tiled(
        &mut self,
        _height: u32,
        _width: u32,
        _options: TilingOptions,
        _input: &[u8],
        _output: &mut [u8],
        _variable: bool,
    ) -> Result<()> {
        Err(InferError::Unimplemented("GPU page tiler"))
    }

    pub fn session_info(&self) -> SessionInfo {
        let mut info = self.kernel.session_info();
        info.model_load_ms = self.model_load_ms;
        info
    }

    pub fn cache_message(&self) -> &str {
        self.kernel.cache_message()
    }

    pub fn kernel_message(&self) -> String {
        self.kernel.kernel_message()
    }

    pub fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        self.kernel.diagnostics()
    }
}
