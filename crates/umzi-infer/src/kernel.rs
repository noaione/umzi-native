use umzi_common::model::IoDesc;
use umzi_common::{ModelInfo, Shape, TilingConstraints};

use crate::error::Result;
use crate::session::{MemoryInfo, SessionInfo};

/// Per-model-family GPU execution backend implemented by each kernel module.
pub trait KernelSession: Send {
    fn model_info(&self) -> ModelInfo;
    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints::default()
    }
    fn tensors(&self) -> IoDesc;
    fn describe(&self, shape: Shape) -> Result<IoDesc>;
    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo>;
    fn prepare_shape(&mut self, shape: Shape) -> Result<()>;
    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()>;
    fn enqueue_device(
        &mut self,
        shape: Shape,
        input: u64,
        output: u64,
        stream: umzi_cuda::sys::cuda::CUstream,
    ) -> Result<()>;
    fn session_info(&self) -> SessionInfo;
    fn cache_message(&self) -> &str {
        ""
    }
    fn kernel_message(&self) -> String {
        String::new()
    }
    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        Vec::new()
    }
    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        None
    }
}
