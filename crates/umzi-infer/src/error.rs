use thiserror::Error;
use umzi_common::CommonError;
use umzi_cuda::CudaError;

pub type Result<T> = std::result::Result<T, InferError>;

#[derive(Debug, Error)]
pub enum InferError {
    #[error(transparent)]
    Common(#[from] CommonError),

    #[error(transparent)]
    Cuda(#[from] CudaError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Out of memory: {0}")]
    OutOfMemory(String),

    #[error("Not yet implemented in Rust runtime: {0}")]
    Unimplemented(&'static str),

    #[error("{0}")]
    InvalidArgument(String),
}
