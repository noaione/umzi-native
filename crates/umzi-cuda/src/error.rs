use thiserror::Error;

pub type Result<T> = std::result::Result<T, CudaError>;

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("{operation}: out of memory; try a smaller tile or batch")]
    OutOfMemory { operation: &'static str },

    #[error("{operation}: {detail}")]
    Driver {
        operation: &'static str,
        code: i32,
        detail: String,
    },

    #[error("{operation}: cuBLASLt status {code}")]
    CublasLt { operation: &'static str, code: i32 },

    #[error("{operation}: {detail}")]
    Cudnn {
        operation: &'static str,
        code: i32,
        detail: String,
    },

    #[error("{operation}: cuFFT status {code}")]
    Cufft { operation: &'static str, code: i32 },

    #[error("{0}")]
    Load(String),

    #[error("{0}")]
    Unsupported(String),
}
