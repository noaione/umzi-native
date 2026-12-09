pub mod figsr;
pub mod gaterv2;
pub mod gaterv3;
pub mod gfisrv2;
pub mod moesr;
pub mod mosr;
pub mod smosr;

use umzi_common::{ModelFamily, ModelPackage};

use crate::error::Result;
use crate::kernel::KernelSession;
use crate::session::SessionOptions;

pub fn open_kernel(
    package: &ModelPackage,
    options: &SessionOptions,
) -> Result<Box<dyn KernelSession>> {
    match package.family {
        ModelFamily::SMoSR => Ok(Box::new(smosr::SmosrSession::open(package, options)?)),
        ModelFamily::FiGSR => Ok(Box::new(figsr::FigsrSession::open(package, options)?)),
        ModelFamily::MoESR => Ok(Box::new(moesr::MoesrSession::open(package, options)?)),
        ModelFamily::MoSR => Ok(Box::new(mosr::MosrSession::open(package, options)?)),
        ModelFamily::GFISRv2 => Ok(Box::new(gfisrv2::Gfisrv2Session::open(package, options)?)),
        ModelFamily::GateRV2 => Ok(Box::new(gaterv2::Gaterv2Session::open(package, options)?)),
        ModelFamily::GateRV3 => Ok(Box::new(gaterv3::Gaterv3Session::open(package, options)?)),
    }
}

/// Spatial size and channel counts of one convolution in a kernel's forward pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConvDims {
    pub h: i32,
    pub w: i32,
    pub cin: usize,
    pub cout: usize,
}
