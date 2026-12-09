pub mod figsr;
pub mod smosr;

use umzi_common::{ModelFamily, ModelPackage};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::session::SessionOptions;

pub fn open_kernel(package: &ModelPackage, options: &SessionOptions) -> Result<Box<dyn KernelSession>> {
    match package.family {
        ModelFamily::SMoSR => Ok(Box::new(smosr::SmosrSession::open(package, options)?)),
        ModelFamily::FiGSR => Ok(Box::new(figsr::FigsrSession::open(package, options)?)),
        ModelFamily::MoESR => Err(InferError::Unimplemented("moesr kernel runner")),
        ModelFamily::MoSR => Err(InferError::Unimplemented("mosr kernel runner")),
        ModelFamily::GFISRv2 => Err(InferError::Unimplemented("gfisrv2 kernel runner")),
        ModelFamily::GateRV2 => Err(InferError::Unimplemented("gaterv2 kernel runner")),
        ModelFamily::GateRV3 => Err(InferError::Unimplemented("gaterv3 kernel runner")),
    }
}
