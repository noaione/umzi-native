use std::ffi::CStr;
use std::ptr;

use crate::error::{CudaError, Result};
use crate::loader::CudaRuntime;
use crate::sys::cuda::*;

#[derive(Debug, Clone, Copy)]
pub struct KernelImage {
    pub capability: i32,
    pub data: &'static [u8],
}

pub fn check_cuda(status: CUresult, operation: &'static str) -> Result<()> {
    if status == CUDA_SUCCESS {
        return Ok(());
    }
    if status == CUDA_ERROR_OUT_OF_MEMORY {
        return Err(CudaError::OutOfMemory { operation });
    }
    let detail = CudaRuntime::driver()
        .ok()
        .and_then(|api| {
            let mut msg: *const std::ffi::c_char = ptr::null();
            let rc = unsafe { (api.cu_get_error_string)(status, &mut msg) };
            if rc == CUDA_SUCCESS && !msg.is_null() {
                Some(unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned())
            } else {
                None
            }
        })
        .unwrap_or_else(|| format!("CUDA error {status}"));
    Err(CudaError::Driver {
        operation,
        code: status,
        detail,
    })
}

/// Pushes a CUDA context on construction if not already current, and pops it on drop.
pub struct ContextScope {
    pushed: bool,
}

impl ContextScope {
    pub fn push(context: CUcontext) -> Result<Self> {
        let api = CudaRuntime::driver()?;
        let mut current: CUcontext = ptr::null_mut();
        check_cuda(unsafe { (api.cu_ctx_get_current)(&mut current) }, "cuCtxGetCurrent")?;
        if current != context {
            check_cuda(unsafe { (api.cu_ctx_push_current)(context) }, "cuCtxPushCurrent")?;
            Ok(Self { pushed: true })
        } else {
            Ok(Self { pushed: false })
        }
    }
}

impl Drop for ContextScope {
    fn drop(&mut self) {
        if self.pushed {
            if let Ok(api) = CudaRuntime::driver() {
                let mut previous: CUcontext = ptr::null_mut();
                unsafe {
                    (api.cu_ctx_pop_current)(&mut previous);
                }
            }
        }
    }
}

/// Retained primary CUDA context for a device; released automatically on drop.
pub struct PrimaryContext {
    pub device: CUdevice,
    pub context: CUcontext,
}

impl PrimaryContext {
    pub fn retain(device_index: i32) -> Result<Self> {
        let api = CudaRuntime::driver()?;
        check_cuda(unsafe { (api.cu_init)(0) }, "cuInit")?;
        let mut device: CUdevice = 0;
        check_cuda(unsafe { (api.cu_device_get)(&mut device, device_index) }, "cuDeviceGet")?;
        let mut context: CUcontext = ptr::null_mut();
        check_cuda(
            unsafe { (api.cu_device_primary_ctx_retain)(&mut context, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        Ok(Self { device, context })
    }

    pub fn scope(&self) -> Result<ContextScope> {
        ContextScope::push(self.context)
    }

    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        let api = CudaRuntime::driver()?;
        let (mut major, mut minor) = (0i32, 0i32);
        check_cuda(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    self.device,
                )
            },
            "CUDA capability",
        )?;
        check_cuda(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    self.device,
                )
            },
            "CUDA capability",
        )?;
        Ok((major, minor))
    }

    pub fn load_kernel_module(
        &self,
        cubins: &[KernelImage],
        ptx: &'static KernelImage,
    ) -> Result<(CUmodule, &'static KernelImage)> {
        let api = CudaRuntime::driver()?;
        let (major, minor) = self.compute_capability()?;
        let capability = 10 * major + minor;
        if capability < ptx.capability {
            return Err(CudaError::Unsupported(format!(
                "Kernel requires CUDA compute capability {}.{} or higher",
                ptx.capability / 10,
                ptx.capability % 10
            )));
        }

        let mut selected: Option<&'static KernelImage> = None;
        for cubin in cubins {
            if cubin.capability / 10 == major
                && cubin.capability <= capability
                && selected.is_none_or(|prev| cubin.capability > prev.capability)
            {
                // SAFETY: `cubins` entries come from static tables generated in build.rs;
                // callers pass `'static` slices.
                let static_cubin: &'static KernelImage = unsafe { &*(cubin as *const KernelImage) };
                selected = Some(static_cubin);
            }
        }
        let mut image = selected.unwrap_or(ptx);
        let mut module: CUmodule = ptr::null_mut();
        let mut status = unsafe { (api.cu_module_load_data)(&mut module, image.data.as_ptr().cast()) };
        if status == CUDA_ERROR_NO_BINARY_FOR_GPU && !ptr::eq(image, ptx) {
            image = ptx;
            status = unsafe { (api.cu_module_load_data)(&mut module, image.data.as_ptr().cast()) };
        }
        if ptr::eq(image, ptx)
            && (status == CUDA_ERROR_UNSUPPORTED_PTX_VERSION || status == CUDA_ERROR_JIT_COMPILER_NOT_FOUND)
        {
            check_cuda(
                status,
                "Could not JIT the PTX fallback; install a CUDA 13-capable NVIDIA driver with PTX JIT support",
            )?;
        }
        check_cuda(status, "Load Umzi CUDA kernels")?;
        Ok((module, image))
    }
}

impl Drop for PrimaryContext {
    fn drop(&mut self) {
        if let Ok(api) = CudaRuntime::driver() {
            unsafe {
                (api.cu_device_primary_ctx_release)(self.device);
            }
        }
    }
}
