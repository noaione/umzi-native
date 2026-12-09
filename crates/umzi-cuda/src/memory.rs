use std::ffi::c_void;
use std::ptr;

use crate::context::{ContextScope, check_cuda};
use crate::error::{CudaError, Result};
use crate::loader::CudaRuntime;
use crate::sys::cuda::{CUcontext, CUdevice, CUdeviceptr, CUuuid, CUDA_SUCCESS};
use crate::sys::nvml::NvmlMemory;

#[derive(Debug, Clone, Copy, Default)]
pub struct VramInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

pub fn device_vram_info(device: CUdevice) -> Result<VramInfo> {
    let api = CudaRuntime::driver()?;
    let (mut free_bytes, mut total_bytes) = (0usize, 0usize);
    check_cuda(
        unsafe { (api.cu_mem_get_info)(&mut free_bytes, &mut total_bytes) },
        "cuMemGetInfo",
    )?;
    if let Some(nvml) = CudaRuntime::nvml() {
        let mut uuid = CUuuid::default();
        if unsafe { (api.cu_device_get_uuid)(&mut uuid, device) } == CUDA_SUCCESS {
            let b = uuid.bytes;
            let text = std::ffi::CString::new(format!(
                "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
            ))
            .ok();
            if let Some(uuid_c) = text {
                let mut handle: *mut c_void = ptr::null_mut();
                if unsafe { (nvml.handle_by_uuid)(uuid_c.as_ptr(), &mut handle) } == 0 && !handle.is_null() {
                    let mut mem = NvmlMemory::default();
                    if unsafe { (nvml.memory_info)(handle, &mut mem) } == 0 {
                        free_bytes = free_bytes.min(mem.free as usize);
                    }
                }
            }
        }
    }
    Ok(VramInfo {
        free_bytes,
        total_bytes,
    })
}

pub fn require_device_memory(required: usize, what: &'static str, device: CUdevice) -> Result<()> {
    if required == 0 {
        return Ok(());
    }
    let info = device_vram_info(device)?;
    if required > info.free_bytes {
        return Err(CudaError::OutOfMemory { operation: what });
    }
    Ok(())
}

/// RAII device memory allocation bound to its owning CUDA context.
pub struct DeviceBuffer {
    context: CUcontext,
    ptr: CUdeviceptr,
    bytes: usize,
}

impl DeviceBuffer {
    pub fn alloc(context: CUcontext, device: CUdevice, bytes: usize, what: &'static str) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                context,
                ptr: 0,
                bytes: 0,
            });
        }
        let _scope = ContextScope::push(context)?;
        require_device_memory(bytes, what, device)?;
        let api = CudaRuntime::driver()?;
        let mut ptr: CUdeviceptr = 0;
        check_cuda(unsafe { (api.cu_mem_alloc)(&mut ptr, bytes) }, what)?;
        Ok(Self {
            context,
            ptr,
            bytes,
        })
    }

    pub const fn as_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub const fn len(&self) -> usize {
        self.bytes
    }

    pub const fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(api) = CudaRuntime::driver() {
                let _scope = ContextScope::push(self.context);
                unsafe {
                    (api.cu_mem_free)(self.ptr);
                }
            }
        }
    }
}

/// RAII pinned host memory buffer allocated via `cuMemAllocHost`.
pub struct PinnedBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                bytes: 0,
            });
        }
        let api = CudaRuntime::driver()?;
        let mut ptr: *mut c_void = ptr::null_mut();
        check_cuda(
            unsafe { (api.cu_mem_alloc_host)(&mut ptr, bytes) },
            "cuMemAllocHost",
        )?;
        Ok(Self { ptr, bytes })
    }

    pub const fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    pub const fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    pub const fn len(&self) -> usize {
        self.bytes
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Ok(api) = CudaRuntime::driver() {
                unsafe {
                    (api.cu_mem_free_host)(self.ptr);
                }
            }
        }
    }
}

/// IEEE binary16 with round-to-nearest-even, matching `__float2half_rn`.
pub fn float_to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude >= 0x7f80_0000 {
        return sign | 0x7c00 | if magnitude > 0x7f80_0000 { 0x0200 } else { 0 };
    }
    if magnitude >= 0x477f_f000 {
        return sign | 0x7c00;
    }
    if magnitude < 0x3880_0000 {
        if magnitude < 0x3300_0000 {
            return sign;
        }
        let exponent = magnitude >> 23;
        let mantissa = (magnitude & 0x007f_ffff) | 0x0080_0000;
        let shift = 126 - exponent;
        let mut result = mantissa >> shift;
        let rest = mantissa & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rest > halfway || (rest == halfway && (result & 1) != 0) {
            result += 1;
        }
        return sign | (result as u16);
    }
    let mut result = (magnitude - 0x3800_0000) >> 13;
    let rest = magnitude & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (result & 1) != 0) {
        result += 1;
    }
    sign | (result as u16)
}
