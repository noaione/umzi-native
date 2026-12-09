use std::ffi::{c_char, c_int, c_void};

use crate::sys::cuda::CUstream;

pub type CudnnStatus = c_int;
pub type CudnnHandle = *mut c_void;
pub type CudnnTensorDescriptor = *mut c_void;
pub type CudnnFilterDescriptor = *mut c_void;
pub type CudnnConvolutionDescriptor = *mut c_void;
pub type CudnnBackendDescriptor = *mut c_void;

pub const CUDNN_STATUS_SUCCESS: CudnnStatus = 0;
pub const CUDNN_STATUS_ALLOC_FAILED: CudnnStatus = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudnnConvolutionFwdAlgoPerf {
    pub algo: c_int,
    pub status: CudnnStatus,
    pub time: f32,
    pub memory: usize,
    pub determinism: c_int,
    pub math_type: c_int,
    pub reserved: [c_int; 3],
}

pub struct CudnnApi {
    pub get_version: unsafe extern "system" fn() -> usize,
    pub get_error_string: unsafe extern "system" fn(CudnnStatus) -> *const c_char,
    pub create: unsafe extern "system" fn(*mut CudnnHandle) -> CudnnStatus,
    pub destroy: unsafe extern "system" fn(CudnnHandle) -> CudnnStatus,
    pub set_stream: unsafe extern "system" fn(CudnnHandle, CUstream) -> CudnnStatus,

    // Legacy 2D convolution descriptors (used by GateRV3/GateRV2/etc.)
    pub create_tensor_descriptor: unsafe extern "system" fn(*mut CudnnTensorDescriptor) -> CudnnStatus,
    pub destroy_tensor_descriptor: unsafe extern "system" fn(CudnnTensorDescriptor) -> CudnnStatus,
    pub set_tensor4d_descriptor: unsafe extern "system" fn(
        CudnnTensorDescriptor,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> CudnnStatus,
    pub create_filter_descriptor: unsafe extern "system" fn(*mut CudnnFilterDescriptor) -> CudnnStatus,
    pub destroy_filter_descriptor: unsafe extern "system" fn(CudnnFilterDescriptor) -> CudnnStatus,
    pub set_filter4d_descriptor: unsafe extern "system" fn(
        CudnnFilterDescriptor,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> CudnnStatus,
    pub create_convolution_descriptor:
        unsafe extern "system" fn(*mut CudnnConvolutionDescriptor) -> CudnnStatus,
    pub destroy_convolution_descriptor:
        unsafe extern "system" fn(CudnnConvolutionDescriptor) -> CudnnStatus,
    pub set_convolution2d_descriptor: unsafe extern "system" fn(
        CudnnConvolutionDescriptor,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> CudnnStatus,
    pub set_convolution_math_type:
        unsafe extern "system" fn(CudnnConvolutionDescriptor, c_int) -> CudnnStatus,
    pub get_convolution_forward_algorithm_v7: unsafe extern "system" fn(
        CudnnHandle,
        CudnnTensorDescriptor,
        CudnnFilterDescriptor,
        CudnnConvolutionDescriptor,
        CudnnTensorDescriptor,
        c_int,
        *mut c_int,
        *mut CudnnConvolutionFwdAlgoPerf,
    ) -> CudnnStatus,
    pub get_convolution_forward_workspace_size: unsafe extern "system" fn(
        CudnnHandle,
        CudnnTensorDescriptor,
        CudnnFilterDescriptor,
        CudnnConvolutionDescriptor,
        CudnnTensorDescriptor,
        c_int,
        *mut usize,
    ) -> CudnnStatus,
    pub convolution_forward: unsafe extern "system" fn(
        CudnnHandle,
        *const c_void,
        CudnnTensorDescriptor,
        *const c_void,
        CudnnFilterDescriptor,
        *const c_void,
        CudnnConvolutionDescriptor,
        c_int,
        *mut c_void,
        usize,
        *const c_void,
        CudnnTensorDescriptor,
        *mut c_void,
    ) -> CudnnStatus,

    // cuDNN 9 Backend Graph API
    pub backend_create_descriptor:
        unsafe extern "system" fn(c_int, *mut CudnnBackendDescriptor) -> CudnnStatus,
    pub backend_destroy_descriptor: unsafe extern "system" fn(CudnnBackendDescriptor) -> CudnnStatus,
    pub backend_set_attribute: unsafe extern "system" fn(
        CudnnBackendDescriptor,
        c_int,
        c_int,
        i64,
        *const c_void,
    ) -> CudnnStatus,
    pub backend_get_attribute: unsafe extern "system" fn(
        CudnnBackendDescriptor,
        c_int,
        c_int,
        i64,
        *mut i64,
        *mut c_void,
    ) -> CudnnStatus,
    pub backend_finalize: unsafe extern "system" fn(CudnnBackendDescriptor) -> CudnnStatus,
    pub backend_execute: unsafe extern "system" fn(
        CudnnHandle,
        CudnnBackendDescriptor,
        CudnnBackendDescriptor,
    ) -> CudnnStatus,
}
