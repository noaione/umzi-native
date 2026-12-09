use std::ffi::{c_int, c_void};

use crate::sys::cuda::CUstream;

pub type CublasStatus = c_int;
pub type CublasLtHandle = *mut c_void;
pub type CublasLtMatmulDesc = *mut c_void;
pub type CublasLtMatrixLayout = *mut c_void;
pub type CublasLtMatmulPreference = *mut c_void;

pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
pub const CUBLAS_STATUS_ALLOC_FAILED: CublasStatus = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: CublasStatus,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

pub struct CublasLtApi {
    pub get_version: unsafe extern "system" fn() -> usize,
    pub create: unsafe extern "system" fn(*mut CublasLtHandle) -> CublasStatus,
    pub destroy: unsafe extern "system" fn(CublasLtHandle) -> CublasStatus,
    pub matmul_desc_create:
        unsafe extern "system" fn(*mut CublasLtMatmulDesc, c_int, c_int) -> CublasStatus,
    pub matmul_desc_destroy: unsafe extern "system" fn(CublasLtMatmulDesc) -> CublasStatus,
    pub matmul_desc_set_attribute:
        unsafe extern "system" fn(CublasLtMatmulDesc, c_int, *const c_void, usize) -> CublasStatus,
    pub matrix_layout_create:
        unsafe extern "system" fn(*mut CublasLtMatrixLayout, c_int, u64, u64, i64) -> CublasStatus,
    pub matrix_layout_destroy: unsafe extern "system" fn(CublasLtMatrixLayout) -> CublasStatus,
    pub matmul_preference_create:
        unsafe extern "system" fn(*mut CublasLtMatmulPreference) -> CublasStatus,
    pub matmul_preference_destroy:
        unsafe extern "system" fn(CublasLtMatmulPreference) -> CublasStatus,
    pub matmul_preference_set_attribute: unsafe extern "system" fn(
        CublasLtMatmulPreference,
        c_int,
        *const c_void,
        usize,
    ) -> CublasStatus,
    pub matmul_algo_get_heuristic: unsafe extern "system" fn(
        CublasLtHandle,
        CublasLtMatmulDesc,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        CublasLtMatmulPreference,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> CublasStatus,
    pub matmul_algo_check: unsafe extern "system" fn(
        CublasLtHandle,
        CublasLtMatmulDesc,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        CublasLtMatrixLayout,
        *const CublasLtMatmulAlgo,
        *mut CublasLtMatmulHeuristicResult,
    ) -> CublasStatus,
    pub matmul: unsafe extern "system" fn(
        CublasLtHandle,
        CublasLtMatmulDesc,
        *const c_void,
        *const c_void,
        CublasLtMatrixLayout,
        *const c_void,
        CublasLtMatrixLayout,
        *const c_void,
        *const c_void,
        CublasLtMatrixLayout,
        *mut c_void,
        CublasLtMatrixLayout,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        CUstream,
    ) -> CublasStatus,
}
