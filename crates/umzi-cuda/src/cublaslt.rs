use std::ffi::{c_int, c_void};
use std::ptr;

use crate::error::{CudaError, Result};
use crate::loader::CudaRuntime;
use crate::sys::cublaslt::*;
use crate::sys::cuda::{CUdeviceptr, CUstream};

pub fn check_cublas(status: CublasStatus, operation: &'static str) -> Result<()> {
    if status == CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    if status == CUBLAS_STATUS_ALLOC_FAILED {
        return Err(CudaError::OutOfMemory { operation });
    }
    Err(CudaError::CublasLt {
        operation,
        code: status,
    })
}

pub fn cublaslt_version() -> Result<usize> {
    let api = CudaRuntime::cublaslt()?;
    Ok(unsafe { (api.get_version)() })
}

pub struct CublasLtHandleGuard {
    handle: CublasLtHandle,
}

unsafe impl Send for CublasLtHandleGuard {}

impl CublasLtHandleGuard {
    pub fn create() -> Result<Self> {
        let api = CudaRuntime::cublaslt()?;
        let mut handle: CublasLtHandle = ptr::null_mut();
        check_cublas(unsafe { (api.create)(&mut handle) }, "cublasLtCreate")?;
        Ok(Self { handle })
    }

    pub const fn raw(&self) -> CublasLtHandle {
        self.handle
    }
}

impl Drop for CublasLtHandleGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Ok(api) = CudaRuntime::cublaslt() {
                unsafe {
                    (api.destroy)(self.handle);
                }
            }
        }
    }
}

pub struct CublasLtPreferenceGuard {
    handle: CublasLtMatmulPreference,
}

unsafe impl Send for CublasLtPreferenceGuard {}

impl CublasLtPreferenceGuard {
    pub fn create(workspace_limit: u64) -> Result<Self> {
        let api = CudaRuntime::cublaslt()?;
        let mut handle: CublasLtMatmulPreference = ptr::null_mut();
        check_cublas(
            unsafe { (api.matmul_preference_create)(&mut handle) },
            "cublasLtMatmulPreferenceCreate",
        )?;
        let pref = Self { handle };
        check_cublas(
            unsafe {
                (api.matmul_preference_set_attribute)(
                    pref.handle,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&workspace_limit as *const u64).cast(),
                    std::mem::size_of::<u64>(),
                )
            },
            "cublasLtMatmulPreferenceSetAttribute",
        )?;
        Ok(pref)
    }

    pub const fn raw(&self) -> CublasLtMatmulPreference {
        self.handle
    }
}

impl Drop for CublasLtPreferenceGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Ok(api) = CudaRuntime::cublaslt() {
                unsafe {
                    (api.matmul_preference_destroy)(self.handle);
                }
            }
        }
    }
}

pub struct CublasLtGemmPlan {
    desc: CublasLtMatmulDesc,
    weight: CublasLtMatrixLayout,
    input: CublasLtMatrixLayout,
    output: CublasLtMatrixLayout,
    pub algorithm: CublasLtMatmulAlgo,
    pub workspace: usize,
    pub half_compute: bool,
}

unsafe impl Send for CublasLtGemmPlan {}

impl CublasLtGemmPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        half_compute: bool,
        with_bias: bool,
        bias_type: Option<c_int>,
        weight_rows: u64,
        weight_cols: u64,
        weight_ld: i64,
        input_rows: u64,
        input_cols: u64,
        input_ld: i64,
        output_type: c_int,
        output_rows: u64,
        output_cols: u64,
        output_ld: i64,
    ) -> Result<Self> {
        let api = CudaRuntime::cublaslt()?;
        let mut plan = Self {
            desc: ptr::null_mut(),
            weight: ptr::null_mut(),
            input: ptr::null_mut(),
            output: ptr::null_mut(),
            algorithm: CublasLtMatmulAlgo::default(),
            workspace: 0,
            half_compute,
        };
        let compute = if half_compute {
            CUBLAS_COMPUTE_16F
        } else {
            CUBLAS_COMPUTE_32F
        };
        let scale = if half_compute { CUDA_R_16F } else { CUDA_R_32F };
        check_cublas(
            unsafe { (api.matmul_desc_create)(&mut plan.desc, compute, scale) },
            "cublasLtMatmulDescCreate",
        )?;
        let transpose = CUBLAS_OP_T;
        check_cublas(
            unsafe {
                (api.matmul_desc_set_attribute)(
                    plan.desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    (&transpose as *const c_int).cast(),
                    std::mem::size_of::<c_int>(),
                )
            },
            "cublasLtMatmulDescSetAttribute",
        )?;
        if with_bias {
            let epilogue = CUBLASLT_EPILOGUE_BIAS;
            check_cublas(
                unsafe {
                    (api.matmul_desc_set_attribute)(
                        plan.desc,
                        CUBLASLT_MATMUL_DESC_EPILOGUE,
                        (&epilogue as *const u32).cast(),
                        std::mem::size_of::<u32>(),
                    )
                },
                "cublasLtMatmulDescSetAttribute",
            )?;
            if let Some(bt) = bias_type {
                check_cublas(
                    unsafe {
                        (api.matmul_desc_set_attribute)(
                            plan.desc,
                            CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                            (&bt as *const c_int).cast(),
                            std::mem::size_of::<c_int>(),
                        )
                    },
                    "cublasLtMatmulDescSetAttribute",
                )?;
            }
        }
        check_cublas(
            unsafe {
                (api.matrix_layout_create)(
                    &mut plan.weight,
                    CUDA_R_16F,
                    weight_rows,
                    weight_cols,
                    weight_ld,
                )
            },
            "cublasLtMatrixLayoutCreate",
        )?;
        check_cublas(
            unsafe {
                (api.matrix_layout_create)(
                    &mut plan.input,
                    CUDA_R_16F,
                    input_rows,
                    input_cols,
                    input_ld,
                )
            },
            "cublasLtMatrixLayoutCreate",
        )?;
        check_cublas(
            unsafe {
                (api.matrix_layout_create)(
                    &mut plan.output,
                    output_type,
                    output_rows,
                    output_cols,
                    output_ld,
                )
            },
            "cublasLtMatrixLayoutCreate",
        )?;
        Ok(plan)
    }

    pub fn set_bias_pointer(&self, bias: CUdeviceptr) -> Result<()> {
        let api = CudaRuntime::cublaslt()?;
        check_cublas(
            unsafe {
                (api.matmul_desc_set_attribute)(
                    self.desc,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    (&bias as *const CUdeviceptr).cast(),
                    std::mem::size_of::<CUdeviceptr>(),
                )
            },
            "cublasLtMatmulDescSetAttribute",
        )
    }

    pub fn check_algo(
        &self,
        blas: CublasLtHandle,
        algo: &CublasLtMatmulAlgo,
    ) -> Result<Option<CublasLtMatmulHeuristicResult>> {
        let api = CudaRuntime::cublaslt()?;
        let mut checked = CublasLtMatmulHeuristicResult::default();
        let status = unsafe {
            (api.matmul_algo_check)(
                blas,
                self.desc,
                self.weight,
                self.input,
                self.output,
                self.output,
                algo as *const CublasLtMatmulAlgo,
                &mut checked,
            )
        };
        if status == CUBLAS_STATUS_SUCCESS && checked.state == CUBLAS_STATUS_SUCCESS {
            Ok(Some(checked))
        } else {
            Ok(None)
        }
    }

    pub fn heuristics(
        &self,
        blas: CublasLtHandle,
        workspace_limit: u64,
        max_results: usize,
    ) -> Result<Vec<CublasLtMatmulHeuristicResult>> {
        let api = CudaRuntime::cublaslt()?;
        let pref = CublasLtPreferenceGuard::create(workspace_limit)?;
        let mut results = vec![CublasLtMatmulHeuristicResult::default(); max_results];
        let mut found: c_int = 0;
        check_cublas(
            unsafe {
                (api.matmul_algo_get_heuristic)(
                    blas,
                    self.desc,
                    self.weight,
                    self.input,
                    self.output,
                    self.output,
                    pref.raw(),
                    max_results as c_int,
                    results.as_mut_ptr(),
                    &mut found,
                )
            },
            "cublasLtMatmulAlgoGetHeuristic",
        )?;
        results.truncate((found.max(0) as usize).min(max_results));
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_status_with_accum(
        &self,
        blas: CublasLtHandle,
        algo: &CublasLtMatmulAlgo,
        workspace: CUdeviceptr,
        workspace_bytes: usize,
        out: CUdeviceptr,
        input: CUdeviceptr,
        weight: CUdeviceptr,
        bias: Option<CUdeviceptr>,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<CublasStatus> {
        let api = CudaRuntime::cublaslt()?;
        if let Some(bias_ptr) = bias {
            let status = unsafe {
                (api.matmul_desc_set_attribute)(
                    self.desc,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    (&bias_ptr as *const CUdeviceptr).cast(),
                    std::mem::size_of::<CUdeviceptr>(),
                )
            };
            if status != CUBLAS_STATUS_SUCCESS {
                return Ok(status);
            }
        }
        let one: f32 = 1.0;
        let zero: f32 = 0.0;
        let half_one: u16 = 0x3c00;
        let half_zero: u16 = 0;
        let alpha: *const c_void = if self.half_compute {
            (&half_one as *const u16).cast()
        } else {
            (&one as *const f32).cast()
        };
        let beta: *const c_void = if self.half_compute {
            if accumulate {
                &half_one as *const u16
            } else {
                &half_zero as *const u16
            }
            .cast()
        } else if accumulate {
            (&one as *const f32).cast()
        } else {
            (&zero as *const f32).cast()
        };
        let ws = if workspace_bytes > 0 {
            workspace as *mut c_void
        } else {
            ptr::null_mut()
        };
        Ok(unsafe {
            (api.matmul)(
                blas,
                self.desc,
                alpha,
                weight as *const c_void,
                self.weight,
                input as *const c_void,
                self.input,
                beta,
                out as *const c_void,
                self.output,
                out as *mut c_void,
                self.output,
                algo as *const CublasLtMatmulAlgo,
                ws,
                workspace_bytes,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_status(
        &self,
        blas: CublasLtHandle,
        algo: &CublasLtMatmulAlgo,
        workspace: CUdeviceptr,
        workspace_bytes: usize,
        out: CUdeviceptr,
        input: CUdeviceptr,
        weight: CUdeviceptr,
        bias: Option<CUdeviceptr>,
        stream: CUstream,
    ) -> Result<CublasStatus> {
        self.matmul_status_with_accum(
            blas,
            algo,
            workspace,
            workspace_bytes,
            out,
            input,
            weight,
            bias,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &self,
        blas: CublasLtHandle,
        out: CUdeviceptr,
        input: CUdeviceptr,
        weight: CUdeviceptr,
        bias: Option<CUdeviceptr>,
        scratch: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let status = self.matmul_status(
            blas,
            &self.algorithm,
            scratch,
            self.workspace,
            out,
            input,
            weight,
            bias,
            stream,
        )?;
        check_cublas(status, "cublasLtMatmul")
    }
}

impl Drop for CublasLtGemmPlan {
    fn drop(&mut self) {
        if let Ok(api) = CudaRuntime::cublaslt() {
            unsafe {
                if !self.desc.is_null() {
                    (api.matmul_desc_destroy)(self.desc);
                }
                if !self.weight.is_null() {
                    (api.matrix_layout_destroy)(self.weight);
                }
                if !self.input.is_null() {
                    (api.matrix_layout_destroy)(self.input);
                }
                if !self.output.is_null() {
                    (api.matrix_layout_destroy)(self.output);
                }
            }
        }
    }
}
