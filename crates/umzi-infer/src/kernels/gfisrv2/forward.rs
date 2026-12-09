//! Kernel launch helpers and forward-pass dispatch and execution.

use super::{Gfisrv2Session, KernelFn, SCALE, THREADS};
use crate::error::Result;
use std::ffi::c_void;
use umzi_cuda::sys::cuda::{CUdeviceptr, CUstream};
use umzi_cuda::{launch_kernel, memcpy_d_to_d_async};

impl Gfisrv2Session {
    pub(super) fn launch(
        &self,
        stream: CUstream,
        id: KernelFn,
        count: i32,
        prefix: &mut [*mut c_void],
    ) -> Result<()> {
        let mut cnt = count;
        let mut params = Vec::with_capacity(prefix.len() + 1);
        params.extend_from_slice(prefix);
        params.push((&mut cnt as *mut i32).cast());
        let grid_x = ((count + THREADS - 1) / THREADS) as u32;
        launch_kernel(
            self.shared.functions[id as usize],
            stream,
            (grid_x, 1, 1),
            (THREADS as u32, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    pub(super) fn launch_grid(
        &self,
        stream: CUstream,
        id: KernelFn,
        grid_x: i32,
        block_x: i32,
        shared_bytes: usize,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        launch_kernel(
            self.shared.functions[id as usize],
            stream,
            (grid_x as u32, 1, 1),
            (block_x as u32, 1, 1),
            shared_bytes as u32,
            params,
        )?;
        Ok(())
    }

    pub(super) fn forward(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        if !self.reduced() {
            self.forward_fp32(input, output, stream)
        } else {
            self.forward_nhwc(input, output, stream)
        }
    }

    pub(super) fn execute(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        if let Some(exec) = &self.executable {
            let bytes = self.shape.rgb_bytes(Self::element_bytes(self.half_io())) as usize;
            if input != self.stage_in.as_ptr() {
                memcpy_d_to_d_async(self.stage_in.as_ptr(), input, bytes, target)?;
            }
            exec.launch(target)?;
            if output != self.stage_out.as_ptr() {
                memcpy_d_to_d_async(
                    output,
                    self.stage_out.as_ptr(),
                    bytes * (SCALE as usize) * (SCALE as usize),
                    target,
                )?;
            }
            return Ok(());
        }
        self.bind_stream(target)?;
        self.forward(input, output, target)
    }
}
