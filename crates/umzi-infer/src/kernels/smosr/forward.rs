//! Forward pass: kernel launches, convolution dispatch, SiLU activation and graph-or-eager execution.

use std::ffi::c_void;

use umzi_cuda::sys::cuda::{CUdeviceptr, CUstream};
use umzi_cuda::{
    bind_conv_variant, cudnn_backend_execute, cudnn_set_stream, launch_kernel, memcpy_d_to_d_async,
};

use super::memory::Buffer;
use super::network::Filter;
use super::{CONFIGURATION, FEATURES, SCALE, SmosrSession};
use crate::error::{InferError, Result, narrow};

#[derive(Clone, Copy)]
pub(super) enum KernelFn {
    PackF32 = 0,
    PackF16 = 1,
    InitActivations = 2,
    Silu = 3,
    Gate = 4,
    Concat = 5,
    ShuffleF32 = 6,
    ShuffleF16 = 7,
    PackFull = 8,
    SiluFull = 9,
    GateFull = 10,
    ConcatFull = 11,
    ShuffleFull = 12,
}

pub(super) const KERNEL_NAMES: [&str; 13] = [
    "pack_f32",
    "pack_f16",
    "init_activations",
    "silu",
    "gated_residual",
    "concat",
    "shuffle_f32",
    "shuffle_f16",
    "pack_full",
    "silu_full",
    "gate_full",
    "concat_full",
    "shuffle_full",
];

impl SmosrSession {
    fn launch(
        &self,
        target: CUstream,
        kernel: KernelFn,
        count: i32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let threads = if self.fp16 && matches!(kernel, KernelFn::Silu | KernelFn::Gate) {
            128u32
        } else {
            256u32
        };
        let blocks = narrow::<i32, u32>(count, "SMoSR launch element count")?.div_ceil(threads);
        launch_kernel(
            self.shared.functions[kernel as usize],
            target,
            (blocks, 1, 1),
            (threads, 1, 1),
            0,
            params,
        )?;
        Ok(())
    }

    fn conv(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        filter: Filter,
        bias: CUdeviceptr,
    ) -> Result<bool> {
        let fused_key = [filter.cin, filter.cout, filter.k, 1];
        let unfused_key = [filter.cin, filter.cout, filter.k, 0];
        let (activated, plan_key) = if bias != 0 && self.plans.contains_key(&fused_key) {
            (true, fused_key)
        } else if self.plans.contains_key(&unfused_key) {
            (false, unfused_key)
        } else {
            return Err(InferError::InvalidArgument(
                "Missing prepared SMoSR convolution plan".into(),
            ));
        };
        let weight_ptr = self.shared.weights.as_ptr() + filter.weight as u64;
        let key = [input, weight_ptr, out];
        if !self.variants.contains_key(&key) {
            let desc = bind_conv_variant(
                input,
                weight_ptr,
                out,
                self.workspace.as_ptr(),
                if activated { bias } else { 0 },
            )?;
            self.variants.insert(key, desc);
        }
        cudnn_backend_execute(
            self.cudnn_raw(),
            &self.plans[&plan_key].plan,
            &self.variants[&key],
        )?;
        Ok(activated)
    }

    fn activate(
        &self,
        target: CUstream,
        mut out: CUdeviceptr,
        mut bias: CUdeviceptr,
        silu: &SiluLaunch,
    ) -> Result<()> {
        let SiluLaunch {
            mut area,
            mut elements_i32,
            mut pairs,
            mut table,
        } = *silu;

        if self.fp32 {
            self.launch(
                target,
                KernelFn::SiluFull,
                elements_i32,
                &mut [
                    (&mut out as *mut CUdeviceptr).cast(),
                    (&mut bias as *mut CUdeviceptr).cast(),
                    (&mut area as *mut i32).cast(),
                    (&mut elements_i32 as *mut i32).cast(),
                ],
            )
        } else {
            self.launch(
                target,
                KernelFn::Silu,
                pairs,
                &mut [
                    (&mut out as *mut CUdeviceptr).cast(),
                    (&mut bias as *mut CUdeviceptr).cast(),
                    (&mut table as *mut CUdeviceptr).cast(),
                    (&mut pairs as *mut i32).cast(),
                ],
            )
        }
    }

    pub(super) fn forward(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        let padded = self.shape.padded();
        let mut area = padded.h * padded.w;
        let pixels = padded.pixels();
        let elements = pixels * (FEATURES as usize);
        let mut elements_i32 = narrow::<usize, i32>(elements, "SMoSR element count")?;
        let mut pairs = elements_i32 / 2;
        let mut table = if self.fp16 {
            self.shared.weights.as_ptr() + self.net.bytes as u64
        } else {
            0
        };
        let w_base = self.shared.weights.as_ptr();

        let mut h_in = self.shape.h;
        let mut w_in = self.shape.w;
        let mut pack_count = narrow::<usize, i32>(pixels * 8, "SMoSR pack element count")?;
        let mut rgb_in = self.buffers[Buffer::RgbInput as usize];
        let mut in_ptr = input;
        if self.fp32 {
            self.launch(
                target,
                KernelFn::PackFull,
                pack_count,
                &mut [
                    (&mut rgb_in as *mut CUdeviceptr).cast(),
                    (&mut in_ptr as *mut CUdeviceptr).cast(),
                    (&mut h_in as *mut i32).cast(),
                    (&mut w_in as *mut i32).cast(),
                    (&mut pack_count as *mut i32).cast(),
                ],
            )?;
        } else {
            let fn_kind = if self.fp16 {
                KernelFn::PackF16
            } else {
                KernelFn::PackF32
            };
            self.launch(
                target,
                fn_kind,
                pack_count,
                &mut [
                    (&mut rgb_in as *mut CUdeviceptr).cast(),
                    (&mut in_ptr as *mut CUdeviceptr).cast(),
                    (&mut h_in as *mut i32).cast(),
                    (&mut w_in as *mut i32).cast(),
                    (&mut pack_count as *mut i32).cast(),
                ],
            )?;
        }

        let rgb_skip = self.buffers[Buffer::RgbSkip as usize];
        let mut state = self.buffers[Buffer::State as usize];
        let mut saved = self.buffers[Buffer::Saved as usize];
        let hidden = self.buffers[Buffer::Hidden as usize];
        let activated = self.buffers[Buffer::Activated as usize];
        let projection = self.buffers[Buffer::Projection as usize];
        let joined = self.buffers[Buffer::Joined as usize];

        self.conv(rgb_skip, rgb_in, self.net.rgb, 0)?;
        self.conv(saved, rgb_in, self.net.first_skip, 0)?;

        let blocks = self.net.blocks;
        for (i, block) in blocks.iter().enumerate() {
            let starts_middle = i == CONFIGURATION[5] as usize;
            let ends_middle = i + 1 == (CONFIGURATION[5] + CONFIGURATION[6]) as usize;
            let input_buf = if i != 0 { state } else { rgb_in };

            let b0 = self.fused_bias(i, 0);
            if !self.conv(hidden, input_buf, block[0], b0)? {
                self.activate(
                    target,
                    hidden,
                    w_base + block[0].bias as u64,
                    &SiluLaunch {
                        area,
                        elements_i32,
                        pairs,
                        table,
                    },
                )?;
            }
            let b1 = self.fused_bias(i, 1);
            if !self.conv(activated, hidden, block[1], b1)? {
                self.activate(
                    target,
                    activated,
                    w_base + block[1].bias as u64,
                    &SiluLaunch {
                        area,
                        elements_i32,
                        pairs,
                        table,
                    },
                )?;
            }
            self.conv(projection, activated, block[2], 0)?;

            let mut out = if starts_middle { saved } else { state };
            let mut shortcut = if i != 0 { state } else { saved };
            let mut proj_buf = projection;
            let mut bias = w_base + block[2].bias as u64;
            let mut shortcut_bias = if i != 0 {
                0
            } else {
                w_base + self.net.first_skip.bias as u64
            };
            let mut middle = if ends_middle { saved } else { 0 };
            if self.fp32 {
                self.launch(
                    target,
                    KernelFn::GateFull,
                    elements_i32,
                    &mut [
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut proj_buf as *mut CUdeviceptr).cast(),
                        (&mut shortcut as *mut CUdeviceptr).cast(),
                        (&mut bias as *mut CUdeviceptr).cast(),
                        (&mut shortcut_bias as *mut CUdeviceptr).cast(),
                        (&mut middle as *mut CUdeviceptr).cast(),
                        (&mut area as *mut i32).cast(),
                        (&mut elements_i32 as *mut i32).cast(),
                    ],
                )?;
            } else {
                self.launch(
                    target,
                    KernelFn::Gate,
                    pairs,
                    &mut [
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut proj_buf as *mut CUdeviceptr).cast(),
                        (&mut shortcut as *mut CUdeviceptr).cast(),
                        (&mut bias as *mut CUdeviceptr).cast(),
                        (&mut shortcut_bias as *mut CUdeviceptr).cast(),
                        (&mut middle as *mut CUdeviceptr).cast(),
                        (&mut table as *mut CUdeviceptr).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ],
                )?;
            }
            if starts_middle {
                std::mem::swap(&mut state, &mut saved);
            }
        }

        self.conv(hidden, state, self.net.end, 0)?;

        let mut joined_ptr = joined;
        let mut rgb_skip_ptr = rgb_skip;
        let mut rgb_bias = w_base + self.net.rgb.bias as u64;
        let mut hidden_ptr = hidden;
        let mut end_bias = w_base + self.net.end.bias as u64;
        if self.fp32 {
            let mut concat_count = narrow::<usize, i32>(pixels * 64, "SMoSR concat element count")?;
            self.launch(
                target,
                KernelFn::ConcatFull,
                concat_count,
                &mut [
                    (&mut joined_ptr as *mut CUdeviceptr).cast(),
                    (&mut rgb_skip_ptr as *mut CUdeviceptr).cast(),
                    (&mut rgb_bias as *mut CUdeviceptr).cast(),
                    (&mut hidden_ptr as *mut CUdeviceptr).cast(),
                    (&mut end_bias as *mut CUdeviceptr).cast(),
                    (&mut area as *mut i32).cast(),
                    (&mut concat_count as *mut i32).cast(),
                ],
            )?;
        } else {
            let mut concat_count = narrow::<usize, i32>(pixels * 32, "SMoSR concat element count")?;
            let mut fp16_flag = i32::from(self.fp16);
            self.launch(
                target,
                KernelFn::Concat,
                concat_count,
                &mut [
                    (&mut joined_ptr as *mut CUdeviceptr).cast(),
                    (&mut rgb_skip_ptr as *mut CUdeviceptr).cast(),
                    (&mut rgb_bias as *mut CUdeviceptr).cast(),
                    (&mut hidden_ptr as *mut CUdeviceptr).cast(),
                    (&mut end_bias as *mut CUdeviceptr).cast(),
                    (&mut concat_count as *mut i32).cast(),
                    (&mut fp16_flag as *mut i32).cast(),
                ],
            )?;
        }

        self.conv(rgb_skip, joined, self.net.tail, 0)?;

        let mut out_ptr = output;
        let mut tail_bias = w_base + self.net.tail.bias as u64;
        let mut shuffle_count = narrow::<usize, i32>(
            self.shape.pixels() * 3 * (SCALE as usize) * (SCALE as usize),
            "SMoSR shuffle element count",
        )?;
        let shuffle_fn = if self.fp32 {
            KernelFn::ShuffleFull
        } else if self.fp16 {
            KernelFn::ShuffleF16
        } else {
            KernelFn::ShuffleF32
        };
        self.launch(
            target,
            shuffle_fn,
            shuffle_count,
            &mut [
                (&mut out_ptr as *mut CUdeviceptr).cast(),
                (&mut rgb_skip_ptr as *mut CUdeviceptr).cast(),
                (&mut tail_bias as *mut CUdeviceptr).cast(),
                (&mut h_in as *mut i32).cast(),
                (&mut w_in as *mut i32).cast(),
                (&mut shuffle_count as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    pub(super) fn execute(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        if let Some(exec) = &self.executable {
            let bytes = self.rgb_bytes(self.shape);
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
        cudnn_set_stream(self.cudnn_raw(), target)?;
        self.forward(input, output, target)
    }
}

/// Extents and FP16 lookup table shared by every SiLU launch of one forward pass.
#[derive(Clone, Copy)]
struct SiluLaunch {
    area: i32,
    elements_i32: i32,
    pairs: i32,
    table: CUdeviceptr,
}
