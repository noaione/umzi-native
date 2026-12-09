//! Weight packing, FP16/FP32 conversion and fused-bias addressing.

use umzi_cuda::float_to_half;
use umzi_cuda::sys::cuda::CUdeviceptr;

use super::network::{Filter, Network};
use super::{FEATURES, SmosrSession, TABLE_BYTES};
use crate::error::{InferError, Result};

impl Network {
    pub(super) fn device_weights(
        &self,
        source: &Network,
        data: &[u8],
        fp32: bool,
    ) -> Result<Vec<u8>> {
        let mut result = vec![0u8; self.bytes];
        let mut convert = |from: Filter, to: Filter| -> Result<()> {
            if fp32 {
                let taps = (to.k * to.k) as usize;
                let cout = to.cout as usize;
                let cin = to.cin as usize;
                for out in 0..cout {
                    for in_c in 0..cin {
                        for tap in 0..taps {
                            let src = (out * taps + tap) * cin + in_c;
                            let dst = (out * cin + in_c) * taps + tap;
                            let src_off = from.weight + src * 4;
                            let dst_off = to.weight + dst * 4;
                            result[dst_off..dst_off + 4]
                                .copy_from_slice(&data[src_off..src_off + 4]);
                        }
                    }
                }
            } else {
                for i in 0..to.elements() {
                    let src_off = from.weight + i * 4;
                    let value = f32::from_le_bytes(data[src_off..src_off + 4].try_into().unwrap());
                    let half = float_to_half(value);
                    if (half & 0x7fff) >= 0x7c00 {
                        return Err(InferError::InvalidArgument(
                            "SMoSR weights exceed the finite FP16 range".into(),
                        ));
                    }
                    let dst_off = to.weight + i * 2;
                    result[dst_off..dst_off + 2].copy_from_slice(&half.to_le_bytes());
                }
            }
            let bias_bytes = (to.cout as usize) * 4;
            result[to.bias..to.bias + bias_bytes]
                .copy_from_slice(&data[from.bias..from.bias + bias_bytes]);
            Ok(())
        };

        convert(source.rgb, self.rgb)?;
        convert(source.first_skip, self.first_skip)?;
        for i in 0..self.blocks.len() {
            for j in 0..self.blocks[i].len() {
                convert(source.blocks[i][j], self.blocks[i][j])?;
            }
        }
        convert(source.end, self.end)?;
        convert(source.tail, self.tail)?;
        Ok(result)
    }
}

impl SmosrSession {
    pub(super) fn fused_bias(&self, block: usize, convolution: usize) -> CUdeviceptr {
        if !self.fuse_silu {
            return 0;
        }
        let base = self.shared.weights.as_ptr();
        if !self.fp16 {
            return base + self.net.blocks[block][convolution].bias as u64;
        }
        base + (self.net.bytes + TABLE_BYTES + (block * 2 + convolution) * (FEATURES as usize) * 2)
            as u64
    }
}
