use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use sha2::{Digest as Sha2Digest, Sha256};
use umzi_common::binary::BinaryReader;
use umzi_common::model::{Dtype, IoDesc, TensorDesc};
use umzi_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
use umzi_cuda::kernels::kernel_images;
use umzi_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
use umzi_cuda::sys::cudnn::{
    CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD,
    CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_FMA_MATH, CUDNN_TENSOR_NCHW,
};
use umzi_cuda::sys::cufft::{CUFFT_C2R, CUFFT_R2C};
use umzi_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache,
    CudaRuntime, CudaStream, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, CudnnDescriptor,
    CudnnHandleGuard, CudnnLegacyConv, CufftPlan, DeviceBuffer, JsonPlanChoice, PlanCacheStatus,
    PlanKeyBuilder, PlanShape, PrimaryContext, bind_conv_variant, check_cudnn, cufft_version,
    device_used_bytes, device_vram_info, drain_failure, estimate_many_2d, float_to_half,
    launch_kernel, memcpy_d_to_d_async, memset_d8_async, require_device_memory,
    restore_cudnn_plan_json, select_fastest_cudnn_plan, set_func_max_dynamic_shared_size,
    set_func_max_shared_carveout,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::ConvDims;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const CHANNELS: usize = 48;
const BLOCKS: usize = 24;
const SCALE: i32 = 4;
const HIDDEN: usize = 128;
const FOURIER: usize = 30;
const BAND: usize = 6;
const THREADS: i32 = 256;
const RGB_LANES: usize = 8;
const FREQ_LANES: usize = 64;
const EXPAND_SHARED_BYTES: usize = (2 * 324 * 16 + 2 * 3 * 64 * 16) * 2;
const PROJECT_SHARED_BYTES: usize = (2 * 324 * 16 + 2 * 3 * 48 * 16) * 2;
const DEFAULT_WORKSPACE_MIB: u64 = 512;
const MAX_WORKSPACE_MIB: u64 = 4096;
const PLAN_SCHEMA: u32 = 6;
const SAVED_PLAN_MARKER: u32 = 0x4742;
const CONFIGURATION: [u32; 7] = [
    3,
    3,
    SCALE as u32,
    CHANNELS as u32,
    BLOCKS as u32,
    HIDDEN as u32,
    FOURIER as u32,
];

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Gfisrv2Shape {
    n: i32,
    h: i32,
    w: i32,
}

impl Gfisrv2Shape {
    const fn pixels(self) -> usize {
        (self.h as usize) * (self.w as usize)
    }

    const fn rgb_bytes(self, elem_bytes: usize) -> u64 {
        (self.n as u64) * (self.pixels() as u64) * 3 * (elem_bytes as u64)
    }

    const fn nchw(self) -> Shape {
        Shape::nchw(self.n as u32, 3, self.h as u32, self.w as u32)
    }
}

fn checked_shape(shape: Shape) -> Result<Gfisrv2Shape> {
    let d = shape.dimensions;
    let n = d[0];
    let h = d[2];
    let w = d[3];
    if shape.rank != 4
        || d[1] != 3
        || n == 0
        || h == 0
        || w == 0
        || n > 4096
        || h > 65536
        || w > 65536
    {
        return Err(InferError::InvalidArgument(
            "GFISRv2 expects positive RGB NCHW dimensions within the native indexing limits".into(),
        ));
    }
    let total = u64::from(n) * u64::from(h) * u64::from(w) * 2 * (HIDDEN as u64);
    if total > (i32::MAX as u64) - (THREADS as u64) {
        return Err(InferError::InvalidArgument(
            "Requested GFISRv2 shape exceeds native tensor indexing limits".into(),
        ));
    }
    Ok(Gfisrv2Shape {
        n: n as i32,
        h: h as i32,
        w: w as i32,
    })
}

#[derive(Clone, Copy, Default)]
struct Norm {
    scale: usize,
    offset: usize,
}

#[derive(Clone, Copy, Default)]
struct Filter {
    weight: usize,
    bias: usize,
}

#[derive(Clone, Copy, Default)]
struct Fourier {
    pre: Norm,
    position: Filter,
    project: Filter,
    post: Norm,
}

#[derive(Clone, Copy, Default)]
struct Block {
    norm: Norm,
    expand: Filter,
    fft: Fourier,
    bands: [Filter; 3],
    project: Filter,
    gamma: usize,
}

#[derive(Clone)]
struct Network {
    bytes: usize,
    first: Filter,
    tail_expand: Filter,
    tail_project: Filter,
    last: Filter,
    body: [Block; BLOCKS],
}

impl Network {
    fn take(bytes: &mut usize, count: usize) -> usize {
        let offset = (*bytes + 255) & !255;
        *bytes = offset + count * 4;
        offset
    }

    fn norm(bytes: &mut usize, c: usize) -> Norm {
        Norm {
            scale: Self::take(bytes, c),
            offset: Self::take(bytes, c),
        }
    }

    fn conv(bytes: &mut usize, cin: usize, cout: usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take(bytes, cin * cout * taps),
            bias: Self::take(bytes, cout),
        }
    }

    fn host() -> Self {
        let mut bytes = 0usize;
        let first = Self::conv(&mut bytes, 3, CHANNELS, 9);
        let mut body = [Block::default(); BLOCKS];
        for block in &mut body {
            block.norm = Self::norm(&mut bytes, CHANNELS);
            block.expand = Self::conv(&mut bytes, CHANNELS, 2 * HIDDEN, 9);
            block.fft = Fourier {
                pre: Self::norm(&mut bytes, 2 * FOURIER),
                position: Self::conv(&mut bytes, 1, 2 * FOURIER, 9),
                project: Self::conv(&mut bytes, 2 * FOURIER, 2 * FOURIER, 1),
                post: Self::norm(&mut bytes, FOURIER),
            };
            block.bands = [
                Self::conv(&mut bytes, 1, BAND, 9),
                Self::conv(&mut bytes, 1, BAND, 11),
                Self::conv(&mut bytes, 1, BAND, 11),
            ];
            block.project = Self::conv(&mut bytes, HIDDEN, CHANNELS, 9);
            block.gamma = Self::take(&mut bytes, CHANNELS);
        }
        let tail_expand = Self::conv(&mut bytes, CHANNELS, 2 * CHANNELS, 9);
        let tail_project = Self::conv(&mut bytes, 2 * CHANNELS, CHANNELS, 9);
        let last = Self::conv(
            &mut bytes,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
            9,
        );
        Self {
            bytes,
            first,
            tail_expand,
            tail_project,
            last,
            body,
        }
    }

    fn take_bytes(bytes: &mut usize, count: usize) -> usize {
        let offset = (*bytes + 255) & !255;
        *bytes = offset + count;
        offset
    }

    fn dev_norm(bytes: &mut usize, c: usize) -> Norm {
        Norm {
            scale: Self::take_bytes(bytes, c * 4),
            offset: Self::take_bytes(bytes, c * 4),
        }
    }

    fn dense_half(bytes: &mut usize, cin: usize, cout: usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take_bytes(bytes, cin * cout * taps * 2),
            bias: Self::take_bytes(bytes, cout * 4),
        }
    }

    fn dense_float(bytes: &mut usize, cin: usize, cout: usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take_bytes(bytes, cin * cout * taps * 4),
            bias: Self::take_bytes(bytes, cout * 4),
        }
    }

    fn device(spectral_half: bool) -> Self {
        let mut bytes = 0usize;
        let first = Self::dense_half(&mut bytes, RGB_LANES, CHANNELS, 9);
        let mut body = [Block::default(); BLOCKS];
        for block in &mut body {
            block.norm = Self::dev_norm(&mut bytes, CHANNELS);
            block.expand = Self::dense_half(&mut bytes, CHANNELS, 2 * HIDDEN, 9);
            block.fft = Fourier {
                pre: Self::dev_norm(&mut bytes, 2 * FOURIER),
                position: Filter {
                    weight: Self::take_bytes(&mut bytes, 2 * FOURIER * 9 * 4),
                    bias: Self::take_bytes(&mut bytes, 2 * FOURIER * 4),
                },
                project: if spectral_half {
                    Self::dense_half(&mut bytes, FREQ_LANES, FREQ_LANES, 1)
                } else {
                    Self::dense_float(&mut bytes, FREQ_LANES, FREQ_LANES, 1)
                },
                post: Self::dev_norm(&mut bytes, FOURIER),
            };
            block.bands = [
                Filter {
                    weight: Self::take_bytes(&mut bytes, BAND * 9 * 4),
                    bias: Self::take_bytes(&mut bytes, BAND * 4),
                },
                Filter {
                    weight: Self::take_bytes(&mut bytes, BAND * 11 * 4),
                    bias: Self::take_bytes(&mut bytes, BAND * 4),
                },
                Filter {
                    weight: Self::take_bytes(&mut bytes, BAND * 11 * 4),
                    bias: Self::take_bytes(&mut bytes, BAND * 4),
                },
            ];
            block.project = Self::dense_half(&mut bytes, HIDDEN, CHANNELS, 9);
            block.gamma = Self::take_bytes(&mut bytes, CHANNELS * 4);
        }
        let tail_expand = Self::dense_half(&mut bytes, CHANNELS, 2 * CHANNELS, 9);
        let tail_project = Self::dense_half(&mut bytes, 2 * CHANNELS, CHANNELS, 9);
        let last = Self::dense_half(
            &mut bytes,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
            9,
        );
        Self {
            bytes,
            first,
            tail_expand,
            tail_project,
            last,
            body,
        }
    }
}

fn block_canon(block_index: usize) -> [usize; HIDDEN] {
    let mut map = [0usize; HIDDEN];
    for (k, slot) in map.iter_mut().take(HIDDEN - CHANNELS).enumerate() {
        *slot = k;
    }
    let mut offset = 0usize;
    for slot in 0..4 {
        let kind = (slot + block_index) % 4;
        if kind == 0 {
            for c in 0..FOURIER {
                map[80 + offset + c] = 80 + c;
            }
            offset += FOURIER;
        } else {
            let base = 80 + FOURIER + (kind - 1) * BAND;
            for c in 0..BAND {
                map[80 + offset + c] = base + c;
            }
            offset += BAND;
        }
    }
    map
}

fn read_f32(slice: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes(slice[off..off + 4].try_into().unwrap())
}

fn write_f32(slice: &mut [u8], idx: usize, val: f32) {
    let off = idx * 4;
    slice[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u16(slice: &mut [u8], idx: usize, val: u16) {
    let off = idx * 2;
    slice[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn pack_oihw_to_krsc_half<FOut, FIn>(
    dst_w: &mut [u8],
    dst_b: &mut [u8],
    src: &[u8],
    pack: &KrscPack,
    out_slot: FOut,
    in_slot: FIn,
) where
    FOut: Fn(usize) -> usize,
    FIn: Fn(usize) -> usize,
{
    let KrscPack {
        from,
        cin,
        cout,
        to_cin,
        taps,
    } = *pack;

    let src_w = &src[from.weight..];
    let src_b = &src[from.bias..];
    for o in 0..cout {
        let target_o = out_slot(o);
        write_f32(dst_b, target_o, read_f32(src_b, o));
        for i in 0..cin {
            let target_i = in_slot(i);
            for tap in 0..taps {
                let w = read_f32(src_w, (o * cin + i) * taps + tap);
                write_u16(
                    dst_w,
                    (target_o * taps + tap) * to_cin + target_i,
                    float_to_half(w),
                );
            }
        }
    }
}

fn pack_oihw_to_krsc_float(dst_w: &mut [u8], dst_b: &mut [u8], src: &[u8], pack: &KrscPack) {
    let KrscPack {
        from,
        cin,
        cout,
        to_cin,
        taps,
    } = *pack;

    let src_w = &src[from.weight..];
    let src_b = &src[from.bias..];
    for o in 0..cout {
        write_f32(dst_b, o, read_f32(src_b, o));
        for i in 0..cin {
            for tap in 0..taps {
                let w = read_f32(src_w, (o * cin + i) * taps + tap);
                write_f32(dst_w, (o * taps + tap) * to_cin + i, w);
            }
        }
    }
}

fn pack_swizzle16_expand(dst: &mut [u8], logical: &[u8]) {
    let ntile = 64usize;
    let mut stage = 0usize;
    for pass in 0..4 {
        for ks in 0..3 {
            for dy in 0..3 {
                let stage_base = stage * (3 * ntile * 16);
                for dx in 0..3 {
                    let tap = dy * 3 + dx;
                    let tap_base = stage_base + dx * (ntile * 16);
                    for row in 0..ntile {
                        let ch = pass * ntile + row;
                        let mask = (row >> 2) & 1;
                        for chunk in 0..2 {
                            let d = (tap_base + (row * 2 + (chunk ^ mask)) * 8) * 2;
                            let s = ((ch * 9 + tap) * CHANNELS + ks * 16 + chunk * 8) * 2;
                            dst[d..d + 16].copy_from_slice(&logical[s..s + 16]);
                        }
                    }
                }
                stage += 1;
            }
        }
    }
}

fn pack_swizzle16_project(dst: &mut [u8], logical: &[u8]) {
    let mut stage = 0usize;
    for ks in 0..(HIDDEN / 16) {
        for dy in 0..3 {
            let stage_base = stage * (3 * CHANNELS * 16);
            for dx in 0..3 {
                let tap = dy * 3 + dx;
                let tap_base = stage_base + dx * (CHANNELS * 16);
                for row in 0..CHANNELS {
                    let mask = (row >> 2) & 1;
                    for chunk in 0..2 {
                        let d = (tap_base + (row * 2 + (chunk ^ mask)) * 8) * 2;
                        let s = ((row * 9 + tap) * HIDDEN + ks * 16 + chunk * 8) * 2;
                        dst[d..d + 16].copy_from_slice(&logical[s..s + 16]);
                    }
                }
            }
            stage += 1;
        }
    }
}

fn pack_swizzle16_spectral_f16(dst: &mut [u8], logical: &[u8]) {
    for ks in 0..4 {
        let slice_base = ks * (FREQ_LANES * 16);
        for row in 0..FREQ_LANES {
            let mask = (row >> 2) & 1;
            for chunk in 0..2 {
                let d = (slice_base + (row * 2 + (chunk ^ mask)) * 8) * 2;
                let s = (row * FREQ_LANES + ks * 16 + chunk * 8) * 2;
                dst[d..d + 16].copy_from_slice(&logical[s..s + 16]);
            }
        }
    }
}

fn build_device_weights(
    from: &Network,
    to: &Network,
    src: &[u8],
    spectral_half: bool,
    fused_conv: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; to.bytes];
    let id = |c: usize| c;

    let pack_filter_half =
        |out: &mut [u8], to_f: Filter, from_f: Filter, cin: usize, cout: usize, to_cin: usize| {
            assert!(to_f.bias >= to_f.weight + to_cin * cout * 9 * 2);
            let (w_slice, b_slice) = out.split_at_mut(to_f.bias);
            pack_oihw_to_krsc_half(
                &mut w_slice[to_f.weight..],
                b_slice,
                src,
                &KrscPack {
                    from: from_f,
                    cin,
                    cout,
                    to_cin,
                    taps: 9,
                },
                id,
                id,
            );
        };

    pack_filter_half(&mut out, to.first, from.first, 3, CHANNELS, RGB_LANES);

    for i in 0..BLOCKS {
        let s = &from.body[i];
        let d = &to.body[i];
        let canon = block_canon(i);
        out[d.norm.scale..d.norm.scale + CHANNELS * 4]
            .copy_from_slice(&src[s.norm.scale..s.norm.scale + CHANNELS * 4]);
        out[d.norm.offset..d.norm.offset + CHANNELS * 4]
            .copy_from_slice(&src[s.norm.offset..s.norm.offset + CHANNELS * 4]);

        if fused_conv {
            let mut logical = vec![0u8; 2 * HIDDEN * 9 * CHANNELS * 2];
            pack_oihw_to_krsc_half(
                &mut logical,
                &mut out[d.expand.bias..],
                src,
                &KrscPack {
                    from: s.expand,
                    cin: CHANNELS,
                    cout: 2 * HIDDEN,
                    to_cin: CHANNELS,
                    taps: 9,
                },
                |o| {
                    let is_value = o >= HIDDEN;
                    let k = if is_value { o - HIDDEN } else { o };
                    let c = canon[k];
                    8 * (c / 4) + if is_value { 4 } else { 0 } + (c % 4)
                },
                id,
            );
            pack_swizzle16_expand(&mut out[d.expand.weight..], &logical);
        } else {
            let (w_slice, b_slice) = out.split_at_mut(d.expand.bias);
            pack_oihw_to_krsc_half(
                &mut w_slice[d.expand.weight..],
                b_slice,
                src,
                &KrscPack {
                    from: s.expand,
                    cin: CHANNELS,
                    cout: 2 * HIDDEN,
                    to_cin: CHANNELS,
                    taps: 9,
                },
                |o| {
                    let is_value = o >= HIDDEN;
                    let k = if is_value { o - HIDDEN } else { o };
                    let c = canon[k];
                    if c < 80 {
                        8 * (c / 4) + if is_value { 4 } else { 0 } + (c % 4)
                    } else {
                        (if is_value { 208 } else { 160 }) + (c - 80)
                    }
                },
                id,
            );
        }

        out[d.fft.pre.scale..d.fft.pre.scale + 2 * FOURIER * 4]
            .copy_from_slice(&src[s.fft.pre.scale..s.fft.pre.scale + 2 * FOURIER * 4]);
        out[d.fft.pre.offset..d.fft.pre.offset + 2 * FOURIER * 4]
            .copy_from_slice(&src[s.fft.pre.offset..s.fft.pre.offset + 2 * FOURIER * 4]);
        out[d.fft.position.weight..d.fft.position.weight + 2 * FOURIER * 9 * 4].copy_from_slice(
            &src[s.fft.position.weight..s.fft.position.weight + 2 * FOURIER * 9 * 4],
        );
        out[d.fft.position.bias..d.fft.position.bias + 2 * FOURIER * 4]
            .copy_from_slice(&src[s.fft.position.bias..s.fft.position.bias + 2 * FOURIER * 4]);

        if spectral_half {
            let mut logical = vec![0u8; FREQ_LANES * FREQ_LANES * 2];
            pack_oihw_to_krsc_half(
                &mut logical,
                &mut out[d.fft.project.bias..],
                src,
                &KrscPack {
                    from: s.fft.project,
                    cin: 2 * FOURIER,
                    cout: 2 * FOURIER,
                    to_cin: FREQ_LANES,
                    taps: 1,
                },
                id,
                id,
            );
            pack_swizzle16_spectral_f16(&mut out[d.fft.project.weight..], &logical);
        } else {
            let (w_slice, b_slice) = out.split_at_mut(d.fft.project.bias);
            pack_oihw_to_krsc_float(
                &mut w_slice[d.fft.project.weight..],
                b_slice,
                src,
                &KrscPack {
                    from: s.fft.project,
                    cin: 2 * FOURIER,
                    cout: 2 * FOURIER,
                    to_cin: FREQ_LANES,
                    taps: 1,
                },
            );
        }

        out[d.fft.post.scale..d.fft.post.scale + FOURIER * 4]
            .copy_from_slice(&src[s.fft.post.scale..s.fft.post.scale + FOURIER * 4]);
        out[d.fft.post.offset..d.fft.post.offset + FOURIER * 4]
            .copy_from_slice(&src[s.fft.post.offset..s.fft.post.offset + FOURIER * 4]);

        for b in 0..3 {
            let taps = if b == 0 { 9 } else { 11 };
            out[d.bands[b].weight..d.bands[b].weight + BAND * taps * 4]
                .copy_from_slice(&src[s.bands[b].weight..s.bands[b].weight + BAND * taps * 4]);
            out[d.bands[b].bias..d.bands[b].bias + BAND * 4]
                .copy_from_slice(&src[s.bands[b].bias..s.bands[b].bias + BAND * 4]);
        }

        if fused_conv {
            let mut logical = vec![0u8; CHANNELS * 9 * HIDDEN * 2];
            pack_oihw_to_krsc_half(
                &mut logical,
                &mut out[d.project.bias..],
                src,
                &KrscPack {
                    from: s.project,
                    cin: HIDDEN,
                    cout: CHANNELS,
                    to_cin: HIDDEN,
                    taps: 9,
                },
                id,
                |k| canon[k],
            );
            pack_swizzle16_project(&mut out[d.project.weight..], &logical);
        } else {
            let (w_slice, b_slice) = out.split_at_mut(d.project.bias);
            pack_oihw_to_krsc_half(
                &mut w_slice[d.project.weight..],
                b_slice,
                src,
                &KrscPack {
                    from: s.project,
                    cin: HIDDEN,
                    cout: CHANNELS,
                    to_cin: HIDDEN,
                    taps: 9,
                },
                id,
                |k| canon[k],
            );
        }
        out[d.gamma..d.gamma + CHANNELS * 4].copy_from_slice(&src[s.gamma..s.gamma + CHANNELS * 4]);
    }

    pack_filter_half(
        &mut out,
        to.tail_expand,
        from.tail_expand,
        CHANNELS,
        2 * CHANNELS,
        CHANNELS,
    );
    pack_filter_half(
        &mut out,
        to.tail_project,
        from.tail_project,
        2 * CHANNELS,
        CHANNELS,
        2 * CHANNELS,
    );
    pack_filter_half(
        &mut out,
        to.last,
        from.last,
        CHANNELS,
        3 * (SCALE as usize) * (SCALE as usize),
        CHANNELS,
    );
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KernelFn {
    Rms = 0,
    Depthwise = 1,
    CopyChannels = 2,
    Pack = 3,
    Unpack = 4,
    ScaleFft = 5,
    Bias = 6,
    Gate = 7,
    Residual = 8,
    Silu = 9,
    Add = 10,
    Shuffle = 11,
    PackRgbF16 = 12,
    PackRgbF32 = 13,
    InputBiasRmsF16 = 14,
    InputBiasRmsMixed = 15,
    ResidualRmsF16 = 16,
    ResidualF16 = 17,
    ResidualRmsMixed = 18,
    ResidualToHalfMixed = 19,
    GatePlainNhwc = 20,
    ExtractFourierNhwc = 21,
    BranchDwGateNhwc = 22,
    PackRmsFftF16 = 23,
    PackRmsFftF32 = 24,
    SpectralDwResF16 = 25,
    SpectralDwResF32 = 26,
    ScalePostRmsGateNhwc = 27,
    BiasSilu96 = 28,
    TailAddF16 = 29,
    TailAddMixed = 30,
    BiasShuffleRgbF16 = 31,
    BiasShuffleRgbF32 = 32,
    FillNoiseF16 = 33,
    ExpandGateF16 = 35,
    ExpandGateF32 = 36,
    BranchDwGateCompact = 37,
    ScalePostRmsGateCompact = 38,
    ProjectResNormF16 = 39,
    ProjectResF16 = 40,
    ProjectResNormF16Acc32 = 41,
    ProjectResF16Acc32 = 42,
    ProjectResNormF32 = 43,
    ProjectResToHalfF32 = 44,
    SpectralProjGeluUnpackF16 = 45,
    SpectralProjGeluUnpackF32 = 46,
}

const KERNEL_NAMES: [&str; 47] = [
    "rms_norm",
    "depthwise",
    "copy_channels",
    "pack_fft",
    "unpack_fft",
    "scale_fft",
    "add_bias",
    "gate",
    "residual",
    "apply_silu",
    "add_features",
    "shuffle_rgb",
    "pack_rgb_nhwc_f16",
    "pack_rgb_nhwc_f32",
    "input_bias_rms_nhwc_f16",
    "input_bias_rms_nhwc_mixed",
    "residual_rms_nhwc_f16",
    "residual_nhwc_f16",
    "residual_rms_nhwc_mixed",
    "residual_to_half_nhwc_mixed",
    "gate_plain_nhwc",
    "extract_fourier_nhwc",
    "branch_dw_gate_nhwc",
    "pack_rms_fft_nhwc_f16",
    "pack_rms_fft_nhwc_f32",
    "spectral_dw_res_nhwc_f16",
    "spectral_dw_res_nhwc_f32",
    "scale_post_rms_gate_nhwc",
    "bias_silu_nhwc_96",
    "tail_add_nhwc_f16",
    "tail_add_nhwc_mixed",
    "bias_shuffle_rgb_nhwc_f16",
    "bias_shuffle_rgb_nhwc_f32",
    "fill_noise_f16",
    "fill_noise_f32",
    "expand_gate_f16",
    "expand_gate_f32",
    "branch_dw_gate_compact",
    "scale_post_rms_gate_compact",
    "project_res_norm_f16",
    "project_res_f16",
    "project_res_norm_f16_acc32",
    "project_res_f16_acc32",
    "project_res_norm_f32",
    "project_res_to_half_f32",
    "spectral_proj_gelu_unpack_f16",
    "spectral_proj_gelu_unpack_f32",
];

#[derive(Default)]
struct ActivationLayout {
    initial: usize,
    state: usize,
    norm: usize,
    projected: usize,
    gated: usize,
    spectrum: usize,
    freq_a: usize,
    freq_b: usize,
    fft_buf: usize,
    freq_stride: usize,
}

impl ActivationLayout {
    const fn total(&self) -> usize {
        self.initial
            + self.state
            + self.norm
            + self.projected
            + self.gated
            + self.spectrum
            + self.freq_a
            + self.freq_b
            + self.fft_buf
    }
}

struct SharedWeightBuffer {
    _buf: DeviceBuffer,
}

unsafe impl Send for SharedWeightBuffer {}
unsafe impl Sync for SharedWeightBuffer {}

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    functions: [CUfunction; 47],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

unsafe impl Send for SharedResources {}
unsafe impl Sync for SharedResources {}

struct FftPair {
    r2c_plan: CufftPlan,
    _r2c_ws: DeviceBuffer,
    r2c_bytes: usize,
    c2r_plan: CufftPlan,
    _c2r_ws: DeviceBuffer,
    c2r_bytes: usize,
}

pub struct Gfisrv2Session {
    shared: Arc<SharedResources>,
    unfused_weights: Option<Arc<SharedWeightBuffer>>,
    weights: CUdeviceptr,
    weight_bytes: usize,
    cudnn_owned: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    timing: [CudaEvent; 2],
    fft_version: i32,
    fft: Option<FftPair>,
    model: Network,
    dev_model: Network,
    model_path: Option<PathBuf>,
    model_digest: Digest,
    precision: Precision,
    unexact_erf: bool,
    fused_conv: bool,
    fp32_accum: bool,
    fp32_project_accum: bool,
    graph: bool,
    pending: bool,
    workspace_limit: u64,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    cudnn_scratch: DeviceBuffer,
    initial: DeviceBuffer,
    state: DeviceBuffer,
    norm: DeviceBuffer,
    projected: DeviceBuffer,
    gated: DeviceBuffer,
    fft_buf: DeviceBuffer,
    spectrum: DeviceBuffer,
    freq_a_buf: DeviceBuffer,
    freq_b_buf: DeviceBuffer,
    freq_a_ptr: CUdeviceptr,
    freq_b_ptr: CUdeviceptr,
    shape: Gfisrv2Shape,
    bins: i32,
    fft_scale: f32,
    activation_bytes: usize,
    cudnn_workspace: usize,
    peak_workspace_bytes: usize,
    timed_plans: i32,
    setup_ms: [f64; 4],
    device_used: [u64; 4],
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    plan_key: Digest,
    cache_environment_error: String,
    plan_cache: CudaPlanCache,
    warnings: Vec<String>,
    legacy_plans: BTreeMap<[i32; 5], CudnnLegacyConv>,
    backend_plans: BTreeMap<PlanShape, CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 4], CudnnDescriptor>,
}

impl Gfisrv2Session {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported GFISRv2 model payload version".into(),
            ));
        }
        let mut reader = BinaryReader::new(package.section(1));
        for &expected in &CONFIGURATION {
            if reader.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported GFISRv2 model architecture".into(),
                ));
            }
        }
        if reader.remaining_len() != 0 || package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument(
                "Invalid GFISRv2 metadata".into(),
            ));
        }
        let model = Network::host();
        let data = package.section(3);
        if !package.section(2).is_empty() || data.len() != model.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid GFISRv2 weight layout".into(),
            ));
        }

        let mut unexact_erf = false;
        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        let mut fused_conv = true;
        let mut fp32_accum = false;
        let mut fp32_project_accum = false;
        let mut seen_erf = false;
        let mut seen_ws = false;
        let mut seen_fused = false;
        let mut seen_fp32_acc = false;
        let mut seen_proj_acc = false;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "unexact_erf" => {
                    if seen_erf {
                        return Err(InferError::InvalidArgument(
                            "Duplicate GFISRv2 option: unexact_erf".into(),
                        ));
                    }
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "GFISRv2 unexact_erf must be 0 or 1".into(),
                        ));
                    }
                    unexact_erf = value == 1;
                    seen_erf = true;
                }
                "workspace_mib" => {
                    if seen_ws {
                        return Err(InferError::InvalidArgument(
                            "Duplicate GFISRv2 option: workspace_mib".into(),
                        ));
                    }
                    if value < 0 || (value as u64) > MAX_WORKSPACE_MIB {
                        return Err(InferError::InvalidArgument(
                            "GFISRv2 workspace_mib must be between 0 and 4096".into(),
                        ));
                    }
                    workspace_limit = (value as u64) << 20;
                    seen_ws = true;
                }
                "fused_conv" => {
                    if seen_fused {
                        return Err(InferError::InvalidArgument(
                            "Duplicate GFISRv2 option: fused_conv".into(),
                        ));
                    }
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "GFISRv2 fused_conv must be 0 or 1".into(),
                        ));
                    }
                    fused_conv = value == 1;
                    seen_fused = true;
                }
                "fp32_accum" => {
                    if seen_fp32_acc {
                        return Err(InferError::InvalidArgument(
                            "Duplicate GFISRv2 option: fp32_accum".into(),
                        ));
                    }
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "GFISRv2 fp32_accum must be 0 or 1".into(),
                        ));
                    }
                    fp32_accum = value == 1;
                    seen_fp32_acc = true;
                }
                "fp32_project_accum" => {
                    if seen_proj_acc {
                        return Err(InferError::InvalidArgument(
                            "Duplicate GFISRv2 option: fp32_project_accum".into(),
                        ));
                    }
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "GFISRv2 fp32_project_accum must be 0 or 1".into(),
                        ));
                    }
                    fp32_project_accum = value == 1;
                    seen_proj_acc = true;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown GFISRv2 option: {name}"
                    )));
                }
            }
        }

        let precision = options.precision;
        let half_io = precision == Precision::Fp16;
        let reduced = precision != Precision::Fp32;
        let dev_model = Network::device(half_io);
        let fft_version = cufft_version()?;

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::GFISRv2);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 47];
        for (i, base_name) in KERNEL_NAMES.iter().enumerate() {
            let name = if unexact_erf && i == KernelFn::Unpack as usize {
                "unpack_fft_unexact"
            } else if unexact_erf && i == KernelFn::SpectralProjGeluUnpackF16 as usize {
                "spectral_proj_gelu_unpack_f16_unexact"
            } else if unexact_erf && i == KernelFn::SpectralProjGeluUnpackF32 as usize {
                "spectral_proj_gelu_unpack_f32_unexact"
            } else {
                base_name
            };
            functions[i] = module.function(name)?;
        }

        for (kernel, shared_bytes) in [
            (KernelFn::ExpandGateF16, EXPAND_SHARED_BYTES),
            (KernelFn::ExpandGateF32, EXPAND_SHARED_BYTES),
            (KernelFn::ProjectResNormF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResNormF16Acc32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResF16Acc32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResNormF32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectResToHalfF32, PROJECT_SHARED_BYTES),
        ] {
            set_func_max_dynamic_shared_size(functions[kernel as usize], shared_bytes)?;
            set_func_max_shared_carveout(functions[kernel as usize])?;
        }
        set_func_max_shared_carveout(functions[KernelFn::SpectralDwResF16 as usize])?;

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;

        let (dev_weights, weight_bytes) = if !reduced {
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                data.len(),
                "GFISRv2 FP32 weights",
            )?;
            buf.upload(data)?;
            let len = data.len();
            (buf, len)
        } else {
            let packed = build_device_weights(&model, &dev_model, data, half_io, fused_conv);
            let len = packed.len();
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                len,
                "GFISRv2 device weights",
            )?;
            buf.upload(&packed)?;
            (buf, len)
        };
        let weights_ptr = dev_weights.as_ptr();

        let (cache_environment, cache_environment_error) = if reduced
            && let Some(dir) = &options.cache_dir
            && !dir.as_os_str().is_empty()
        {
            let precision_id: u32 = match precision {
                Precision::Mixed => 0,
                Precision::Fp16 => 1,
                Precision::Fp32 => 2,
            };
            match PlanKeyBuilder::new(
                ModelFamily::GFISRv2.id(),
                PLAN_SCHEMA,
                &package.digest,
                image,
                primary.device,
            ) {
                Ok(key) => (
                    key.u32(precision_id)
                        .u64(workspace_limit)
                        .flag(unexact_erf)
                        .flag(fused_conv)
                        .flag(fp32_accum)
                        .flag(fp32_project_accum)
                        .finish(),
                    String::new(),
                ),
                Err(e) => ([0u8; 32], e.to_string()),
            }
        } else {
            ([0u8; 32], String::new())
        };

        let ctx = primary.context;
        let shared = Arc::new(SharedResources {
            primary,
            _module: module,
            functions,
            _weights: dev_weights,
            cudnn_shared: Some(cudnn_shared),
        });

        Ok(Self {
            shared,
            unfused_weights: None,
            weights: weights_ptr,
            weight_bytes,
            cudnn_owned: None,
            stream,
            complete,
            timing,
            fft_version,
            fft: None,
            model,
            dev_model,
            model_path: package.path.clone(),
            model_digest: package.digest,
            precision,
            unexact_erf,
            fused_conv,
            fp32_accum,
            fp32_project_accum,
            graph: options.enable_cuda_graph,
            pending: false,
            workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            cudnn_scratch: DeviceBuffer::empty(ctx),
            initial: DeviceBuffer::empty(ctx),
            state: DeviceBuffer::empty(ctx),
            norm: DeviceBuffer::empty(ctx),
            projected: DeviceBuffer::empty(ctx),
            gated: DeviceBuffer::empty(ctx),
            fft_buf: DeviceBuffer::empty(ctx),
            spectrum: DeviceBuffer::empty(ctx),
            freq_a_buf: DeviceBuffer::empty(ctx),
            freq_b_buf: DeviceBuffer::empty(ctx),
            freq_a_ptr: 0,
            freq_b_ptr: 0,
            shape: Gfisrv2Shape::default(),
            bins: 0,
            fft_scale: 0.0,
            activation_bytes: 0,
            cudnn_workspace: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: if reduced {
                options
                    .cache_dir
                    .clone()
                    .filter(|p| !p.as_os_str().is_empty())
            } else {
                None
            },
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::GFISRv2.id(), PLAN_SCHEMA, true),
            warnings: Vec::new(),
            legacy_plans: BTreeMap::new(),
            backend_plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    const fn half_io(&self) -> bool {
        matches!(self.precision, Precision::Fp16)
    }

    const fn mixed(&self) -> bool {
        matches!(self.precision, Precision::Mixed)
    }

    const fn reduced(&self) -> bool {
        !matches!(self.precision, Precision::Fp32)
    }

    const fn element_bytes(half: bool) -> usize {
        if half { 2 } else { 4 }
    }

    const fn dev_ptr(&self, offset: usize) -> CUdeviceptr {
        self.weights + (offset as u64)
    }

    fn cudnn_raw(&self) -> umzi_cuda::sys::cudnn::CudnnHandle {
        self.cudnn_owned
            .as_ref()
            .or(self.shared.cudnn_shared.as_ref())
            .expect("cuDNN handle initialized")
            .raw()
    }

    fn bind_stream(&self, target: CUstream) -> Result<()> {
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.set_stream)(self.cudnn_raw(), target) },
            "cudnnSetStream",
        )?;
        if let Some(fft) = &self.fft {
            fft.r2c_plan.set_stream(target)?;
            fft.c2r_plan.set_stream(target)?;
        }
        Ok(())
    }

    fn wait(&mut self) -> Result<()> {
        if self.pending {
            self.complete.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }

    fn release_shape(&mut self) {
        self.executable = None;
        self.fft = None;
        self.variants.clear();
        self.backend_plans.clear();
        self.legacy_plans.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::GFISRv2.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.cudnn_scratch = DeviceBuffer::empty(ctx);
        self.initial = DeviceBuffer::empty(ctx);
        self.state = DeviceBuffer::empty(ctx);
        self.norm = DeviceBuffer::empty(ctx);
        self.projected = DeviceBuffer::empty(ctx);
        self.gated = DeviceBuffer::empty(ctx);
        self.fft_buf = DeviceBuffer::empty(ctx);
        self.spectrum = DeviceBuffer::empty(ctx);
        self.freq_a_buf = DeviceBuffer::empty(ctx);
        self.freq_b_buf = DeviceBuffer::empty(ctx);
        self.freq_a_ptr = 0;
        self.freq_b_ptr = 0;
        self.shape = Gfisrv2Shape::default();
        self.bins = 0;
        self.fft_scale = 0.0;
        self.activation_bytes = 0;
        self.cudnn_workspace = 0;
        self.peak_workspace_bytes = 0;
        self.timed_plans = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
    }

    fn activation_layout(&self, s: Gfisrv2Shape) -> ActivationLayout {
        let pixels = (s.n as usize) * s.pixels();
        let b = (s.h as usize) * ((s.w as usize) / 2 + 1);
        let mut layout = ActivationLayout::default();
        if !self.reduced() {
            let frequency_bytes = (s.n as usize) * b * 2 * FOURIER * 4;
            layout.initial = pixels * CHANNELS * 4;
            layout.state = pixels * CHANNELS * 4;
            layout.norm = pixels * CHANNELS * 4;
            layout.projected = pixels * 2 * HIDDEN * 4;
            layout.gated = pixels * HIDDEN * 4;
            layout.spectrum = frequency_bytes;
            layout.freq_a = frequency_bytes;
            layout.freq_b = frequency_bytes;
        } else {
            let state_elem = Self::element_bytes(self.half_io());
            let proj_ch = if self.fused_conv {
                2 * CHANNELS
            } else {
                2 * HIDDEN
            };
            let fft_bytes = pixels * FOURIER * 4;
            let freq_elem = Self::element_bytes(self.half_io());
            let freq_bytes = (s.n as usize) * b * FREQ_LANES * freq_elem;
            layout.freq_stride = (freq_bytes + 255) & !255;
            layout.initial = pixels * CHANNELS * state_elem;
            layout.state = pixels * CHANNELS * state_elem;
            layout.norm = pixels * CHANNELS * 2;
            layout.projected = pixels * proj_ch * 2;
            layout.gated = pixels * HIDDEN * 2;
            layout.spectrum = (s.n as usize) * b * 2 * FOURIER * 4;
            layout.fft_buf = fft_bytes.max(layout.freq_stride + freq_bytes);
        }
        layout
    }

    fn load_plan_cache(&mut self) {
        if !self.cache_environment_error.is_empty() {
            self.plan_cache
                .unavailable(self.cache_environment_error.clone());
            return;
        }
        let Some(dir) = &self.cache_dir else {
            return;
        };
        let mut hasher = Sha256::new();
        hasher.update(self.cache_environment);
        hasher.update(self.shape.n.to_le_bytes());
        hasher.update(self.shape.h.to_le_bytes());
        hasher.update(self.shape.w.to_le_bytes());
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "gfisrv2", &self.plan_key);
    }

    fn make_legacy_conv(
        &mut self,
        h: i32,
        w: i32,
        cin: usize,
        cout: usize,
        k: usize,
    ) -> Result<()> {
        let preferred = if k == 1 || cin == 3 {
            CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM
        } else {
            CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD
        };
        let conv = CudnnLegacyConv::new(
            self.cudnn_raw(),
            ConvShape {
                n: self.shape.n,
                h,
                w,
                cin: cin as i32,
                cout: cout as i32,
                kh: k as i32,
                kw: k as i32,
            },
            CUDNN_DATA_FLOAT,
            CUDNN_TENSOR_NCHW,
            CUDNN_FMA_MATH,
            preferred,
        )?;
        self.cudnn_workspace = self.cudnn_workspace.max(conv.workspace);
        self.legacy_plans
            .insert([h, w, cin as i32, cout as i32, k as i32], conv);
        Ok(())
    }

    fn make_backend_plan(
        &mut self,
        dims: ConvDims,
        k: usize,
        io_type: i32,
        fp16_compute: bool,
        in_buf: CUdeviceptr,
        out_buf: CUdeviceptr,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;

        let key: PlanShape = [self.shape.n, h, w, cin as i32, cout as i32];
        let limit = self.workspace_limit as usize;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let weight_buf = self.weights;

        if let Some(choice) = self.plan_cache.json_plans.get(&key)
            && choice.math == SAVED_PLAN_MARKER
        {
            let before = self.cudnn_scratch.len();
            if let Some((plan, workspace)) = restore_cudnn_plan_json(
                &CudnnConvRun {
                    cudnn,
                    stream,
                    input: in_buf,
                    weight: weight_buf,
                    output: out_buf,
                    bias: 0,
                },
                &choice.json,
                choice.workspace,
                limit,
                &mut self.cudnn_scratch,
            )? {
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.cudnn_scratch.len());
                if self.cudnn_scratch.len() > before {
                    self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
                }
                self.cudnn_workspace = self.cudnn_workspace.max(workspace);
                self.backend_plans.insert(
                    key,
                    CudnnBackendPlan {
                        graph: None,
                        plan,
                        workspace,
                    },
                );
                return Ok(());
            }
        }

        let graph = CudnnConvGraph::new(
            cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: self.shape.n,
                    h,
                    w,
                    cin: cin as i32,
                    cout: cout as i32,
                    kh: k as i32,
                    kw: k as i32,
                },
                groups: 1,
                io_type,
                fp16_compute,
                layout: umzi_cuda::sys::cudnn::CUDNN_TENSOR_NHWC,
                fused_silu: false,
                float_silu_bias: false,
            },
        )?;
        let mut candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
        self.plan_cache.record_tuning();

        let before = self.cudnn_scratch.len();
        let selected = select_fastest_cudnn_plan(
            &CudnnConvRun {
                cudnn,
                stream,
                input: in_buf,
                weight: weight_buf,
                output: out_buf,
                bias: 0,
            },
            &self.timing,
            &mut candidates,
            &mut self.cudnn_scratch,
        )?;
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.cudnn_scratch.len());
        if self.cudnn_scratch.len() > before {
            self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
        }

        let Some((plan, workspace, _)) = selected else {
            return Err(InferError::InvalidArgument(format!(
                "No cuDNN convolution for GFISRv2 {cin} to {cout} channels within the workspace limit"
            )));
        };

        self.cudnn_workspace = self.cudnn_workspace.max(workspace);
        self.timed_plans += 1;
        if let Some(json) = CudnnConvGraph::plan_json(&plan)
            && !json.is_empty()
        {
            self.plan_cache.json_plans.insert(
                key,
                JsonPlanChoice {
                    math: SAVED_PLAN_MARKER,
                    workspace: workspace as u64,
                    json,
                },
            );
        }
        self.backend_plans.insert(
            key,
            CudnnBackendPlan {
                graph: Some(graph),
                plan,
                workspace,
            },
        );
        Ok(())
    }

    fn ensure_staging(&mut self) -> Result<()> {
        if self.stage_in.as_ptr() != 0 && self.stage_out.as_ptr() != 0 {
            return Ok(());
        }
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        let bytes = self.shape.rgb_bytes(Self::element_bytes(self.half_io())) as usize;
        let out_bytes = bytes * (SCALE as usize) * (SCALE as usize);
        let needed = (if self.stage_out.as_ptr() == 0 {
            out_bytes
        } else {
            0
        }) + (if self.stage_in.as_ptr() == 0 {
            bytes
        } else {
            0
        });
        require_device_memory(needed, "GFISRv2 staging buffers", dev)?;
        if self.stage_out.as_ptr() == 0 {
            self.stage_out = DeviceBuffer::alloc(ctx, dev, out_bytes, "GFISRv2 staging output")?;
        }
        if self.stage_in.as_ptr() == 0 {
            self.stage_in = DeviceBuffer::alloc(ctx, dev, bytes, "GFISRv2 staging input")?;
        }
        Ok(())
    }

    fn prepare_inner(&mut self, requested: Gfisrv2Shape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();

        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;

        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        self.shape = requested;
        let pixels = (requested.n as usize) * requested.pixels();
        self.bins = requested.h * (requested.w / 2 + 1);
        self.fft_scale = (1.0f64 / ((requested.pixels() as f64).sqrt())) as f32;
        let layout = self.activation_layout(requested);
        let total_act = layout.total();
        let stage_bytes = if self.graph {
            (requested.rgb_bytes(Self::element_bytes(self.half_io())) as usize)
                * (1 + (SCALE as usize) * (SCALE as usize))
        } else {
            0
        };
        require_device_memory(total_act + stage_bytes, "GFISRv2 shape buffers", dev)?;

        self.initial = DeviceBuffer::alloc(ctx, dev, layout.initial, "GFISRv2 initial buffer")?;
        self.state = DeviceBuffer::alloc(ctx, dev, layout.state, "GFISRv2 state buffer")?;
        self.norm = DeviceBuffer::alloc(ctx, dev, layout.norm, "GFISRv2 norm buffer")?;
        self.projected =
            DeviceBuffer::alloc(ctx, dev, layout.projected, "GFISRv2 projected buffer")?;
        self.gated = DeviceBuffer::alloc(ctx, dev, layout.gated, "GFISRv2 gated buffer")?;
        self.spectrum = DeviceBuffer::alloc(ctx, dev, layout.spectrum, "GFISRv2 spectrum buffer")?;
        if !self.reduced() {
            self.freq_a_buf =
                DeviceBuffer::alloc(ctx, dev, layout.freq_a, "GFISRv2 freq_a buffer")?;
            self.freq_b_buf =
                DeviceBuffer::alloc(ctx, dev, layout.freq_b, "GFISRv2 freq_b buffer")?;
            self.freq_a_ptr = self.freq_a_buf.as_ptr();
            self.freq_b_ptr = self.freq_b_buf.as_ptr();
        } else {
            self.fft_buf = DeviceBuffer::alloc(ctx, dev, layout.fft_buf, "GFISRv2 fft buffer")?;
            self.freq_a_ptr = self.fft_buf.as_ptr();
            self.freq_b_ptr = self.fft_buf.as_ptr() + (layout.freq_stride as u64);
        }
        self.activation_bytes = total_act;
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let h = requested.h;
        let w = requested.w;
        let w_freq = w / 2 + 1;
        let batch = requested.n * (FOURIER as i32);
        let (r2c_plan, r2c_bytes) = CufftPlan::make_2d([h, w], CUFFT_R2C, batch)?;
        let r2c_ws = if r2c_bytes > 0 {
            let ws = DeviceBuffer::alloc(ctx, dev, r2c_bytes, "GFISRv2 cuFFT R2C workspace")?;
            r2c_plan.set_work_area(ws.as_ptr())?;
            ws
        } else {
            DeviceBuffer::empty(ctx)
        };
        let (c2r_plan, c2r_bytes) = CufftPlan::make_2d([h, w], CUFFT_C2R, batch)?;
        let c2r_ws = if c2r_bytes > 0 {
            let ws = DeviceBuffer::alloc(ctx, dev, c2r_bytes, "GFISRv2 cuFFT C2R workspace")?;
            c2r_plan.set_work_area(ws.as_ptr())?;
            ws
        } else {
            DeviceBuffer::empty(ctx)
        };
        self.fft = Some(FftPair {
            r2c_plan,
            _r2c_ws: r2c_ws,
            r2c_bytes,
            c2r_plan,
            _c2r_ws: c2r_ws,
            c2r_bytes,
        });
        let stream_raw = self.stream.raw();
        self.bind_stream(stream_raw)?;

        if !self.reduced() {
            self.make_legacy_conv(h, w, 3, CHANNELS, 3)?;
            self.make_legacy_conv(h, w, CHANNELS, 2 * HIDDEN, 3)?;
            self.make_legacy_conv(h, w, HIDDEN, CHANNELS, 3)?;
            self.make_legacy_conv(h, w, CHANNELS, 2 * CHANNELS, 3)?;
            self.make_legacy_conv(h, w, 2 * CHANNELS, CHANNELS, 3)?;
            self.make_legacy_conv(h, w, CHANNELS, 3 * (SCALE as usize) * (SCALE as usize), 3)?;
            self.make_legacy_conv(h, w_freq, 2 * FOURIER, 2 * FOURIER, 1)?;
            if self.cudnn_workspace > 0 {
                if !self
                    .cudnn_scratch
                    .ensure_scratch(stream_raw, self.cudnn_workspace)?
                {
                    return Err(InferError::Cuda(CudaError::OutOfMemory {
                        operation: "GFISRv2 cuDNN workspace",
                    }));
                }
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.cudnn_scratch.len());
                self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
            }
            self.device_used[2] = device_used_bytes()?;
        } else {
            let mut g_ptr = self.gated.as_ptr();
            self.launch(
                stream_raw,
                KernelFn::FillNoiseF16,
                (pixels * HIDDEN) as i32,
                &mut [(&mut g_ptr as *mut u64).cast()],
            )?;
            self.load_plan_cache();
            let fp16_acc = self.half_io() && !self.fp32_accum && !self.fp32_project_accum;
            let gated_ptr = self.gated.as_ptr();
            let proj_ptr = self.projected.as_ptr();
            self.make_backend_plan(
                ConvDims {
                    h,
                    w,
                    cin: RGB_LANES,
                    cout: CHANNELS,
                },
                3,
                CUDNN_DATA_HALF,
                false,
                gated_ptr,
                proj_ptr,
            )?;
            if !self.fused_conv {
                self.make_backend_plan(
                    ConvDims {
                        h,
                        w,
                        cin: CHANNELS,
                        cout: 2 * HIDDEN,
                    },
                    3,
                    CUDNN_DATA_HALF,
                    fp16_acc,
                    gated_ptr,
                    proj_ptr,
                )?;
                self.make_backend_plan(
                    ConvDims {
                        h,
                        w,
                        cin: HIDDEN,
                        cout: CHANNELS,
                    },
                    3,
                    CUDNN_DATA_HALF,
                    fp16_acc,
                    gated_ptr,
                    proj_ptr,
                )?;
            }
            self.make_backend_plan(
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: 2 * CHANNELS,
                },
                3,
                CUDNN_DATA_HALF,
                false,
                gated_ptr,
                proj_ptr,
            )?;
            self.make_backend_plan(
                ConvDims {
                    h,
                    w,
                    cin: 2 * CHANNELS,
                    cout: CHANNELS,
                },
                3,
                CUDNN_DATA_HALF,
                false,
                gated_ptr,
                proj_ptr,
            )?;
            self.make_backend_plan(
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: 3 * (SCALE as usize) * (SCALE as usize),
                },
                3,
                CUDNN_DATA_HALF,
                false,
                gated_ptr,
                proj_ptr,
            )?;
            self.stream.synchronize()?;
            self.device_used[2] = device_used_bytes()?;
            self.cudnn_scratch = DeviceBuffer::empty(ctx);
            if self.cudnn_workspace > 0
                && !self
                    .cudnn_scratch
                    .ensure_scratch(stream_raw, self.cudnn_workspace)?
            {
                return Err(InferError::Cuda(CudaError::OutOfMemory {
                    operation: "GFISRv2 cuDNN workspace",
                }));
            }
            let plan_key = self.plan_key;
            self.plan_cache.save(&plan_key);
        }
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        if self.graph {
            let t2 = Instant::now();
            self.ensure_staging()?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            memset_d8_async(
                st_in,
                0,
                requested.rgb_bytes(Self::element_bytes(self.half_io())) as usize,
                stream_raw,
            )?;
            self.forward(st_in, st_out, stream_raw)?;
            self.stream.synchronize()?;
            self.setup_ms[2] = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let this_ptr = self as *mut Self;
            let exec = CudaGraphExec::capture(ctx, stream_raw, || {
                unsafe { (*this_ptr).forward(st_in, st_out, stream_raw) }
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
            self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
        }
        self.device_used[3] = device_used_bytes()?;
        Ok(())
    }

    fn disable_fused_conv(&mut self, reason: &str) -> Result<()> {
        let Some(path) = &self.model_path else {
            return Err(InferError::InvalidArgument(
                "GFISRv2 model path is unavailable for unfused fallback".into(),
            ));
        };
        let pkg = ModelPackage::open(path)?;
        if pkg.digest != self.model_digest {
            return Err(InferError::InvalidArgument(
                "The Umzi model package changed while the GFISRv2 session was open".into(),
            ));
        }
        let packed = build_device_weights(
            &self.model,
            &self.dev_model,
            pkg.section(3),
            self.half_io(),
            false,
        );
        let raw_buf = DeviceBuffer::alloc(
            self.shared.primary.context,
            self.shared.primary.device,
            packed.len(),
            "GFISRv2 unfused device weights",
        )?;
        raw_buf.upload(&packed)?;
        self.weights = raw_buf.as_ptr();
        self.weight_bytes = packed.len();
        self.unfused_weights = Some(Arc::new(SharedWeightBuffer { _buf: raw_buf }));
        self.fused_conv = false;
        if self.cache_environment_error.is_empty() && self.cache_dir.is_some() {
            let mut hasher = Sha256::new();
            hasher.update(self.cache_environment);
            hasher.update(0u32.to_le_bytes());
            self.cache_environment = hasher.finalize().into();
        }
        self.warnings
            .push(format!("Disabled GFISRv2 fused_conv: {reason}"));
        Ok(())
    }

    fn prepare_with_fallback(&mut self, requested: Gfisrv2Shape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        match self.prepare_inner(requested) {
            Ok(()) => Ok(()),
            Err(err @ InferError::Cuda(CudaError::OutOfMemory { .. }))
            | Err(err @ InferError::OutOfMemory(_)) => {
                let _ = self.stream.synchronize();
                self.release_shape();
                Err(err)
            }
            Err(err) => {
                let _ = self.stream.synchronize();
                self.release_shape();
                if !self.fused_conv || !self.reduced() {
                    return Err(err);
                }
                if self.disable_fused_conv(&err.to_string()).is_err() {
                    return Err(err);
                }
                self.prepare_inner(requested)
            }
        }
    }

    fn launch(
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

    fn launch_grid(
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

    const fn channel_offset_fp32(&self, base: CUdeviceptr, channel: usize) -> CUdeviceptr {
        base + (channel * self.shape.pixels() * 4) as u64
    }

    fn conv_fp32(
        &self,
        stream: CUstream,
        out: CUdeviceptr,
        input: CUdeviceptr,
        dims: ConvDims,
        k: usize,
        filter: Filter,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;

        let plan = &self.legacy_plans[&[h, w, cin as i32, cout as i32, k as i32]];
        plan.forward(
            self.cudnn_raw(),
            input,
            self.weights + (filter.weight as u64),
            self.cudnn_scratch.as_ptr(),
            self.cudnn_scratch.len(),
            out,
        )?;
        let mut out_ptr = out;
        let mut bias_ptr = self.weights + (filter.bias as u64);
        let mut c_arg = cout as i32;
        let mut hw_arg = h * w;
        self.launch(
            stream,
            KernelFn::Bias,
            self.shape.n * h * w * (cout as i32),
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut bias_ptr as *mut u64).cast(),
                (&mut c_arg as *mut i32).cast(),
                (&mut hw_arg as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    fn rms_fp32(
        &self,
        stream: CUstream,
        mut out: CUdeviceptr,
        mut input: CUdeviceptr,
        params: Norm,
        layout: RmsLayout,
    ) -> Result<()> {
        let RmsLayout {
            channels: c,
            pixels,
            out_stride,
        } = layout;

        let mut s_ptr = self.weights + (params.scale as u64);
        let mut o_ptr = self.weights + (params.offset as u64);
        let mut c1 = c as i32;
        let mut c2 = c as i32;
        let mut os = out_stride as i32;
        let mut px = pixels;
        let mut factor = (1.0f64 / (c as f64).sqrt()) as f32;
        self.launch(
            stream,
            KernelFn::Rms,
            self.shape.n * pixels,
            &mut [
                (&mut out as *mut u64).cast(),
                (&mut input as *mut u64).cast(),
                (&mut s_ptr as *mut u64).cast(),
                (&mut o_ptr as *mut u64).cast(),
                (&mut c1 as *mut i32).cast(),
                (&mut c2 as *mut i32).cast(),
                (&mut os as *mut i32).cast(),
                (&mut px as *mut i32).cast(),
                (&mut factor as *mut f32).cast(),
            ],
        )?;
        Ok(())
    }

    fn fourier_unit_fp32(
        &self,
        stream: CUstream,
        params: Fourier,
        input: CUdeviceptr,
        output: CUdeviceptr,
    ) -> Result<()> {
        let pixels = self.shape.pixels() as i32;
        let spatial = self.shape.n * (FOURIER as i32) * pixels;
        let frequency = self.shape.n * (FOURIER as i32) * self.bins;
        let spectral_channels = 2 * FOURIER;
        let width = self.shape.w / 2 + 1;

        {
            let mut g_ptr = self.gated.as_ptr();
            let mut in_ptr = input;
            let mut ch = FOURIER as i32;
            let mut stride = (2 * HIDDEN) as i32;
            let mut px = pixels;
            self.launch(
                stream,
                KernelFn::CopyChannels,
                spatial,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut in_ptr as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut stride as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ],
            )?;
        }
        let fft = self.fft.as_ref().expect("cuFFT initialized");
        fft.r2c_plan
            .exec_r2c(self.gated.as_ptr(), self.spectrum.as_ptr())?;
        {
            let mut fa = self.freq_a_ptr;
            let mut sp = self.spectrum.as_ptr();
            let mut ch = FOURIER as i32;
            let mut b_arg = self.bins;
            let mut fs = self.fft_scale;
            self.launch(
                stream,
                KernelFn::Pack,
                frequency,
                &mut [
                    (&mut fa as *mut u64).cast(),
                    (&mut sp as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut fs as *mut f32).cast(),
                ],
            )?;
        }
        self.rms_fp32(
            stream,
            self.freq_b_ptr,
            self.freq_a_ptr,
            params.pre,
            RmsLayout {
                channels: spectral_channels,
                pixels: self.bins,
                out_stride: spectral_channels,
            },
        )?;
        {
            let mut fa = self.freq_a_ptr;
            let mut fb = self.freq_b_ptr;
            let mut pw = self.weights + (params.position.weight as u64);
            let mut pb = self.weights + (params.position.bias as u64);
            let mut sc1 = spectral_channels as i32;
            let mut sc2 = spectral_channels as i32;
            let mut sc3 = spectral_channels as i32;
            let mut h_arg = self.shape.h;
            let mut w_arg = width;
            let mut kh = 3i32;
            let mut kw = 3i32;
            let mut res = 1i32;
            self.launch(
                stream,
                KernelFn::Depthwise,
                frequency * 2,
                &mut [
                    (&mut fa as *mut u64).cast(),
                    (&mut fb as *mut u64).cast(),
                    (&mut pw as *mut u64).cast(),
                    (&mut pb as *mut u64).cast(),
                    (&mut sc1 as *mut i32).cast(),
                    (&mut sc2 as *mut i32).cast(),
                    (&mut sc3 as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut kh as *mut i32).cast(),
                    (&mut kw as *mut i32).cast(),
                    (&mut res as *mut i32).cast(),
                ],
            )?;
        }
        self.conv_fp32(
            stream,
            self.freq_b_ptr,
            self.freq_a_ptr,
            ConvDims {
                h: self.shape.h,
                w: width,
                cin: spectral_channels,
                cout: spectral_channels,
            },
            1,
            params.project,
        )?;
        {
            let mut sp = self.spectrum.as_ptr();
            let mut fb = self.freq_b_ptr;
            let mut b_arg = self.bins;
            self.launch(
                stream,
                KernelFn::Unpack,
                frequency,
                &mut [
                    (&mut sp as *mut u64).cast(),
                    (&mut fb as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ],
            )?;
        }
        fft.c2r_plan
            .exec_c2r(self.spectrum.as_ptr(), self.gated.as_ptr())?;
        {
            let mut g_ptr = self.gated.as_ptr();
            let mut fs = self.fft_scale;
            self.launch(
                stream,
                KernelFn::ScaleFft,
                spatial,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut fs as *mut f32).cast(),
                ],
            )?;
        }
        self.rms_fp32(
            stream,
            output,
            self.gated.as_ptr(),
            params.post,
            RmsLayout {
                channels: FOURIER,
                pixels,
                out_stride: CHANNELS,
            },
        )?;
        Ok(())
    }

    fn forward_fp32(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let pixels = self.shape.pixels() as i32;
        let area = self.shape.n * pixels;
        let h = self.shape.h;
        let w = self.shape.w;
        let init_ptr = self.initial.as_ptr();
        let state_ptr = self.state.as_ptr();
        let norm_ptr = self.norm.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let gated_ptr = self.gated.as_ptr();

        self.conv_fp32(
            stream,
            init_ptr,
            input,
            ConvDims {
                h,
                w,
                cin: 3,
                cout: CHANNELS,
            },
            3,
            self.model.first,
        )?;
        memcpy_d_to_d_async(state_ptr, init_ptr, (area as usize) * CHANNELS * 4, stream)?;

        for i in 0..BLOCKS {
            let block = self.model.body[i];
            self.rms_fp32(
                stream,
                norm_ptr,
                state_ptr,
                block.norm,
                RmsLayout {
                    channels: CHANNELS,
                    pixels,
                    out_stride: CHANNELS,
                },
            )?;
            self.conv_fp32(
                stream,
                proj_ptr,
                norm_ptr,
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: 2 * HIDDEN,
                },
                3,
                block.expand,
            )?;
            let mut offset = 0usize;
            for slot in 0..4 {
                let kind = (slot + i) % 4;
                let in_off = self.channel_offset_fp32(proj_ptr, 2 * HIDDEN - CHANNELS + offset);
                let out_off = self.channel_offset_fp32(norm_ptr, offset);
                if kind == 0 {
                    self.fourier_unit_fp32(stream, block.fft, in_off, out_off)?;
                    offset += FOURIER;
                } else {
                    let filter = block.bands[kind - 1];
                    let mut out_ptr = out_off;
                    let mut in_ptr = in_off;
                    let mut fw = self.weights + (filter.weight as u64);
                    let mut fb = self.weights + (filter.bias as u64);
                    let mut b1 = BAND as i32;
                    let mut s_in = (2 * HIDDEN) as i32;
                    let mut s_out = CHANNELS as i32;
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut kh = if kind == 1 {
                        3
                    } else if kind == 2 {
                        1
                    } else {
                        11
                    };
                    let mut kw = if kind == 1 {
                        3
                    } else if kind == 2 {
                        11
                    } else {
                        1
                    };
                    let mut res = 0i32;
                    self.launch(
                        stream,
                        KernelFn::Depthwise,
                        area * (BAND as i32),
                        &mut [
                            (&mut out_ptr as *mut u64).cast(),
                            (&mut in_ptr as *mut u64).cast(),
                            (&mut fw as *mut u64).cast(),
                            (&mut fb as *mut u64).cast(),
                            (&mut b1 as *mut i32).cast(),
                            (&mut s_in as *mut i32).cast(),
                            (&mut s_out as *mut i32).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut kh as *mut i32).cast(),
                            (&mut kw as *mut i32).cast(),
                            (&mut res as *mut i32).cast(),
                        ],
                    )?;
                    offset += BAND;
                }
            }
            {
                let mut g = gated_ptr;
                let mut p = proj_ptr;
                let mut n = norm_ptr;
                let mut h_ch = HIDDEN as i32;
                let mut ch = CHANNELS as i32;
                let mut px = pixels;
                self.launch(
                    stream,
                    KernelFn::Gate,
                    area * (HIDDEN as i32),
                    &mut [
                        (&mut g as *mut u64).cast(),
                        (&mut p as *mut u64).cast(),
                        (&mut n as *mut u64).cast(),
                        (&mut h_ch as *mut i32).cast(),
                        (&mut ch as *mut i32).cast(),
                        (&mut px as *mut i32).cast(),
                    ],
                )?;
            }
            self.conv_fp32(
                stream,
                proj_ptr,
                gated_ptr,
                ConvDims {
                    h,
                    w,
                    cin: HIDDEN,
                    cout: CHANNELS,
                },
                3,
                block.project,
            )?;
            {
                let mut st = state_ptr;
                let mut pr = proj_ptr;
                let mut ga = self.weights + (block.gamma as u64);
                let mut ch = CHANNELS as i32;
                let mut px = pixels;
                self.launch(
                    stream,
                    KernelFn::Residual,
                    area * (CHANNELS as i32),
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut pr as *mut u64).cast(),
                        (&mut ga as *mut u64).cast(),
                        (&mut ch as *mut i32).cast(),
                        (&mut px as *mut i32).cast(),
                    ],
                )?;
            }
        }

        self.conv_fp32(
            stream,
            proj_ptr,
            state_ptr,
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 2 * CHANNELS,
            },
            3,
            self.model.tail_expand,
        )?;
        {
            let mut p = proj_ptr;
            self.launch(
                stream,
                KernelFn::Silu,
                area * 2 * (CHANNELS as i32),
                &mut [(&mut p as *mut u64).cast()],
            )?;
        }
        self.conv_fp32(
            stream,
            norm_ptr,
            proj_ptr,
            ConvDims {
                h,
                w,
                cin: 2 * CHANNELS,
                cout: CHANNELS,
            },
            3,
            self.model.tail_project,
        )?;
        {
            let mut st = state_ptr;
            let mut n = norm_ptr;
            let mut ini = init_ptr;
            self.launch(
                stream,
                KernelFn::Add,
                area * (CHANNELS as i32),
                &mut [
                    (&mut st as *mut u64).cast(),
                    (&mut n as *mut u64).cast(),
                    (&mut ini as *mut u64).cast(),
                ],
            )?;
        }
        self.conv_fp32(
            stream,
            proj_ptr,
            state_ptr,
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 3 * (SCALE as usize) * (SCALE as usize),
            },
            3,
            self.model.last,
        )?;
        let mut out_ptr = output;
        let mut p = proj_ptr;
        let mut h_arg = h;
        let mut w_arg = w;
        self.launch(
            stream,
            KernelFn::Shuffle,
            area * 3 * SCALE * SCALE,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut p as *mut u64).cast(),
                (&mut h_arg as *mut i32).cast(),
                (&mut w_arg as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    fn conv_nhwc(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        dims: ConvDims,
        filter: Filter,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;

        let key: PlanShape = [self.shape.n, h, w, cin as i32, cout as i32];
        let weight_ptr = self.dev_ptr(filter.weight);
        let scratch_ptr = self.cudnn_scratch.as_ptr();
        let binding = [out, input, weight_ptr, scratch_ptr];
        let variant_raw = match self.variants.entry(binding) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                slot.insert(bind_conv_variant(input, weight_ptr, out, scratch_ptr, 0)?)
            }
        }
        .raw();
        let plan_raw = self.backend_plans[&key].plan.raw();
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.backend_execute)(self.cudnn_raw(), plan_raw, variant_raw) },
            "cudnnBackendExecute",
        )?;
        Ok(())
    }

    fn forward_nhwc(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let h = self.shape.h;
        let w = self.shape.w;
        let w_freq = w / 2 + 1;
        let pixels_per_image = self.shape.pixels() as i32;
        let total_pixels = self.shape.n * pixels_per_image;
        let pix_tiles_per_image = (pixels_per_image + 31) / 32;
        let bin_tiles_32 = (self.bins + 31) / 32;
        let bin_tiles_64 = (self.bins + 63) / 64;
        let tile16_tx = (w + 15) / 16;
        let tile16_ty = (h + 15) / 16;
        let spec_tx = if self.half_io() {
            (w_freq + 15) / 16
        } else {
            (w_freq + 7) / 8
        };
        let spec_ty = if self.half_io() {
            tile16_ty
        } else {
            (h + 7) / 8
        };
        let rms48_blocks = (total_pixels * 8 + THREADS - 1) / THREADS;
        let expand_half_acc = self.half_io() && !self.fp32_accum;
        let project_half_acc = self.half_io() && !self.fp32_accum && !self.fp32_project_accum;

        let init_ptr = self.initial.as_ptr();
        let state_ptr = self.state.as_ptr();
        let norm_ptr = self.norm.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let gated_ptr = self.gated.as_ptr();
        let fft_ptr = self.fft_buf.as_ptr();
        let spec_ptr = self.spectrum.as_ptr();

        let fourier_gate = proj_ptr;
        let branch_val = proj_ptr + (total_pixels as u64) * 32 * 2;
        let branch_gate = proj_ptr + (total_pixels as u64) * 56 * 2;

        {
            let mut g = gated_ptr;
            let mut inp = input;
            let mut h_arg = h;
            let mut w_arg = w;
            self.launch(
                stream,
                if self.half_io() {
                    KernelFn::PackRgbF16
                } else {
                    KernelFn::PackRgbF32
                },
                total_pixels,
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut inp as *mut u64).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }

        let first = self.dev_model.first;
        let b0_norm = self.dev_model.body[0].norm;
        self.conv_nhwc(
            proj_ptr,
            gated_ptr,
            ConvDims {
                h,
                w,
                cin: RGB_LANES,
                cout: CHANNELS,
            },
            first,
        )?;
        {
            let mut st = state_ptr;
            let mut ini = init_ptr;
            let mut n = norm_ptr;
            let mut pr = proj_ptr;
            let mut fb = self.dev_ptr(first.bias);
            let mut ns = self.dev_ptr(b0_norm.scale);
            let mut no = self.dev_ptr(b0_norm.offset);
            let mut px = total_pixels;
            self.launch_grid(
                stream,
                if self.half_io() {
                    KernelFn::InputBiasRmsF16
                } else {
                    KernelFn::InputBiasRmsMixed
                },
                rms48_blocks,
                THREADS,
                0,
                &mut [
                    (&mut st as *mut u64).cast(),
                    (&mut ini as *mut u64).cast(),
                    (&mut n as *mut u64).cast(),
                    (&mut pr as *mut u64).cast(),
                    (&mut fb as *mut u64).cast(),
                    (&mut ns as *mut u64).cast(),
                    (&mut no as *mut u64).cast(),
                    (&mut px as *mut i32).cast(),
                ],
            )?;
        }

        for i in 0..BLOCKS {
            let block = self.dev_model.body[i];
            if self.fused_conv {
                {
                    let mut g = gated_ptr;
                    let mut fbuf = fft_ptr;
                    let mut fg = fourier_gate;
                    let mut bv = branch_val;
                    let mut bg = branch_gate;
                    let mut n = norm_ptr;
                    let mut ew = self.dev_ptr(block.expand.weight);
                    let mut eb = self.dev_ptr(block.expand.bias);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut ppi = pixels_per_image;
                    let mut tp = total_pixels;
                    let mut tx = tile16_tx;
                    let mut ty = tile16_ty;
                    self.launch_grid(
                        stream,
                        if expand_half_acc {
                            KernelFn::ExpandGateF16
                        } else {
                            KernelFn::ExpandGateF32
                        },
                        self.shape.n * tile16_tx * tile16_ty * 4,
                        THREADS,
                        EXPAND_SHARED_BYTES,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut fbuf as *mut u64).cast(),
                            (&mut fg as *mut u64).cast(),
                            (&mut bv as *mut u64).cast(),
                            (&mut bg as *mut u64).cast(),
                            (&mut n as *mut u64).cast(),
                            (&mut ew as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut ppi as *mut i32).cast(),
                            (&mut tp as *mut i32).cast(),
                            (&mut tx as *mut i32).cast(),
                            (&mut ty as *mut i32).cast(),
                        ],
                    )?;
                }
                {
                    let mut g = gated_ptr;
                    let mut bv = branch_val;
                    let mut bg = branch_gate;
                    let mut b0w = self.dev_ptr(block.bands[0].weight);
                    let mut b0b = self.dev_ptr(block.bands[0].bias);
                    let mut b1w = self.dev_ptr(block.bands[1].weight);
                    let mut b1b = self.dev_ptr(block.bands[1].bias);
                    let mut b2w = self.dev_ptr(block.bands[2].weight);
                    let mut b2b = self.dev_ptr(block.bands[2].bias);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tp = total_pixels;
                    let mut tx = tile16_tx;
                    let mut ty = tile16_ty;
                    self.launch_grid(
                        stream,
                        KernelFn::BranchDwGateCompact,
                        self.shape.n * tile16_tx * tile16_ty,
                        THREADS,
                        0,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut bv as *mut u64).cast(),
                            (&mut bg as *mut u64).cast(),
                            (&mut b0w as *mut u64).cast(),
                            (&mut b0b as *mut u64).cast(),
                            (&mut b1w as *mut u64).cast(),
                            (&mut b1b as *mut u64).cast(),
                            (&mut b2w as *mut u64).cast(),
                            (&mut b2b as *mut u64).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut tp as *mut i32).cast(),
                            (&mut tx as *mut i32).cast(),
                            (&mut ty as *mut i32).cast(),
                        ],
                    )?;
                }
            } else {
                self.conv_nhwc(
                    proj_ptr,
                    norm_ptr,
                    ConvDims {
                        h,
                        w,
                        cin: CHANNELS,
                        cout: 2 * HIDDEN,
                    },
                    block.expand,
                )?;
                {
                    let mut g = gated_ptr;
                    let mut pr = proj_ptr;
                    let mut eb = self.dev_ptr(block.expand.bias);
                    self.launch(
                        stream,
                        KernelFn::GatePlainNhwc,
                        total_pixels * 20,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut pr as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                        ],
                    )?;
                }
                {
                    let mut g = gated_ptr;
                    let mut pr = proj_ptr;
                    let mut eb = self.dev_ptr(block.expand.bias);
                    let mut b0w = self.dev_ptr(block.bands[0].weight);
                    let mut b0b = self.dev_ptr(block.bands[0].bias);
                    let mut b1w = self.dev_ptr(block.bands[1].weight);
                    let mut b1b = self.dev_ptr(block.bands[1].bias);
                    let mut b2w = self.dev_ptr(block.bands[2].weight);
                    let mut b2b = self.dev_ptr(block.bands[2].bias);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tx = tile16_tx;
                    let mut ty = tile16_ty;
                    self.launch_grid(
                        stream,
                        KernelFn::BranchDwGateNhwc,
                        self.shape.n * tile16_tx * tile16_ty,
                        THREADS,
                        0,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut pr as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                            (&mut b0w as *mut u64).cast(),
                            (&mut b0b as *mut u64).cast(),
                            (&mut b1w as *mut u64).cast(),
                            (&mut b1b as *mut u64).cast(),
                            (&mut b2w as *mut u64).cast(),
                            (&mut b2b as *mut u64).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut tx as *mut i32).cast(),
                            (&mut ty as *mut i32).cast(),
                        ],
                    )?;
                }
                {
                    let mut fbuf = fft_ptr;
                    let mut pr = proj_ptr;
                    let mut eb = self.dev_ptr(block.expand.bias);
                    let mut ppi = pixels_per_image;
                    let mut ptpi = pix_tiles_per_image;
                    self.launch_grid(
                        stream,
                        KernelFn::ExtractFourierNhwc,
                        self.shape.n * pix_tiles_per_image,
                        THREADS,
                        0,
                        &mut [
                            (&mut fbuf as *mut u64).cast(),
                            (&mut pr as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                            (&mut ppi as *mut i32).cast(),
                            (&mut ptpi as *mut i32).cast(),
                        ],
                    )?;
                }
            }

            {
                let fft = self.fft.as_ref().expect("cuFFT initialized");
                fft.r2c_plan.exec_r2c(fft_ptr, spec_ptr)?;
            }
            {
                let mut fa = self.freq_a_ptr;
                let mut sp = spec_ptr;
                let mut ps = self.dev_ptr(block.fft.pre.scale);
                let mut po = self.dev_ptr(block.fft.pre.offset);
                let mut b_arg = self.bins;
                let mut bt = bin_tiles_32;
                let mut fs = self.fft_scale;
                self.launch_grid(
                    stream,
                    if self.half_io() {
                        KernelFn::PackRmsFftF16
                    } else {
                        KernelFn::PackRmsFftF32
                    },
                    self.shape.n * bin_tiles_32,
                    THREADS,
                    0,
                    &mut [
                        (&mut fa as *mut u64).cast(),
                        (&mut sp as *mut u64).cast(),
                        (&mut ps as *mut u64).cast(),
                        (&mut po as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut bt as *mut i32).cast(),
                        (&mut fs as *mut f32).cast(),
                    ],
                )?;
            }
            {
                let mut fb = self.freq_b_ptr;
                let mut fa = self.freq_a_ptr;
                let mut pw = self.dev_ptr(block.fft.position.weight);
                let mut pb = self.dev_ptr(block.fft.position.bias);
                let mut h_arg = h;
                let mut wf = w_freq;
                let mut stx = spec_tx;
                let mut sty = spec_ty;
                self.launch_grid(
                    stream,
                    if self.half_io() {
                        KernelFn::SpectralDwResF16
                    } else {
                        KernelFn::SpectralDwResF32
                    },
                    self.shape.n * spec_tx * spec_ty,
                    THREADS,
                    0,
                    &mut [
                        (&mut fb as *mut u64).cast(),
                        (&mut fa as *mut u64).cast(),
                        (&mut pw as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut wf as *mut i32).cast(),
                        (&mut stx as *mut i32).cast(),
                        (&mut sty as *mut i32).cast(),
                    ],
                )?;
            }
            {
                let mut sp = spec_ptr;
                let mut fb = self.freq_b_ptr;
                let mut pw = self.dev_ptr(block.fft.project.weight);
                let mut pb = self.dev_ptr(block.fft.project.bias);
                let mut b_arg = self.bins;
                let mut bt = bin_tiles_64;
                self.launch_grid(
                    stream,
                    if self.half_io() {
                        KernelFn::SpectralProjGeluUnpackF16
                    } else {
                        KernelFn::SpectralProjGeluUnpackF32
                    },
                    self.shape.n * bin_tiles_64,
                    128,
                    0,
                    &mut [
                        (&mut sp as *mut u64).cast(),
                        (&mut fb as *mut u64).cast(),
                        (&mut pw as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut bt as *mut i32).cast(),
                    ],
                )?;
            }
            {
                let fft = self.fft.as_ref().expect("cuFFT initialized");
                fft.c2r_plan.exec_c2r(spec_ptr, fft_ptr)?;
            }

            if self.fused_conv {
                {
                    let mut g = gated_ptr;
                    let mut fbuf = fft_ptr;
                    let mut fg = fourier_gate;
                    let mut ps = self.dev_ptr(block.fft.post.scale);
                    let mut po = self.dev_ptr(block.fft.post.offset);
                    let mut ppi = pixels_per_image;
                    let mut ptpi = pix_tiles_per_image;
                    let mut fs = self.fft_scale;
                    self.launch_grid(
                        stream,
                        KernelFn::ScalePostRmsGateCompact,
                        self.shape.n * pix_tiles_per_image,
                        THREADS,
                        0,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut fbuf as *mut u64).cast(),
                            (&mut fg as *mut u64).cast(),
                            (&mut ps as *mut u64).cast(),
                            (&mut po as *mut u64).cast(),
                            (&mut ppi as *mut i32).cast(),
                            (&mut ptpi as *mut i32).cast(),
                            (&mut fs as *mut f32).cast(),
                        ],
                    )?;
                }

                let (project_k, ns, no) = if i + 1 < BLOCKS {
                    let next_norm = self.dev_model.body[i + 1].norm;
                    let k = if !self.half_io() {
                        KernelFn::ProjectResNormF32
                    } else if project_half_acc {
                        KernelFn::ProjectResNormF16
                    } else {
                        KernelFn::ProjectResNormF16Acc32
                    };
                    (
                        k,
                        self.dev_ptr(next_norm.scale),
                        self.dev_ptr(next_norm.offset),
                    )
                } else {
                    let k = if !self.half_io() {
                        KernelFn::ProjectResToHalfF32
                    } else if project_half_acc {
                        KernelFn::ProjectResF16
                    } else {
                        KernelFn::ProjectResF16Acc32
                    };
                    (k, 0, 0)
                };
                let mut st = state_ptr;
                let mut n = norm_ptr;
                let mut g = gated_ptr;
                let mut pw = self.dev_ptr(block.project.weight);
                let mut pb = self.dev_ptr(block.project.bias);
                let mut ga = self.dev_ptr(block.gamma);
                let mut ns_ptr = ns;
                let mut no_ptr = no;
                let mut h_arg = h;
                let mut w_arg = w;
                let mut tx = tile16_tx;
                let mut ty = tile16_ty;
                self.launch_grid(
                    stream,
                    project_k,
                    self.shape.n * tile16_tx * tile16_ty,
                    128,
                    PROJECT_SHARED_BYTES,
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut n as *mut u64).cast(),
                        (&mut g as *mut u64).cast(),
                        (&mut pw as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut ga as *mut u64).cast(),
                        (&mut ns_ptr as *mut u64).cast(),
                        (&mut no_ptr as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut tx as *mut i32).cast(),
                        (&mut ty as *mut i32).cast(),
                    ],
                )?;
            } else {
                {
                    let mut g = gated_ptr;
                    let mut fbuf = fft_ptr;
                    let mut pr = proj_ptr;
                    let mut eb = self.dev_ptr(block.expand.bias);
                    let mut ps = self.dev_ptr(block.fft.post.scale);
                    let mut po = self.dev_ptr(block.fft.post.offset);
                    let mut ppi = pixels_per_image;
                    let mut ptpi = pix_tiles_per_image;
                    let mut fs = self.fft_scale;
                    self.launch_grid(
                        stream,
                        KernelFn::ScalePostRmsGateNhwc,
                        self.shape.n * pix_tiles_per_image,
                        THREADS,
                        0,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut fbuf as *mut u64).cast(),
                            (&mut pr as *mut u64).cast(),
                            (&mut eb as *mut u64).cast(),
                            (&mut ps as *mut u64).cast(),
                            (&mut po as *mut u64).cast(),
                            (&mut ppi as *mut i32).cast(),
                            (&mut ptpi as *mut i32).cast(),
                            (&mut fs as *mut f32).cast(),
                        ],
                    )?;
                }

                self.conv_nhwc(
                    proj_ptr,
                    gated_ptr,
                    ConvDims {
                        h,
                        w,
                        cin: HIDDEN,
                        cout: CHANNELS,
                    },
                    block.project,
                )?;
                let (res_k, ns, no) = if i + 1 < BLOCKS {
                    let next_norm = self.dev_model.body[i + 1].norm;
                    let k = if self.half_io() {
                        KernelFn::ResidualRmsF16
                    } else {
                        KernelFn::ResidualRmsMixed
                    };
                    (
                        k,
                        self.dev_ptr(next_norm.scale),
                        self.dev_ptr(next_norm.offset),
                    )
                } else {
                    let k = if self.half_io() {
                        KernelFn::ResidualF16
                    } else {
                        KernelFn::ResidualToHalfMixed
                    };
                    (k, 0, 0)
                };
                let mut st = state_ptr;
                let mut n = norm_ptr;
                let mut pr = proj_ptr;
                let mut pb = self.dev_ptr(block.project.bias);
                let mut ga = self.dev_ptr(block.gamma);
                let mut ns_ptr = ns;
                let mut no_ptr = no;
                let mut px = total_pixels;
                self.launch_grid(
                    stream,
                    res_k,
                    rms48_blocks,
                    THREADS,
                    0,
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut n as *mut u64).cast(),
                        (&mut pr as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut ga as *mut u64).cast(),
                        (&mut ns_ptr as *mut u64).cast(),
                        (&mut no_ptr as *mut u64).cast(),
                        (&mut px as *mut i32).cast(),
                    ],
                )?;
            }
        }

        let tail_expand = self.dev_model.tail_expand;
        let tail_project = self.dev_model.tail_project;
        let last = self.dev_model.last;
        self.conv_nhwc(
            proj_ptr,
            if self.half_io() { state_ptr } else { norm_ptr },
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 2 * CHANNELS,
            },
            tail_expand,
        )?;
        {
            let mut pr = proj_ptr;
            let mut tb = self.dev_ptr(tail_expand.bias);
            self.launch(
                stream,
                KernelFn::BiasSilu96,
                total_pixels * 12,
                &mut [(&mut pr as *mut u64).cast(), (&mut tb as *mut u64).cast()],
            )?;
        }
        self.conv_nhwc(
            norm_ptr,
            proj_ptr,
            ConvDims {
                h,
                w,
                cin: 2 * CHANNELS,
                cout: CHANNELS,
            },
            tail_project,
        )?;
        {
            let mut g = gated_ptr;
            let mut n = norm_ptr;
            let mut tpb = self.dev_ptr(tail_project.bias);
            let mut ini = init_ptr;
            self.launch(
                stream,
                if self.half_io() {
                    KernelFn::TailAddF16
                } else {
                    KernelFn::TailAddMixed
                },
                total_pixels * 6,
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut n as *mut u64).cast(),
                    (&mut tpb as *mut u64).cast(),
                    (&mut ini as *mut u64).cast(),
                ],
            )?;
        }
        self.conv_nhwc(
            proj_ptr,
            gated_ptr,
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 3 * (SCALE as usize) * (SCALE as usize),
            },
            last,
        )?;
        let mut out_ptr = output;
        let mut pr = proj_ptr;
        let mut lb = self.dev_ptr(last.bias);
        let mut h_arg = h;
        let mut w_arg = w;
        self.launch(
            stream,
            if self.half_io() {
                KernelFn::BiasShuffleRgbF16
            } else {
                KernelFn::BiasShuffleRgbF32
            },
            total_pixels * 3 * SCALE * SCALE,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut pr as *mut u64).cast(),
                (&mut lb as *mut u64).cast(),
                (&mut h_arg as *mut i32).cast(),
                (&mut w_arg as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    fn forward(&mut self, input: CUdeviceptr, output: CUdeviceptr, stream: CUstream) -> Result<()> {
        if !self.reduced() {
            self.forward_fp32(input, output, stream)
        } else {
            self.forward_nhwc(input, output, stream)
        }
    }

    fn execute(&mut self, input: CUdeviceptr, output: CUdeviceptr, target: CUstream) -> Result<()> {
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

impl Drop for Gfisrv2Session {
    fn drop(&mut self) {
        if self.shared.primary.scope().is_ok() {
            if self.pending {
                let _ = self.complete.synchronize();
            }
            let _ = self.stream.synchronize();
            self.release_shape();
        }
    }
}

impl KernelSession for Gfisrv2Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gfisrv2",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints::default()
    }

    fn tensors(&self) -> IoDesc {
        let dtype = if self.half_io() {
            Dtype::Float16
        } else {
            Dtype::Float32
        };
        IoDesc {
            input: TensorDesc {
                name: "input",
                shape: Shape {
                    rank: 4,
                    dimensions: [0, 3, 0, 0],
                },
                dtype,
                bytes: 0,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape {
                    rank: 4,
                    dimensions: [0, 3, 0, 0],
                },
                dtype,
                bytes: 0,
            },
        }
    }

    fn describe(&self, request: Shape) -> Result<IoDesc> {
        let concrete = checked_shape(request)?;
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = concrete.rgb_bytes(Self::element_bytes(self.half_io()));
        io.output.shape = Gfisrv2Shape {
            n: concrete.n,
            h: SCALE * concrete.h,
            w: SCALE * concrete.w,
        }
        .nchw();
        io.output.bytes = io.input.bytes * ((SCALE as u64) * (SCALE as u64));
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let concrete = checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let layout = self.activation_layout(concrete);
        let workspace_bytes = if self.shape == concrete {
            let fft_bytes = self.fft.as_ref().map_or(0, |f| f.r2c_bytes + f.c2r_bytes);
            (self.cudnn_workspace + fft_bytes) as u64
        } else {
            let dims = [concrete.h, concrete.w];
            let batch = concrete.n * (FOURIER as i32);
            let r2c_bytes = estimate_many_2d(dims, CUFFT_R2C, batch)?;
            let c2r_bytes = estimate_many_2d(dims, CUFFT_C2R, batch)?;
            (if self.reduced() {
                self.workspace_limit
            } else {
                0
            }) + ((r2c_bytes + c2r_bytes) as u64)
        };
        Ok(MemoryInfo {
            buffer_bytes: [
                self.weight_bytes as u64,
                layout.total() as u64,
                workspace_bytes,
                if self.graph {
                    concrete.rgb_bytes(Self::element_bytes(self.half_io()))
                        * (1 + (SCALE as u64) * (SCALE as u64))
                } else {
                    0
                },
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, request: Shape) -> Result<()> {
        let concrete = checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_with_fallback(concrete)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_with_fallback(concrete)?;
        self.wait()?;
        self.ensure_staging()?;
        let bytes = concrete.rgb_bytes(Self::element_bytes(self.half_io())) as usize;
        let out_bytes = bytes * (SCALE as usize) * (SCALE as usize);
        let api = CudaRuntime::driver()?;
        let stream = self.stream.raw();
        let st_in = self.stage_in.as_ptr();
        let st_out = self.stage_out.as_ptr();
        let res = (|| -> Result<()> {
            umzi_cuda::check_cuda(
                unsafe {
                    (api.cu_memcpy_h_to_d_async)(st_in, input.as_ptr().cast(), bytes, stream)
                },
                "cuMemcpyHtoDAsync",
            )?;
            self.execute(st_in, st_out, stream)?;
            umzi_cuda::check_cuda(
                unsafe {
                    (api.cu_memcpy_d_to_h_async)(
                        output.as_mut_ptr().cast(),
                        st_out,
                        out_bytes,
                        stream,
                    )
                },
                "cuMemcpyDtoHAsync",
            )?;
            self.stream.synchronize()?;
            Ok(())
        })();
        if res.is_err() {
            let _ = self.stream.synchronize();
        }
        res
    }

    fn enqueue_device(
        &mut self,
        request: Shape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        let concrete = checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_with_fallback(concrete)?;
        let target = stream;
        let api = CudaRuntime::driver()?;
        let res = (|| -> Result<()> {
            if self.pending {
                umzi_cuda::check_cuda(
                    unsafe { (api.cu_stream_wait_event)(target, self.complete.raw(), 0) },
                    "cuStreamWaitEvent",
                )?;
            }
            self.execute(input, output, target)?;
            self.pending = true;
            self.complete.record(target)?;
            Ok(())
        })();
        if res.is_err()
            && let Some(failure) = drain_failure(target)
        {
            self.pending = true;
            self.warnings.push(failure);
        }
        res
    }

    fn session_info(&self) -> SessionInfo {
        let status = if !self.reduced() {
            CacheStatus::Disabled
        } else {
            match self.plan_cache.status {
                PlanCacheStatus::Disabled => CacheStatus::Disabled,
                PlanCacheStatus::Miss => CacheStatus::Miss,
                PlanCacheStatus::Hit => CacheStatus::Hit,
                PlanCacheStatus::Rebuilt => CacheStatus::Rebuilt,
                PlanCacheStatus::Unavailable => CacheStatus::Unavailable,
            }
        };
        let mut info = SessionInfo {
            cache_status: status,
            prepared_input: None,
            buffer_bytes: [self.weight_bytes as u64, 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if self.shape.n > 0 {
            let fft_bytes = self.fft.as_ref().map_or(0, |f| f.r2c_bytes + f.c2r_bytes);
            info.prepared_input = Some(self.shape.nchw());
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = (self.cudnn_workspace + fft_bytes) as u64;
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                self.shape.rgb_bytes(Self::element_bytes(self.half_io()))
                    * (1 + (SCALE as u64) * (SCALE as u64))
            } else {
                0
            };
            info.startup_device_used_bytes = self.device_used;
            info.shape_setup_ms = self.setup_ms;
        }
        info
    }

    fn cache_message(&self) -> &str {
        &self.plan_cache.diagnostic
    }

    fn kernel_message(&self) -> String {
        let base = if self.mixed() {
            if self.fused_conv {
                "GFISRv2 fused NHWC mixed precision with FP32 Fourier and residuals"
            } else {
                "GFISRv2 NHWC mixed precision with FP32 Fourier and residuals"
            }
        } else if self.half_io() {
            if self.fused_conv {
                "GFISRv2 fused NHWC FP16 with FP32 cuFFT"
            } else {
                "GFISRv2 NHWC FP16 with FP32 cuFFT"
            }
        } else {
            "GFISRv2 FP32 with cuFFT"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        let fft_bytes = self.fft.as_ref().map_or(0, |f| f.r2c_bytes + f.c2r_bytes);
        vec![
            ("cufft_version", i64::from(self.fft_version)),
            ("cufft_workspace_bytes", fft_bytes as i64),
            ("unexact_erf", i64::from(self.unexact_erf)),
            ("timed_plans", i64::from(self.timed_plans)),
            ("plan_workspace_bytes", self.cudnn_workspace as i64),
            ("fused_conv", i64::from(self.fused_conv)),
            (
                "peak_plan_workspace_bytes",
                self.peak_workspace_bytes as i64,
            ),
            ("fp32_accum", i64::from(self.fp32_accum)),
            ("fp32_project_accum", i64::from(self.fp32_project_accum)),
        ]
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        let cudnn_owned = CudnnHandleGuard::create().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let complete = CudaEvent::new(ctx, true).ok()?;
        let timing = [
            CudaEvent::new(ctx, false).ok()?,
            CudaEvent::new(ctx, false).ok()?,
        ];
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            unfused_weights: self.unfused_weights.as_ref().map(Arc::clone),
            weights: self.weights,
            weight_bytes: self.weight_bytes,
            cudnn_owned: Some(cudnn_owned),
            stream,
            complete,
            timing,
            fft_version: self.fft_version,
            fft: None,
            model: self.model.clone(),
            dev_model: self.dev_model.clone(),
            model_path: self.model_path.clone(),
            model_digest: self.model_digest,
            precision: self.precision,
            unexact_erf: self.unexact_erf,
            fused_conv: self.fused_conv,
            fp32_accum: self.fp32_accum,
            fp32_project_accum: self.fp32_project_accum,
            graph: self.graph,
            pending: false,
            workspace_limit: self.workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            cudnn_scratch: DeviceBuffer::empty(ctx),
            initial: DeviceBuffer::empty(ctx),
            state: DeviceBuffer::empty(ctx),
            norm: DeviceBuffer::empty(ctx),
            projected: DeviceBuffer::empty(ctx),
            gated: DeviceBuffer::empty(ctx),
            fft_buf: DeviceBuffer::empty(ctx),
            spectrum: DeviceBuffer::empty(ctx),
            freq_a_buf: DeviceBuffer::empty(ctx),
            freq_b_buf: DeviceBuffer::empty(ctx),
            freq_a_ptr: 0,
            freq_b_ptr: 0,
            shape: Gfisrv2Shape::default(),
            bins: 0,
            fft_scale: 0.0,
            activation_bytes: 0,
            cudnn_workspace: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::GFISRv2.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            legacy_plans: BTreeMap::new(),
            backend_plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

/// Channel count, pixel count and output channel stride of one RMS norm launch.
#[derive(Clone, Copy)]
struct RmsLayout {
    channels: usize,
    pixels: i32,
    out_stride: usize,
}

/// Source filter and channel layout for repacking OIHW weights to KRSC.
#[derive(Clone, Copy)]
struct KrscPack {
    from: Filter,
    cin: usize,
    cout: usize,
    /// Input channel stride of the packed filter.
    to_cin: usize,
    taps: usize,
}
