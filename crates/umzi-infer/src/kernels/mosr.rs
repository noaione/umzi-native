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
    CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC,
};
use umzi_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache,
    CudaRuntime, CudaStream, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, CudnnDescriptor,
    CudnnHandleGuard, DeviceBuffer, JsonPlanChoice, PlanCacheStatus, PlanKeyBuilder, PlanShape,
    PrimaryContext, bind_conv_variant, check_cudnn, device_used_bytes, device_vram_info,
    drain_failure, float_to_half, launch_kernel, memcpy_d_to_d_async, memset_d8_async,
    require_device_memory, restore_cudnn_plan_json, select_fastest_cudnn_plan,
    set_func_max_shared_carveout,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::ConvDims;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const RGB_LANES: usize = 8;
const THREADS: i32 = 256;
const DEFAULT_WORKSPACE_MIB: u64 = 512;
const MAX_WORKSPACE_MIB: u64 = 4096;
const PLAN_SCHEMA: u32 = 5;
const SAVED_PLAN_MARKER: u32 = 0x4d4f;
const SAVED_FALLBACK_MARKER: u32 = 0x4d46;

const fn lanes(count: usize) -> usize {
    (count + 7) & !7
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
/// Upsampler ids beyond 0 (plain pixel shuffle).
enum UpsamplerKind {
    Gps = 1,
    Dys = 2,
}

#[derive(Clone, Copy, Default)]
struct Architecture {
    input_channels: u32,
    output_channels: u32,
    scale: u32,
    blocks: u32,
    dim: u32,
    hidden: u32,
    kernel_size: u32,
    upsampler: u32,
    dysample_groups: u32,
    flags: u32,
}

impl Architecture {
    const fn d(self) -> usize {
        self.dim as usize
    }

    const fn hd(self) -> usize {
        self.hidden as usize
    }

    const fn k(self) -> usize {
        self.kernel_size as usize
    }

    const fn s(self) -> usize {
        self.scale as usize
    }

    const fn groups(self) -> usize {
        self.dysample_groups as usize
    }

    const fn offset_ch(self) -> usize {
        2 * self.groups() * self.s() * self.s()
    }

    const fn gps_ensemble(self) -> usize {
        if self.upsampler == UpsamplerKind::Gps as u32 {
            8
        } else {
            1
        }
    }
}

fn parse_architecture(section: &[u8]) -> Result<Architecture> {
    if section.len() != 40 {
        return Err(InferError::InvalidArgument(
            "Invalid MoSR model metadata size".into(),
        ));
    }
    let mut reader = BinaryReader::new(section);
    let a = Architecture {
        input_channels: reader.read_u32()?,
        output_channels: reader.read_u32()?,
        scale: reader.read_u32()?,
        blocks: reader.read_u32()?,
        dim: reader.read_u32()?,
        hidden: reader.read_u32()?,
        kernel_size: reader.read_u32()?,
        upsampler: reader.read_u32()?,
        dysample_groups: reader.read_u32()?,
        flags: reader.read_u32()?,
    };
    let mut valid = a.input_channels == 3
        && a.output_channels == 3
        && (1..=8).contains(&a.scale)
        && (1..=64).contains(&a.blocks)
        && (16..=256).contains(&a.dim)
        && a.dim.is_multiple_of(8)
        && a.hidden >= a.dim
        && a.hidden <= 4 * a.dim
        && (a.kernel_size % 2) == 1
        && (1..=31).contains(&a.kernel_size)
        && a.upsampler <= UpsamplerKind::Dys as u32
        && a.flags == 0;
    if a.upsampler == UpsamplerKind::Dys as u32 {
        valid = valid
            && a.scale >= 2
            && a.dysample_groups > 0
            && a.dim.is_multiple_of(a.dysample_groups);
    } else {
        valid = valid && a.dysample_groups == 0;
    }
    if !valid {
        return Err(InferError::InvalidArgument(
            "Unsupported MoSR model architecture".into(),
        ));
    }
    Ok(a)
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct MosrShape {
    n: i32,
    h: i32,
    w: i32,
}

impl MosrShape {
    const fn pixels(self) -> usize {
        (self.n as usize) * (self.h as usize) * (self.w as usize)
    }

    const fn rgb_bytes(self, fp16: bool) -> u64 {
        (self.pixels() as u64) * 3 * if fp16 { 2 } else { 4 }
    }

    const fn nchw(self) -> Shape {
        Shape::nchw(self.n as u32, 3, self.h as u32, self.w as u32)
    }
}

#[derive(Clone, Copy, Default)]
struct Filter {
    cin: usize,
    cout: usize,
    k: usize,
    weight: usize,
    bias: usize,
}

#[derive(Clone, Copy, Default)]
struct GatedBlock {
    norm_weight: usize,
    norm_bias: usize,
    fc1: Filter,
    dw: Filter,
    fc2: Filter,
}

#[derive(Clone, Copy)]
struct NetworkEntry {
    offset: usize,
    count: usize,
    is_conv: bool,
    cin: usize,
    cout: usize,
    k: usize,
}

#[derive(Clone, Default)]
struct Network {
    entries: Vec<NetworkEntry>,
    stem: Filter,
    tail0: Filter,
    tail1: Filter,
    tail2: Filter,
    sc0: Filter,
    sc1: Filter,
    sc11: Filter,
    upsample_conv: Filter,
    dys_offset: Filter,
    dys_scope: Filter,
    dys_end: Filter,
    blocks: Vec<GatedBlock>,
    bytes: usize,
}

impl Network {
    fn take(&mut self, size: usize) -> usize {
        let offset = (self.bytes + 255) & !255;
        self.bytes = offset + size;
        offset
    }

    fn take_vec(&mut self, count: usize) -> usize {
        let off = self.take(count * 4);
        self.entries.push(NetworkEntry {
            offset: off,
            count,
            is_conv: false,
            cin: 0,
            cout: 0,
            k: 0,
        });
        off
    }

    fn conv(
        &mut self,
        nhwc_half: bool,
        cin: usize,
        cout: usize,
        k: usize,
        has_bias: bool,
    ) -> Filter {
        let elem = if nhwc_half { 2 } else { 4 };
        let w_count = cout * cin * k * k;
        let w_off = self.take(w_count * elem);
        self.entries.push(NetworkEntry {
            offset: w_off,
            count: w_count,
            is_conv: true,
            cin,
            cout,
            k,
        });
        let b_off = if has_bias { self.take_vec(cout) } else { 0 };
        Filter {
            cin,
            cout,
            k,
            weight: w_off,
            bias: b_off,
        }
    }

    fn conv_dw(&mut self, dim: usize, k: usize) -> Filter {
        let w_off = self.take_vec(dim * k * k);
        let b_off = self.take_vec(dim);
        Filter {
            cin: dim,
            cout: dim,
            k,
            weight: w_off,
            bias: b_off,
        }
    }

    fn build(arch: Architecture, nhwc_half: bool, fused_gate: bool, fold_gps: bool) -> Self {
        let mut net = Self::default();
        let d = arch.d();
        let hd = arch.hd();
        let k = arch.k();
        let s = arch.s();
        let rgb_in = if nhwc_half { RGB_LANES } else { 3 };
        let fc1_out = if nhwc_half { lanes(2 * hd) } else { 2 * hd };
        let fc2_in = if nhwc_half {
            if fused_gate {
                (hd + 15) & !15
            } else {
                lanes(hd)
            }
        } else {
            hd
        };
        net.stem = net.conv(nhwc_half, rgb_in, d, 3, true);
        let num_blocks = arch.blocks as usize;
        net.blocks.reserve(num_blocks);
        for _ in 0..num_blocks {
            let norm_weight = net.take_vec(d);
            let norm_bias = net.take_vec(d);
            let fc1 = net.conv(nhwc_half, d, fc1_out, 3, true);
            let dw = net.conv_dw(d, k);
            let fc2 = net.conv(nhwc_half, fc2_in, d, 3, true);
            net.blocks.push(GatedBlock {
                norm_weight,
                norm_bias,
                fc1,
                dw,
                fc2,
            });
        }
        net.tail0 = net.conv(nhwc_half, d, 2 * d, 3, true);
        net.tail1 = net.conv(nhwc_half, 2 * d, d, 3, true);
        net.tail2 = net.conv(nhwc_half, d, d, 1, true);
        net.sc0 = net.conv(nhwc_half, rgb_in, d, 3, true);
        net.sc1 = net.conv(nhwc_half, d, d, 3, true);
        net.sc11 = net.conv(nhwc_half, rgb_in, d, 1, true);
        if arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = arch.offset_ch();
            let off_lanes = if nhwc_half { lanes(off_ch) } else { off_ch };
            let end_out = if nhwc_half { RGB_LANES } else { 3 };
            net.dys_offset = net.conv(nhwc_half, d, off_lanes, 1, true);
            net.dys_scope = net.conv(nhwc_half, d, off_lanes, 1, false);
            net.dys_end = net.conv(nhwc_half, d, end_out, 1, true);
        } else {
            let real_out = 3 * s * s * if fold_gps { 1 } else { arch.gps_ensemble() };
            let up_lanes = if nhwc_half { lanes(real_out) } else { real_out };
            net.upsample_conv = net.conv(nhwc_half, d, up_lanes, 3, true);
        }
        net
    }
}

fn checked_half(val: f32) -> Result<u16> {
    let h = float_to_half(val);
    if (h & 0x7fff) >= 0x7c00 {
        return Err(InferError::InvalidArgument(
            "MoSR weight exceeds the finite FP16 range".into(),
        ));
    }
    Ok(h)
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

fn pack_fused_fc1(
    dst_w: &mut [u8],
    dst_b: &mut [u8],
    src_w: &[u8],
    src_b: &[u8],
    dim: usize,
    hidden: usize,
) -> Result<()> {
    let plain = hidden - dim;
    for i in 0..plain {
        write_f32(dst_b, i, read_f32(src_b, i));
    }
    for i in 0..plain {
        write_f32(dst_b, plain + i, read_f32(src_b, hidden + i));
    }
    for i in 0..dim {
        write_f32(dst_b, 2 * plain + i, read_f32(src_b, hidden + plain + i));
    }
    for i in 0..dim {
        write_f32(dst_b, 2 * plain + dim + i, read_f32(src_b, plain + i));
    }

    let orig_out = |row: usize| -> usize {
        if row < plain {
            row
        } else if row < 2 * plain {
            hidden + (row - plain)
        } else if row < 2 * plain + dim {
            hidden + plain + (row - 2 * plain)
        } else {
            plain + (row - 2 * plain - dim)
        }
    };

    let cout = 2 * hidden;
    let mut stage = 0usize;
    for ks in 0..(dim / 16) {
        for dy in 0..3 {
            let stage_base = stage * (3 * cout * 16);
            for dx in 0..3 {
                let tap = dy * 3 + dx;
                let tap_base = stage_base + dx * (cout * 16);
                for row in 0..cout {
                    let co = orig_out(row);
                    let mask = (row >> 2) & 1;
                    for chunk in 0..2 {
                        let d = tap_base + (row * 2 + (chunk ^ mask)) * 8;
                        for hi in 0..8 {
                            let ci = ks * 16 + chunk * 8 + hi;
                            let h = checked_half(read_f32(src_w, (co * dim + ci) * 9 + tap))?;
                            write_u16(dst_w, d + hi, h);
                        }
                    }
                }
            }
            stage += 1;
        }
    }
    Ok(())
}

fn pack_fused_fc2(dst_w: &mut [u8], src_w: &[u8], dim: usize, hidden: usize) -> Result<()> {
    let ks_slices = hidden.div_ceil(16);
    let mut stage = 0usize;
    for ks in 0..ks_slices {
        for dy in 0..3 {
            let stage_base = stage * (3 * dim * 16);
            for dx in 0..3 {
                let tap = dy * 3 + dx;
                let tap_base = stage_base + dx * (dim * 16);
                for row in 0..dim {
                    let mask = (row >> 2) & 1;
                    for chunk in 0..2 {
                        let d = tap_base + (row * 2 + (chunk ^ mask)) * 8;
                        for hi in 0..8 {
                            let ci = ks * 16 + chunk * 8 + hi;
                            let h = if ci < hidden {
                                checked_half(read_f32(src_w, (row * hidden + ci) * 9 + tap))?
                            } else {
                                0
                            };
                            write_u16(dst_w, d + hi, h);
                        }
                    }
                }
            }
            stage += 1;
        }
    }
    Ok(())
}

fn pack_half_weights(
    src: &Network,
    dst: &Network,
    raw: &[u8],
    fused_gate: bool,
    fold_gps: bool,
    dim: usize,
    hidden: usize,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; dst.bytes];
    let mut skip_offsets = Vec::new();

    if fused_gate {
        for b in 0..src.blocks.len() {
            let sb = &src.blocks[b];
            let db = &dst.blocks[b];
            let (dst_w, dst_b) = {
                let b_len = db.fc1.cout * 4;
                let w_off = db.fc1.weight;
                let b_off = db.fc1.bias;
                // fc1 bias comes immediately after fc1 weight (with alignment), so split safely.
                assert!(b_off >= w_off + 2 * db.fc1.cout * db.fc1.cin * 9);
                let (head, tail) = out.split_at_mut(b_off);
                pack_fused_fc1(
                    &mut head[w_off..],
                    &mut tail[..b_len],
                    &raw[sb.fc1.weight..],
                    &raw[sb.fc1.bias..],
                    dim,
                    hidden,
                )?;
                (w_off, b_off)
            };
            let _ = (dst_w, dst_b);
            pack_fused_fc2(
                &mut out[db.fc2.weight..],
                &raw[sb.fc2.weight..],
                dim,
                hidden,
            )?;
            let fc2_b_bytes = dim * 4;
            out[db.fc2.bias..db.fc2.bias + fc2_b_bytes]
                .copy_from_slice(&raw[sb.fc2.bias..sb.fc2.bias + fc2_b_bytes]);
            skip_offsets.push(sb.fc1.weight);
            skip_offsets.push(sb.fc1.bias);
            skip_offsets.push(sb.fc2.weight);
            skip_offsets.push(sb.fc2.bias);
        }
    }

    if fold_gps {
        let su = &src.upsample_conv;
        let du = &dst.upsample_conv;
        let ens = 8usize;
        let plane = su.cout / ens;
        let inv = 1.0f64 / (ens as f64);
        let src_w = &raw[su.weight..];
        let src_b = &raw[su.bias..];
        for c in 0..plane {
            let mut b_acc = 0.0f64;
            for k in 0..ens {
                b_acc += f64::from(read_f32(src_b, k * plane + c));
            }
            write_f32(&mut out[du.bias..], c, (b_acc * inv) as f32);
            for tap in 0..9 {
                for i in 0..dim {
                    let mut w_acc = 0.0f64;
                    for k in 0..ens {
                        let o = k * plane + c;
                        w_acc += f64::from(read_f32(src_w, (o * dim + i) * 9 + tap));
                    }
                    let h = checked_half((w_acc * inv) as f32)?;
                    write_u16(&mut out[du.weight..], (c * 9 + tap) * du.cin + i, h);
                }
            }
        }
        skip_offsets.push(su.weight);
        skip_offsets.push(su.bias);
    }

    for idx in 0..src.entries.len() {
        let s = &src.entries[idx];
        if skip_offsets.contains(&s.offset) {
            continue;
        }
        let d = &dst.entries[idx];
        let in_f = &raw[s.offset..];
        if !s.is_conv {
            let nbytes = s.count * 4;
            out[d.offset..d.offset + nbytes].copy_from_slice(&in_f[..nbytes]);
            continue;
        }
        let dst_h = &mut out[d.offset..];
        let taps = s.k * s.k;
        for o in 0..s.cout {
            for tap in 0..taps {
                for i in 0..s.cin {
                    let val = read_f32(in_f, ((o * s.cin + i) * taps) + tap);
                    let h = checked_half(val)?;
                    write_u16(dst_h, (o * taps + tap) * d.cin + i, h);
                }
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KernelFn {
    CopyNchwF32 = 0,
    PlainGateNchwF32 = 2,
    DwGateNchwF32 = 3,
    DwGateNchwF32K7 = 4,
    DwGateNchwF32K17 = 5,
    BiasNormNchwF32 = 6,
    MishResidualNormNchwF32 = 7,
    MishBiasResidualNchwF32 = 8,
    MishBiasInplaceNchwF32 = 9,
    CombineBodyShortcutNchwF32 = 10,
    GpsShuffleNchwF32 = 11,
    DysampleNchwF32 = 12,
    AddBiasNchwF32 = 13,
    PackRgbNhwcF32 = 14,
    PackRgbNhwcF16 = 15,
    PlainGateNhwc = 17,
    PlainGateNhwcVec8 = 18,
    DwGateNhwc = 19,
    DwGateNhwc8chK7 = 20,
    DwGateNhwc8chK17 = 21,
    BiasNormNhwc = 22,
    MishResidualNormNhwc = 23,
    MishBiasResidualNhwc = 24,
    MishBiasInplaceNhwc = 25,
    AddBiasNhwc = 26,
    CombineBodyShortcutNhwc = 27,
    GpsShuffleNhwcF32 = 28,
    GpsShuffleNhwcF16 = 29,
    DysampleNhwc = 30,
    UnpackRgbNhwcF32 = 31,
    UnpackRgbNhwcF16 = 32,
    FillNoiseF16 = 33,
    FillNoiseF32 = 34,
    MosrExpandGateFp16 = 35,
    MosrExpandGateMixed = 36,
    MosrExpandGateD48Fp16 = 37,
    MosrExpandGateD48Mixed = 38,
    MosrDwGatePlanarK7F16 = 39,
    MosrDwGatePlanarK7F32 = 40,
    MosrDwGatePlanarK17F16 = 41,
    MosrDwGatePlanarK17F32 = 42,
    MosrProjectResNormFp16 = 43,
    MosrProjectResFp16 = 44,
    MosrProjectResNormMixed = 45,
    MosrProjectResMixed = 46,
    MosrProjectResNormD48Fp16 = 47,
    MosrProjectResD48Fp16 = 48,
    MosrProjectResNormD48Mixed = 49,
    MosrProjectResD48Mixed = 50,
}

const KERNEL_NAMES: [&str; 51] = [
    "copy_nchw_f32",
    "layer_norm_nchw_f32",
    "plain_gate_nchw_f32",
    "dw_gate_nchw_f32",
    "dw_gate_nchw_f32_k7",
    "dw_gate_nchw_f32_k17",
    "bias_norm_nchw_f32",
    "mish_residual_norm_nchw_f32",
    "mish_bias_residual_nchw_f32",
    "mish_bias_inplace_nchw_f32",
    "combine_body_shortcut_nchw_f32",
    "gps_shuffle_nchw_f32",
    "dysample_nchw_f32",
    "add_bias_nchw_f32",
    "pack_rgb_nhwc_f32",
    "pack_rgb_nhwc_f16",
    "layer_norm_nhwc",
    "plain_gate_nhwc",
    "plain_gate_nhwc_vec8",
    "dw_gate_nhwc",
    "dw_gate_nhwc_8ch_k7",
    "dw_gate_nhwc_8ch_k17",
    "bias_norm_nhwc",
    "mish_residual_norm_nhwc",
    "mish_bias_residual_nhwc",
    "mish_bias_inplace_nhwc",
    "add_bias_nhwc",
    "combine_body_shortcut_nhwc",
    "gps_shuffle_nhwc_f32",
    "gps_shuffle_nhwc_f16",
    "dysample_nhwc",
    "unpack_rgb_nhwc_f32",
    "unpack_rgb_nhwc_f16",
    "fill_noise_f16",
    "fill_noise_f32",
    "mosr_expand_gate_fp16",
    "mosr_expand_gate_mixed",
    "mosr_expand_gate_d48_fp16",
    "mosr_expand_gate_d48_mixed",
    "mosr_dw_gate_planar_k7_f16",
    "mosr_dw_gate_planar_k7_f32",
    "mosr_dw_gate_planar_k17_f16",
    "mosr_dw_gate_planar_k17_f32",
    "mosr_project_res_norm_fp16",
    "mosr_project_res_fp16",
    "mosr_project_res_norm_mixed",
    "mosr_project_res_mixed",
    "mosr_project_res_norm_d48_fp16",
    "mosr_project_res_d48_fp16",
    "mosr_project_res_norm_d48_mixed",
    "mosr_project_res_d48_mixed",
];

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    functions: [CUfunction; 51],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

unsafe impl Send for SharedResources {}
unsafe impl Sync for SharedResources {}

pub struct MosrSession {
    shared: Arc<SharedResources>,
    weights: CUdeviceptr,
    cudnn_owned: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    timing: [CudaEvent; 2],
    arch: Architecture,
    device_model: Network,
    fp16: bool,
    fp32: bool,
    graph: bool,
    pending: bool,
    fused_gate: bool,
    dw_fp16: bool,
    fold_gps: bool,
    workspace_limit: u64,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    arena: DeviceBuffer,
    rgb_buf: CUdeviceptr,
    state: CUdeviceptr,
    norm_out: CUdeviceptr,
    projected: CUdeviceptr,
    gated: CUdeviceptr,
    upsample_buf: CUdeviceptr,
    dys_off_buf: CUdeviceptr,
    dys_scp_buf: CUdeviceptr,
    dys_smp_buf: CUdeviceptr,
    dys_end_buf: CUdeviceptr,
    shape: MosrShape,
    activation_bytes: usize,
    workspace_bytes: usize,
    peak_workspace_bytes: usize,
    timed_plans: i32,
    fp16_fallback_plans: i32,
    setup_ms: [f64; 4],
    device_used: [u64; 4],
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    plan_key: Digest,
    cache_environment_error: String,
    plan_cache: CudaPlanCache,
    warnings: Vec<String>,
    plans: BTreeMap<PlanShape, CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 4], CudnnDescriptor>,
}

impl MosrSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported MoSR model payload version".into(),
            ));
        }
        let arch = parse_architecture(package.section(1))?;
        if package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument("Invalid MoSR metadata".into()));
        }
        let model = Network::build(arch, false, false, false);
        let data = package.section(3);
        if !package.section(2).is_empty() || data.len() != model.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid MoSR weight layout".into(),
            ));
        }
        let fp32 = options.precision == Precision::Fp32;
        let fp16 = options.precision == Precision::Fp16;

        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        let mut fused_gate_option = true;
        let mut dw_fp16_option = true;
        let mut fold_gps_option = false;
        let mut seen_workspace = false;
        let mut seen_fused = false;
        let mut seen_dw_fp16 = false;
        let mut seen_fold_gps = false;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "workspace_mib" => {
                    if seen_workspace {
                        return Err(InferError::InvalidArgument(
                            "Duplicate MoSR option: workspace_mib".into(),
                        ));
                    }
                    if value < 0 || (value as u64) > MAX_WORKSPACE_MIB {
                        return Err(InferError::InvalidArgument(
                            "MoSR option workspace_mib must be between 0 and 4096".into(),
                        ));
                    }
                    workspace_limit = (value as u64) << 20;
                    seen_workspace = true;
                }
                "fused_gate" => {
                    if seen_fused {
                        return Err(InferError::InvalidArgument(
                            "Duplicate MoSR option: fused_gate".into(),
                        ));
                    }
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "MoSR option fused_gate must be 0 or 1".into(),
                        ));
                    }
                    fused_gate_option = value != 0;
                    seen_fused = true;
                }
                "dw_fp16" => {
                    if seen_dw_fp16 {
                        return Err(InferError::InvalidArgument(
                            "Duplicate MoSR option: dw_fp16".into(),
                        ));
                    }
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "MoSR option dw_fp16 must be 0 or 1".into(),
                        ));
                    }
                    dw_fp16_option = value != 0;
                    seen_dw_fp16 = true;
                }
                "fold_gps" => {
                    if seen_fold_gps {
                        return Err(InferError::InvalidArgument(
                            "Duplicate MoSR option: fold_gps".into(),
                        ));
                    }
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "MoSR option fold_gps must be 0 or 1".into(),
                        ));
                    }
                    fold_gps_option = value != 0;
                    seen_fold_gps = true;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown MoSR option: {name} (expected workspace_mib, fused_gate, dw_fp16, or fold_gps)"
                    )));
                }
            }
        }

        let fused_gate = !fp32
            && fused_gate_option
            && ((arch.d() == 64 && arch.hd() == 96) || (arch.d() == 48 && arch.hd() == 72))
            && (arch.k() == 7 || arch.k() == 17);
        let dw_fp16 = fp16 && dw_fp16_option && fused_gate;
        let fold_gps = !fp32 && fold_gps_option && arch.upsampler == UpsamplerKind::Gps as u32;
        let device_model = Network::build(arch, !fp32, fused_gate, fold_gps);

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::MoSR);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 51];
        for (i, name) in KERNEL_NAMES.iter().enumerate() {
            functions[i] = module.function(name)?;
        }
        for k in [
            KernelFn::MosrExpandGateFp16,
            KernelFn::MosrExpandGateMixed,
            KernelFn::MosrExpandGateD48Fp16,
            KernelFn::MosrExpandGateD48Mixed,
            KernelFn::MosrProjectResNormFp16,
            KernelFn::MosrProjectResFp16,
            KernelFn::MosrProjectResNormMixed,
            KernelFn::MosrProjectResMixed,
            KernelFn::MosrProjectResNormD48Fp16,
            KernelFn::MosrProjectResD48Fp16,
            KernelFn::MosrProjectResNormD48Mixed,
            KernelFn::MosrProjectResD48Mixed,
            KernelFn::MosrDwGatePlanarK7F16,
            KernelFn::MosrDwGatePlanarK7F32,
            KernelFn::MosrDwGatePlanarK17F16,
            KernelFn::MosrDwGatePlanarK17F32,
            KernelFn::BiasNormNchwF32,
            KernelFn::MishResidualNormNchwF32,
        ] {
            set_func_max_shared_carveout(functions[k as usize])?;
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;

        let dev_weights = if fp32 {
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                data.len(),
                "MoSR FP32 weights",
            )?;
            buf.upload(data)?;
            buf
        } else {
            let packed = pack_half_weights(
                &model,
                &device_model,
                data,
                fused_gate,
                fold_gps,
                arch.d(),
                arch.hd(),
            )?;
            let buf = DeviceBuffer::alloc(
                primary.context,
                primary.device,
                packed.len(),
                "MoSR FP16 weights",
            )?;
            buf.upload(&packed)?;
            buf
        };
        let weights_ptr = dev_weights.as_ptr();

        let (cache_environment, cache_environment_error) = if let Some(dir) = &options.cache_dir
            && !dir.as_os_str().is_empty()
        {
            let mode: u32 = if fp32 {
                2
            } else if fp16 {
                1
            } else {
                0
            };
            match PlanKeyBuilder::new(
                ModelFamily::MoSR.id(),
                PLAN_SCHEMA,
                &package.digest,
                image,
                primary.device,
            ) {
                Ok(key) => (
                    key.u32(mode)
                        .u32(u32::from(fused_gate) | (u32::from(fold_gps) << 1))
                        .u64(workspace_limit)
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
            weights: weights_ptr,
            cudnn_owned: None,
            stream,
            complete,
            timing,
            arch,
            device_model,
            fp16,
            fp32,
            graph: options.enable_cuda_graph,
            pending: false,
            fused_gate,
            dw_fp16,
            fold_gps,
            workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx),
            rgb_buf: 0,
            state: 0,
            norm_out: 0,
            projected: 0,
            gated: 0,
            upsample_buf: 0,
            dys_off_buf: 0,
            dys_scp_buf: 0,
            dys_smp_buf: 0,
            dys_end_buf: 0,
            shape: MosrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            fp16_fallback_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: options
                .cache_dir
                .clone()
                .filter(|p| !p.as_os_str().is_empty()),
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::MoSR.id(), PLAN_SCHEMA, true),
            warnings: Vec::new(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    fn checked_shape(&self, req: Shape) -> Result<MosrShape> {
        let d = req.dimensions;
        let n = d[0];
        let h = d[2];
        let w = d[3];
        if req.rank != 4
            || d[1] != 3
            || n == 0
            || h == 0
            || w == 0
            || n > 4096
            || h > 65536
            || w > 65536
        {
            return Err(InferError::InvalidArgument(
                "MoSR requires positive RGB NCHW dimensions within native indexing limits".into(),
            ));
        }
        let max_ch = (2 * self.arch.hd())
            .max(3 * self.arch.s() * self.arch.s() * self.arch.gps_ensemble())
            .max(self.arch.d() * self.arch.s() * self.arch.s());
        let total = u64::from(n) * u64::from(h) * u64::from(w) * (max_ch as u64);
        if total > (i32::MAX as u64) - (THREADS as u64) {
            return Err(InferError::InvalidArgument(
                "Requested MoSR shape exceeds native tensor indexing limits".into(),
            ));
        }
        Ok(MosrShape {
            n: n as i32,
            h: h as i32,
            w: w as i32,
        })
    }

    fn arena_channels(&self) -> usize {
        let d = self.arch.d();
        let hd = self.arch.hd();
        let s = self.arch.s();
        let rgb_ch = if self.fp32 { 3 } else { RGB_LANES };
        let proj_ch = if self.fp32 { 2 * hd } else { lanes(2 * hd) };
        let gated_ch = if self.fp32 { hd } else { lanes(hd) };
        let scratch_ch = if self.fused_gate {
            hd + 2 * d
        } else {
            proj_ch + gated_ch
        };
        let body_ch = rgb_ch + d + d + scratch_ch;
        let up_ch = if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = if self.fp32 {
                self.arch.offset_ch()
            } else {
                lanes(self.arch.offset_ch())
            };
            let end_ch = (if self.fp32 { 3 } else { RGB_LANES }) * s * s;
            d + (2 * off_ch).max(end_ch) + d * s * s
        } else {
            let up_ens = if self.fold_gps {
                1
            } else {
                self.arch.gps_ensemble()
            };
            let raw_up = 3 * s * s * up_ens;
            d + if self.fp32 { raw_up } else { lanes(raw_up) }
        };
        body_ch.max(up_ch)
    }

    fn cudnn_raw(&self) -> umzi_cuda::sys::cudnn::CudnnHandle {
        self.cudnn_owned
            .as_ref()
            .or(self.shared.cudnn_shared.as_ref())
            .expect("cuDNN handle initialized")
            .raw()
    }

    fn bind_stream(&self, stream: CUstream) -> Result<()> {
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.set_stream)(self.cudnn_raw(), stream) },
            "cudnnSetStream",
        )?;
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
        self.variants.clear();
        self.plans.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::MoSR.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.scratch = DeviceBuffer::empty(ctx);
        self.arena = DeviceBuffer::empty(ctx);
        self.rgb_buf = 0;
        self.state = 0;
        self.norm_out = 0;
        self.projected = 0;
        self.gated = 0;
        self.upsample_buf = 0;
        self.dys_off_buf = 0;
        self.dys_scp_buf = 0;
        self.dys_smp_buf = 0;
        self.dys_end_buf = 0;
        self.shape = MosrShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.peak_workspace_bytes = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
        self.timed_plans = 0;
        self.fp16_fallback_plans = 0;
    }

    const fn shape_key(h: i32, w: i32, cin: usize, cout: usize, k: usize) -> PlanShape {
        [h, w, cin as i32, cout as i32, k as i32]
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
        self.plan_cache.open(dir, "mosr", &self.plan_key);
    }

    fn make_plan(
        &mut self,
        dims: ConvDims,
        k: usize,
        in_buf: CUdeviceptr,
        out_buf: CUdeviceptr,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;

        let key = Self::shape_key(h, w, cin, cout, k);
        if self.plans.contains_key(&key) {
            return Ok(());
        }
        let limit = self.workspace_limit as usize;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let weight_buf = self.weights;

        if let Some(choice) = self.plan_cache.json_plans.get(&key)
            && (choice.math == SAVED_PLAN_MARKER
                || (self.fp16 && choice.math == SAVED_FALLBACK_MARKER))
        {
            let before = self.scratch.len();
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
                &mut self.scratch,
            )? {
                self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
                if self.scratch.len() > before {
                    self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
                }
                if choice.math == SAVED_FALLBACK_MARKER {
                    self.fp16_fallback_plans += 1;
                }
                self.workspace_bytes = self.workspace_bytes.max(workspace);
                self.plans.insert(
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

        let io_type = if self.fp32 {
            CUDNN_DATA_FLOAT
        } else {
            CUDNN_DATA_HALF
        };
        let layout = if self.fp32 {
            CUDNN_TENSOR_NCHW
        } else {
            CUDNN_TENSOR_NHWC
        };
        let mut half_compute = self.fp16;
        let mut graph = CudnnConvGraph::new(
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
                fp16_compute: half_compute,
                layout,
                fused_silu: false,
                float_silu_bias: false,
            },
        )?;
        let mut candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
        if candidates.is_empty() && half_compute {
            half_compute = false;
            graph = CudnnConvGraph::new(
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
                    fp16_compute: false,
                    layout,
                    fused_silu: false,
                    float_silu_bias: false,
                },
            )?;
            candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
            self.fp16_fallback_plans += 1;
        }
        self.plan_cache.record_tuning();

        let before = self.scratch.len();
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
            &mut self.scratch,
        )?;
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch.len());
        if self.scratch.len() > before {
            self.device_used[1] = self.device_used[1].max(device_used_bytes()?);
        }

        let Some((plan, workspace, _)) = selected else {
            return Err(InferError::InvalidArgument(format!(
                "No cuDNN convolution for MoSR {cin} to {cout} ({k}x{k}) within the workspace limit"
            )));
        };

        self.workspace_bytes = self.workspace_bytes.max(workspace);
        self.timed_plans += 1;
        if let Some(json) = CudnnConvGraph::plan_json(&plan)
            && !json.is_empty()
        {
            let marker = if half_compute == self.fp16 {
                SAVED_PLAN_MARKER
            } else {
                SAVED_FALLBACK_MARKER
            };
            self.plan_cache.json_plans.insert(
                key,
                JsonPlanChoice {
                    math: marker,
                    workspace: workspace as u64,
                    json,
                },
            );
        }
        self.plans.insert(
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
        let in_bytes = self.shape.rgb_bytes(self.fp16) as usize;
        let s = self.arch.s();
        let out_bytes = in_bytes * s * s;
        let needed = (if self.stage_out.as_ptr() == 0 {
            out_bytes
        } else {
            0
        }) + (if self.stage_in.as_ptr() == 0 {
            in_bytes
        } else {
            0
        });
        require_device_memory(needed, "MoSR staging buffers", dev)?;
        if self.stage_out.as_ptr() == 0 {
            self.stage_out = DeviceBuffer::alloc(ctx, dev, out_bytes, "MoSR staging output")?;
        }
        if self.stage_in.as_ptr() == 0 {
            self.stage_in = DeviceBuffer::alloc(ctx, dev, in_bytes, "MoSR staging input")?;
        }
        Ok(())
    }

    fn prepare(&mut self, requested: MosrShape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();
        let res = self.prepare_inner(requested);
        if res.is_err() {
            let _ = self.stream.synchronize();
            self.release_shape();
        }
        res
    }

    fn prepare_inner(&mut self, requested: MosrShape) -> Result<()> {
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;

        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        self.shape = requested;
        let pixels = requested.pixels();
        let elem = if self.fp32 { 4 } else { 2 };
        let d = self.arch.d();
        let hd = self.arch.hd();
        let s = self.arch.s();
        let rgb_ch = if self.fp32 { 3 } else { RGB_LANES };
        let proj_ch = if self.fp32 { 2 * hd } else { lanes(2 * hd) };
        let gated_ch = if self.fp32 { hd } else { lanes(hd) };
        let scratch_ch = if self.fused_gate {
            hd + 2 * d
        } else {
            proj_ch + gated_ch
        };
        let tail_proj_ch = if self.fused_gate { 2 * d } else { proj_ch };
        let total_ch = self.arena_channels();
        let activation_bytes = pixels * total_ch * elem;
        let stage_bytes = if self.graph {
            (requested.rgb_bytes(self.fp16) as usize) * (1 + s * s)
        } else {
            0
        };
        require_device_memory(activation_bytes + stage_bytes, "MoSR shape buffers", dev)?;
        self.arena = DeviceBuffer::alloc(ctx, dev, activation_bytes, "MoSR arena buffer")?;
        self.activation_bytes = activation_bytes;

        let arena_ptr = self.arena.as_ptr();
        self.state = arena_ptr;
        self.norm_out = self.state + (pixels * d * elem) as u64;
        self.projected = self.norm_out + (pixels * d * elem) as u64;
        self.gated = self.projected + (pixels * tail_proj_ch * elem) as u64;
        self.rgb_buf = self.projected + (pixels * scratch_ch * elem) as u64;
        self.upsample_buf = self.state + (pixels * d * elem) as u64;

        if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = if self.fp32 {
                self.arch.offset_ch()
            } else {
                lanes(self.arch.offset_ch())
            };
            let end_ch = (if self.fp32 { 3 } else { RGB_LANES }) * s * s;
            let off_bytes = (pixels * off_ch * elem) as u64;
            let off_region = (pixels * (2 * off_ch).max(end_ch) * elem) as u64;
            self.dys_off_buf = self.state + (pixels * d * elem) as u64;
            self.dys_scp_buf = self.dys_off_buf + off_bytes;
            self.dys_smp_buf = self.dys_off_buf + off_region;
            self.dys_end_buf = self.dys_off_buf;
        }
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let stream_raw = self.stream.raw();
        self.bind_stream(stream_raw)?;
        let mut a_ptr = arena_ptr;
        let noise_count = (pixels * total_ch) as i32;
        self.elementwise(
            stream_raw,
            if self.fp32 {
                KernelFn::FillNoiseF32
            } else {
                KernelFn::FillNoiseF16
            },
            noise_count,
            &mut [(&mut a_ptr as *mut u64).cast()],
        )?;

        self.load_plan_cache();
        let h = self.shape.h;
        let w = self.shape.w;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: rgb_ch,
                cout: d,
            },
            3,
            self.rgb_buf,
            self.state,
        )?;
        if !self.fused_gate {
            self.make_plan(
                ConvDims {
                    h,
                    w,
                    cin: d,
                    cout: proj_ch,
                },
                3,
                self.norm_out,
                self.projected,
            )?;
            self.make_plan(
                ConvDims {
                    h,
                    w,
                    cin: gated_ch,
                    cout: d,
                },
                3,
                self.gated,
                self.norm_out,
            )?;
        }
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: d,
                cout: 2 * d,
            },
            3,
            self.state,
            self.projected,
        )?;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: 2 * d,
                cout: d,
            },
            3,
            self.projected,
            self.gated,
        )?;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: d,
                cout: d,
            },
            1,
            self.gated,
            self.state,
        )?;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: d,
                cout: d,
            },
            3,
            self.norm_out,
            self.gated,
        )?;
        self.make_plan(
            ConvDims {
                h,
                w,
                cin: rgb_ch,
                cout: d,
            },
            1,
            self.rgb_buf,
            self.projected,
        )?;
        if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let off_ch = if self.fp32 {
                self.arch.offset_ch()
            } else {
                lanes(self.arch.offset_ch())
            };
            let end_out = if self.fp32 { 3 } else { RGB_LANES };
            self.make_plan(
                ConvDims {
                    h,
                    w,
                    cin: d,
                    cout: off_ch,
                },
                1,
                self.state,
                self.dys_off_buf,
            )?;
            self.make_plan(
                ConvDims {
                    h: (s as i32) * h,
                    w: (s as i32) * w,
                    cin: d,
                    cout: end_out,
                },
                1,
                self.dys_smp_buf,
                self.dys_end_buf,
            )?;
        } else {
            let up_ens = if self.fold_gps {
                1
            } else {
                self.arch.gps_ensemble()
            };
            let up_raw = 3 * s * s * up_ens;
            let up_ch = if self.fp32 { up_raw } else { lanes(up_raw) };
            self.make_plan(
                ConvDims {
                    h,
                    w,
                    cin: d,
                    cout: up_ch,
                },
                3,
                self.state,
                self.upsample_buf,
            )?;
        }

        self.stream.synchronize()?;
        self.device_used[2] = device_used_bytes()?;
        self.scratch = DeviceBuffer::empty(ctx);
        if self.workspace_bytes > 0
            && !self
                .scratch
                .ensure_scratch(stream_raw, self.workspace_bytes)?
        {
            return Err(InferError::Cuda(CudaError::OutOfMemory {
                operation: "MoSR cuDNN workspace",
            }));
        }
        let plan_key = self.plan_key;
        self.plan_cache.save(&plan_key);
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        if self.graph {
            let t2 = Instant::now();
            self.ensure_staging()?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            memset_d8_async(
                st_in,
                0,
                requested.rgb_bytes(self.fp16) as usize,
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

    fn launch(
        &self,
        stream: CUstream,
        kernel: KernelFn,
        count: i32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let grid_x = ((count + THREADS - 1) / THREADS) as u32;
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (grid_x, 1, 1),
            (THREADS as u32, 1, 1),
            0,
            params,
        )?;
        Ok(())
    }

    fn elementwise(
        &self,
        stream: CUstream,
        kernel: KernelFn,
        count: i32,
        prefix: &mut [*mut c_void],
    ) -> Result<()> {
        let mut cnt = count;
        let mut params = Vec::with_capacity(prefix.len() + 1);
        params.extend_from_slice(prefix);
        params.push((&mut cnt as *mut i32).cast());
        self.launch(stream, kernel, count, &mut params)
    }

    fn conv(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        h: i32,
        w: i32,
        filter: Filter,
    ) -> Result<()> {
        let key = Self::shape_key(h, w, filter.cin, filter.cout, filter.k);
        let weight_ptr = self.weights + (filter.weight as u64);
        let scratch_ptr = self.scratch.as_ptr();
        let binding = [out, input, weight_ptr, scratch_ptr];
        let variant_raw = match self.variants.entry(binding) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                slot.insert(bind_conv_variant(input, weight_ptr, out, scratch_ptr, 0)?)
            }
        }
        .raw();
        let plan_raw = self.plans[&key].plan.raw();
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.backend_execute)(self.cudnn_raw(), plan_raw, variant_raw) },
            "cudnnBackendExecute",
        )?;
        Ok(())
    }

    fn forward_fp32(
        &mut self,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        let h = self.shape.h;
        let w = self.shape.w;
        let hw = h * w;
        let pixels = self.shape.pixels() as i32;
        let d = self.arch.d() as i32;
        let hd = self.arch.hd() as i32;
        let k = self.arch.k() as i32;
        let s = self.arch.s() as i32;

        {
            let mut dst = self.rgb_buf;
            let mut src = input;
            self.elementwise(
                stream,
                KernelFn::CopyNchwF32,
                pixels * 3,
                &mut [(&mut dst as *mut u64).cast(), (&mut src as *mut u64).cast()],
            )?;
        }

        let stem = self.device_model.stem;
        self.conv(self.state, self.rgb_buf, h, w, stem)?;

        let norm_f32_smem = if d <= 64 { (128 * (d as u32)) * 4 } else { 0 };
        let norm_f32_threads = if d <= 64 { 128u32 } else { 256u32 };
        let norm_f32_grid =
            ((pixels + (norm_f32_threads as i32) - 1) / (norm_f32_threads as i32)) as u32;
        if self.device_model.blocks.is_empty() {
            let mut st = self.state;
            let mut sb = self.weights + (stem.bias as u64);
            let mut d_arg = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::AddBiasNchwF32,
                pixels * d,
                &mut [
                    (&mut st as *mut u64).cast(),
                    (&mut st as *mut u64).cast(),
                    (&mut sb as *mut u64).cast(),
                    (&mut d_arg as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        } else {
            let b0 = self.device_model.blocks[0];
            let mut st = self.state;
            let mut no = self.norm_out;
            let mut sb = self.weights + (stem.bias as u64);
            let mut nw = self.weights + (b0.norm_weight as u64);
            let mut nb = self.weights + (b0.norm_bias as u64);
            let mut d_arg = d;
            let mut hw_arg = hw;
            let mut pix_arg = pixels;
            let mut params: [*mut c_void; 8] = [
                (&mut st as *mut u64).cast(),
                (&mut no as *mut u64).cast(),
                (&mut sb as *mut u64).cast(),
                (&mut nw as *mut u64).cast(),
                (&mut nb as *mut u64).cast(),
                (&mut d_arg as *mut i32).cast(),
                (&mut hw_arg as *mut i32).cast(),
                (&mut pix_arg as *mut i32).cast(),
            ];
            launch_kernel(
                self.shared.functions[KernelFn::BiasNormNchwF32 as usize],
                stream,
                (norm_f32_grid, 1, 1),
                (norm_f32_threads, 1, 1),
                norm_f32_smem,
                &mut params,
            )?;
        }

        let tiles_x = (w + 15) / 16;
        let tiles_y = (h + 15) / 16;
        let radius = k / 2;
        let smem_bytes = (((16 + 2 * radius) * (16 + 2 * radius)) as u32) * 4;
        let plain = hd - d;
        let dw_f32_kernel = if k == 7 {
            KernelFn::DwGateNchwF32K7
        } else if k == 17 {
            KernelFn::DwGateNchwF32K17
        } else {
            KernelFn::DwGateNchwF32
        };
        let dw_f32_threads = if k == 7 || k == 17 { 128u32 } else { 256u32 };

        let num_blocks = self.device_model.blocks.len();
        for idx in 0..num_blocks {
            let blk = self.device_model.blocks[idx];
            self.conv(self.projected, self.norm_out, h, w, blk.fc1)?;
            if plain > 0 {
                let mut g = self.gated;
                let mut p = self.projected;
                let mut b = self.weights + (blk.fc1.bias as u64);
                let mut d_arg = d;
                let mut hd_arg = hd;
                let mut hw_arg = hw;
                self.elementwise(
                    stream,
                    KernelFn::PlainGateNchwF32,
                    pixels * plain,
                    &mut [
                        (&mut g as *mut u64).cast(),
                        (&mut p as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut hd_arg as *mut i32).cast(),
                        (&mut hw_arg as *mut i32).cast(),
                    ],
                )?;
            }
            {
                let mut g_out = self.gated;
                let mut p_in = self.projected;
                let mut fc1_b = self.weights + (blk.fc1.bias as u64);
                let mut dw_w = self.weights + (blk.dw.weight as u64);
                let mut dw_b = self.weights + (blk.dw.bias as u64);
                let mut d_arg = d;
                let mut hd_arg = hd;
                let mut k_arg = k;
                let mut h_arg = h;
                let mut w_arg = w;
                let mut tx_arg = tiles_x;
                let mut params: [*mut c_void; 11] = [
                    (&mut g_out as *mut u64).cast(),
                    (&mut p_in as *mut u64).cast(),
                    (&mut fc1_b as *mut u64).cast(),
                    (&mut dw_w as *mut u64).cast(),
                    (&mut dw_b as *mut u64).cast(),
                    (&mut d_arg as *mut i32).cast(),
                    (&mut hd_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut tx_arg as *mut i32).cast(),
                ];
                launch_kernel(
                    self.shared.functions[dw_f32_kernel as usize],
                    stream,
                    ((tiles_x * tiles_y) as u32, d as u32, self.shape.n as u32),
                    (dw_f32_threads, 1, 1),
                    smem_bytes,
                    &mut params,
                )?;
            }
            self.conv(self.norm_out, self.gated, h, w, blk.fc2)?;
            if idx + 1 < num_blocks {
                let next_blk = self.device_model.blocks[idx + 1];
                let mut st = self.state;
                let mut no = self.norm_out;
                let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                let mut nw = self.weights + (next_blk.norm_weight as u64);
                let mut nb = self.weights + (next_blk.norm_bias as u64);
                let mut d_arg = d;
                let mut hw_arg = hw;
                let mut pix_arg = pixels;
                let mut params: [*mut c_void; 9] = [
                    (&mut st as *mut u64).cast(),
                    (&mut no as *mut u64).cast(),
                    (&mut no as *mut u64).cast(),
                    (&mut fc2_b as *mut u64).cast(),
                    (&mut nw as *mut u64).cast(),
                    (&mut nb as *mut u64).cast(),
                    (&mut d_arg as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                    (&mut pix_arg as *mut i32).cast(),
                ];
                launch_kernel(
                    self.shared.functions[KernelFn::MishResidualNormNchwF32 as usize],
                    stream,
                    (norm_f32_grid, 1, 1),
                    (norm_f32_threads, 1, 1),
                    norm_f32_smem,
                    &mut params,
                )?;
            } else {
                let mut st = self.state;
                let mut no = self.norm_out;
                let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                let mut d_arg = d;
                let mut hw_arg = hw;
                self.elementwise(
                    stream,
                    KernelFn::MishBiasResidualNchwF32,
                    pixels * d,
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut fc2_b as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut hw_arg as *mut i32).cast(),
                    ],
                )?;
            }
        }

        let tail0 = self.device_model.tail0;
        let tail1 = self.device_model.tail1;
        let tail2 = self.device_model.tail2;
        let sc0 = self.device_model.sc0;
        let sc1 = self.device_model.sc1;
        let sc11 = self.device_model.sc11;

        self.conv(self.projected, self.state, h, w, tail0)?;
        {
            let mut p = self.projected;
            let mut b = self.weights + (tail0.bias as u64);
            let mut ch = 2 * d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::MishBiasInplaceNchwF32,
                pixels * 2 * d,
                &mut [
                    (&mut p as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.conv(self.gated, self.projected, h, w, tail1)?;
        {
            let mut g = self.gated;
            let mut b = self.weights + (tail1.bias as u64);
            let mut ch = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::MishBiasInplaceNchwF32,
                pixels * d,
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.conv(self.state, self.gated, h, w, tail2)?;

        self.conv(self.norm_out, self.rgb_buf, h, w, sc0)?;
        {
            let mut no = self.norm_out;
            let mut b = self.weights + (sc0.bias as u64);
            let mut ch = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::MishBiasInplaceNchwF32,
                pixels * d,
                &mut [
                    (&mut no as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.conv(self.gated, self.norm_out, h, w, sc1)?;
        {
            let mut g = self.gated;
            let mut b = self.weights + (sc1.bias as u64);
            let mut ch = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::MishBiasInplaceNchwF32,
                pixels * d,
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.conv(self.projected, self.rgb_buf, h, w, sc11)?;
        {
            let mut st = self.state;
            let mut t2b = self.weights + (tail2.bias as u64);
            let mut g = self.gated;
            let mut p = self.projected;
            let mut scb = self.weights + (sc11.bias as u64);
            let mut d_arg = d;
            let mut hw_arg = hw;
            self.elementwise(
                stream,
                KernelFn::CombineBodyShortcutNchwF32,
                pixels * d,
                &mut [
                    (&mut st as *mut u64).cast(),
                    (&mut t2b as *mut u64).cast(),
                    (&mut g as *mut u64).cast(),
                    (&mut p as *mut u64).cast(),
                    (&mut scb as *mut u64).cast(),
                    (&mut d_arg as *mut i32).cast(),
                    (&mut hw_arg as *mut i32).cast(),
                ],
            )?;
        }

        if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let dys_off = self.device_model.dys_offset;
            let dys_scp = self.device_model.dys_scope;
            let dys_end = self.device_model.dys_end;
            self.conv(self.dys_off_buf, self.state, h, w, dys_off)?;
            self.conv(self.dys_scp_buf, self.state, h, w, dys_scp)?;
            {
                let mut smp = self.dys_smp_buf;
                let mut st = self.state;
                let mut off = self.dys_off_buf;
                let mut ob = self.weights + (dys_off.bias as u64);
                let mut scp = self.dys_scp_buf;
                let mut d_arg = d;
                let mut grp = self.arch.groups() as i32;
                let mut s_arg = s;
                let mut h_arg = h;
                let mut w_arg = w;
                self.elementwise(
                    stream,
                    KernelFn::DysampleNchwF32,
                    pixels * d * s * s,
                    &mut [
                        (&mut smp as *mut u64).cast(),
                        (&mut st as *mut u64).cast(),
                        (&mut off as *mut u64).cast(),
                        (&mut ob as *mut u64).cast(),
                        (&mut scp as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut grp as *mut i32).cast(),
                        (&mut s_arg as *mut i32).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                    ],
                )?;
            }
            self.conv(self.dys_end_buf, self.dys_smp_buf, s * h, s * w, dys_end)?;
            {
                let mut out_ptr = output;
                let mut end_ptr = self.dys_end_buf;
                let mut eb = self.weights + (dys_end.bias as u64);
                let mut ch = 3i32;
                let mut hw_s = hw * s * s;
                self.elementwise(
                    stream,
                    KernelFn::AddBiasNchwF32,
                    pixels * 3 * s * s,
                    &mut [
                        (&mut out_ptr as *mut u64).cast(),
                        (&mut end_ptr as *mut u64).cast(),
                        (&mut eb as *mut u64).cast(),
                        (&mut ch as *mut i32).cast(),
                        (&mut hw_s as *mut i32).cast(),
                    ],
                )?;
            }
        } else {
            let up = self.device_model.upsample_conv;
            self.conv(self.upsample_buf, self.state, h, w, up)?;
            let mut out_ptr = output;
            let mut up_ptr = self.upsample_buf;
            let mut ub = self.weights + (up.bias as u64);
            let mut ch = 3i32;
            let mut s_arg = s;
            let mut h_arg = h;
            let mut w_arg = w;
            let mut ens = self.arch.gps_ensemble() as i32;
            self.elementwise(
                stream,
                KernelFn::GpsShuffleNchwF32,
                pixels * 3 * s * s,
                &mut [
                    (&mut out_ptr as *mut u64).cast(),
                    (&mut up_ptr as *mut u64).cast(),
                    (&mut ub as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut s_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut ens as *mut i32).cast(),
                ],
            )?;
        }
        Ok(())
    }

    fn forward(&mut self, input: CUdeviceptr, output: CUdeviceptr, stream: CUstream) -> Result<()> {
        if self.fp32 {
            return self.forward_fp32(input, output, stream);
        }
        let h = self.shape.h;
        let w = self.shape.w;
        let pixels = self.shape.pixels() as i32;
        let d = self.arch.d() as i32;
        let hd = self.arch.hd() as i32;
        let k = self.arch.k() as i32;
        let s = self.arch.s() as i32;
        let fc1_stride = lanes(2 * (hd as usize)) as i32;
        let gated_stride = lanes(hd as usize) as i32;

        {
            let mut rgb = self.rgb_buf;
            let mut inp = input;
            let mut h_arg = h;
            let mut w_arg = w;
            self.elementwise(
                stream,
                if self.fp16 {
                    KernelFn::PackRgbNhwcF16
                } else {
                    KernelFn::PackRgbNhwcF32
                },
                pixels * (RGB_LANES as i32),
                &mut [
                    (&mut rgb as *mut u64).cast(),
                    (&mut inp as *mut u64).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }

        let stem = self.device_model.stem;
        self.conv(self.state, self.rgb_buf, h, w, stem)?;
        if self.device_model.blocks.is_empty() {
            let mut st = self.state;
            let mut sb = self.weights + (stem.bias as u64);
            let mut d_arg = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 4] = [
                (&mut st as *mut u64).cast(),
                (&mut sb as *mut u64).cast(),
                (&mut d_arg as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(stream, KernelFn::AddBiasNhwc, (pixels * d) / 2, &mut params)?;
        } else {
            let b0 = self.device_model.blocks[0];
            let mut st = self.state;
            let mut no = self.norm_out;
            let mut sb = self.weights + (stem.bias as u64);
            let mut nw = self.weights + (b0.norm_weight as u64);
            let mut nb = self.weights + (b0.norm_bias as u64);
            let mut d_arg = d;
            let mut pix = pixels;
            let mut params: [*mut c_void; 7] = [
                (&mut st as *mut u64).cast(),
                (&mut no as *mut u64).cast(),
                (&mut sb as *mut u64).cast(),
                (&mut nw as *mut u64).cast(),
                (&mut nb as *mut u64).cast(),
                (&mut d_arg as *mut i32).cast(),
                (&mut pix as *mut i32).cast(),
            ];
            self.launch(stream, KernelFn::BiasNormNhwc, pixels * 32, &mut params)?;
        }

        let tiles_x = (w + 15) / 16;
        let tiles_y = (h + 15) / 16;
        let num_blocks = self.device_model.blocks.len();
        if self.fused_gate {
            let exp_tx = (w + 15) / 16;
            let exp_ty = (h + 7) / 8;
            let dw_tile_w = 32;
            let dw_tx = (w + dw_tile_w - 1) / dw_tile_w;
            let exp_grid = (exp_tx * exp_ty * self.shape.n) as u32;
            let dw_grid = (dw_tx * tiles_y) as u32;
            let proj_grid = (tiles_x * tiles_y * self.shape.n) as u32;
            let d64 = d == 64;
            let exp_smem = if d64 { 48384u32 } else { 39168u32 };
            let dw_smem = ((16 + k - 1) * (dw_tile_w + k - 1) * 16
                + k * k * if self.dw_fp16 { 16 } else { 32 }) as u32;
            let proj_smem = if d64 { 33024u32 } else { 29952u32 };
            let elem = 2usize;
            let mut gated_planar_buf = self.projected;
            let mut dw_gated_buf =
                gated_planar_buf + ((pixels as usize) * ((hd - d) as usize) * elem) as u64;
            let mut dw_v_buf = gated_planar_buf + ((pixels as usize) * (hd as usize) * elem) as u64;
            let mut dw_g_buf = dw_v_buf + ((pixels as usize) * (d as usize) * elem) as u64;

            let expand_k = match (d64, self.fp16) {
                (true, true) => KernelFn::MosrExpandGateFp16,
                (true, false) => KernelFn::MosrExpandGateMixed,
                (false, true) => KernelFn::MosrExpandGateD48Fp16,
                (false, false) => KernelFn::MosrExpandGateD48Mixed,
            };
            let dw_planar_k = match (k == 7, self.dw_fp16) {
                (true, true) => KernelFn::MosrDwGatePlanarK7F16,
                (true, false) => KernelFn::MosrDwGatePlanarK7F32,
                (false, true) => KernelFn::MosrDwGatePlanarK17F16,
                (false, false) => KernelFn::MosrDwGatePlanarK17F32,
            };
            let proj_norm_k = match (d64, self.fp16) {
                (true, true) => KernelFn::MosrProjectResNormFp16,
                (true, false) => KernelFn::MosrProjectResNormMixed,
                (false, true) => KernelFn::MosrProjectResNormD48Fp16,
                (false, false) => KernelFn::MosrProjectResNormD48Mixed,
            };
            let proj_last_k = match (d64, self.fp16) {
                (true, true) => KernelFn::MosrProjectResFp16,
                (true, false) => KernelFn::MosrProjectResMixed,
                (false, true) => KernelFn::MosrProjectResD48Fp16,
                (false, false) => KernelFn::MosrProjectResD48Mixed,
            };

            for idx in 0..num_blocks {
                let blk = self.device_model.blocks[idx];
                {
                    let mut no = self.norm_out;
                    let mut fc1_w = self.weights + (blk.fc1.weight as u64);
                    let mut fc1_b = self.weights + (blk.fc1.bias as u64);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut ex_arg = exp_tx;
                    let mut ey_arg = exp_ty;
                    let mut pix_arg = pixels;
                    let mut params: [*mut c_void; 11] = [
                        (&mut gated_planar_buf as *mut u64).cast(),
                        (&mut dw_v_buf as *mut u64).cast(),
                        (&mut dw_g_buf as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut fc1_w as *mut u64).cast(),
                        (&mut fc1_b as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut ex_arg as *mut i32).cast(),
                        (&mut ey_arg as *mut i32).cast(),
                        (&mut pix_arg as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.shared.functions[expand_k as usize],
                        stream,
                        (exp_grid, 1, 1),
                        (384, 1, 1),
                        exp_smem,
                        &mut params,
                    )?;
                }
                {
                    let mut dw_w = self.weights + (blk.dw.weight as u64);
                    let mut dw_b = self.weights + (blk.dw.bias as u64);
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tx_arg = dw_tx;
                    let mut pix_arg = pixels;
                    let mut params: [*mut c_void; 9] = [
                        (&mut dw_gated_buf as *mut u64).cast(),
                        (&mut dw_v_buf as *mut u64).cast(),
                        (&mut dw_g_buf as *mut u64).cast(),
                        (&mut dw_w as *mut u64).cast(),
                        (&mut dw_b as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut tx_arg as *mut i32).cast(),
                        (&mut pix_arg as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.shared.functions[dw_planar_k as usize],
                        stream,
                        (dw_grid, (d / 8) as u32, self.shape.n as u32),
                        (256, 1, 1),
                        dw_smem,
                        &mut params,
                    )?;
                }
                {
                    let do_norm = idx + 1 < num_blocks;
                    let pk = if do_norm { proj_norm_k } else { proj_last_k };
                    let mut st = self.state;
                    let mut no = self.norm_out;
                    let mut fc2_w = self.weights + (blk.fc2.weight as u64);
                    let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                    let mut nw = if do_norm {
                        self.weights + (self.device_model.blocks[idx + 1].norm_weight as u64)
                    } else {
                        self.weights
                    };
                    let mut nb = if do_norm {
                        self.weights + (self.device_model.blocks[idx + 1].norm_bias as u64)
                    } else {
                        self.weights
                    };
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tx_arg = tiles_x;
                    let mut ty_arg = tiles_y;
                    let mut pix_arg = pixels;
                    let mut params: [*mut c_void; 12] = [
                        (&mut st as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut gated_planar_buf as *mut u64).cast(),
                        (&mut fc2_w as *mut u64).cast(),
                        (&mut fc2_b as *mut u64).cast(),
                        (&mut nw as *mut u64).cast(),
                        (&mut nb as *mut u64).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                        (&mut tx_arg as *mut i32).cast(),
                        (&mut ty_arg as *mut i32).cast(),
                        (&mut pix_arg as *mut i32).cast(),
                    ];
                    launch_kernel(
                        self.shared.functions[pk as usize],
                        stream,
                        (proj_grid, 1, 1),
                        (256, 1, 1),
                        proj_smem,
                        &mut params,
                    )?;
                }
            }
        } else {
            let radius = k / 2;
            let plain = hd - d;
            let use_plain_vec8 = plain > 0
                && (plain % 8 == 0)
                && (fc1_stride % 8 == 0)
                && (gated_stride % 8 == 0)
                && (gated_stride == hd);
            let use_dw_8ch = (d % 8 == 0)
                && ((2 * hd - d) % 8 == 0)
                && ((hd - d) % 8 == 0)
                && (fc1_stride % 8 == 0)
                && (gated_stride % 8 == 0)
                && (k == 7 || k == 17);
            let smem_bytes =
                (((16 + 2 * radius) * (16 + 2 * radius) * if use_dw_8ch { 8 } else { 4 }) as u32)
                    * 4;
            for idx in 0..num_blocks {
                let blk = self.device_model.blocks[idx];
                self.conv(self.projected, self.norm_out, h, w, blk.fc1)?;
                if plain > 0 {
                    let mut g = self.gated;
                    let mut p = self.projected;
                    let mut b = self.weights + (blk.fc1.bias as u64);
                    let mut d_arg = d;
                    let mut hd_arg = hd;
                    let mut fs_arg = fc1_stride;
                    let mut gs_arg = gated_stride;
                    let (pk, count) = if use_plain_vec8 {
                        (KernelFn::PlainGateNhwcVec8, pixels * (plain >> 3))
                    } else {
                        (KernelFn::PlainGateNhwc, pixels * plain)
                    };
                    self.elementwise(
                        stream,
                        pk,
                        count,
                        &mut [
                            (&mut g as *mut u64).cast(),
                            (&mut p as *mut u64).cast(),
                            (&mut b as *mut u64).cast(),
                            (&mut d_arg as *mut i32).cast(),
                            (&mut hd_arg as *mut i32).cast(),
                            (&mut fs_arg as *mut i32).cast(),
                            (&mut gs_arg as *mut i32).cast(),
                        ],
                    )?;
                }
                {
                    let mut g_out = self.gated;
                    let mut p_in = self.projected;
                    let mut fc1_b = self.weights + (blk.fc1.bias as u64);
                    let mut dw_w = self.weights + (blk.dw.weight as u64);
                    let mut dw_b = self.weights + (blk.dw.bias as u64);
                    let mut d_arg = d;
                    let mut hd_arg = hd;
                    let mut fs_arg = fc1_stride;
                    let mut gs_arg = gated_stride;
                    let mut k_arg = k;
                    let mut h_arg = h;
                    let mut w_arg = w;
                    let mut tx_arg = tiles_x;
                    if use_dw_8ch {
                        let dw_8ch = if k == 7 {
                            KernelFn::DwGateNhwc8chK7
                        } else {
                            KernelFn::DwGateNhwc8chK17
                        };
                        let mut params: [*mut c_void; 12] = [
                            (&mut g_out as *mut u64).cast(),
                            (&mut p_in as *mut u64).cast(),
                            (&mut fc1_b as *mut u64).cast(),
                            (&mut dw_w as *mut u64).cast(),
                            (&mut dw_b as *mut u64).cast(),
                            (&mut d_arg as *mut i32).cast(),
                            (&mut hd_arg as *mut i32).cast(),
                            (&mut fs_arg as *mut i32).cast(),
                            (&mut gs_arg as *mut i32).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut tx_arg as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.shared.functions[dw_8ch as usize],
                            stream,
                            (
                                (tiles_x * tiles_y) as u32,
                                (d / 8) as u32,
                                self.shape.n as u32,
                            ),
                            (256, 1, 1),
                            smem_bytes,
                            &mut params,
                        )?;
                    } else {
                        let mut params: [*mut c_void; 13] = [
                            (&mut g_out as *mut u64).cast(),
                            (&mut p_in as *mut u64).cast(),
                            (&mut fc1_b as *mut u64).cast(),
                            (&mut dw_w as *mut u64).cast(),
                            (&mut dw_b as *mut u64).cast(),
                            (&mut d_arg as *mut i32).cast(),
                            (&mut hd_arg as *mut i32).cast(),
                            (&mut fs_arg as *mut i32).cast(),
                            (&mut gs_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut h_arg as *mut i32).cast(),
                            (&mut w_arg as *mut i32).cast(),
                            (&mut tx_arg as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.shared.functions[KernelFn::DwGateNhwc as usize],
                            stream,
                            (
                                (tiles_x * tiles_y) as u32,
                                (d / 4) as u32,
                                self.shape.n as u32,
                            ),
                            (256, 1, 1),
                            smem_bytes,
                            &mut params,
                        )?;
                    }
                }
                self.conv(self.norm_out, self.gated, h, w, blk.fc2)?;
                if idx + 1 < num_blocks {
                    let next_blk = self.device_model.blocks[idx + 1];
                    let mut st = self.state;
                    let mut no = self.norm_out;
                    let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                    let mut nw = self.weights + (next_blk.norm_weight as u64);
                    let mut nb = self.weights + (next_blk.norm_bias as u64);
                    let mut d_arg = d;
                    let mut pix = pixels;
                    let mut params: [*mut c_void; 8] = [
                        (&mut st as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut fc2_b as *mut u64).cast(),
                        (&mut nw as *mut u64).cast(),
                        (&mut nb as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut pix as *mut i32).cast(),
                    ];
                    self.launch(
                        stream,
                        KernelFn::MishResidualNormNhwc,
                        pixels * 32,
                        &mut params,
                    )?;
                } else {
                    let mut st = self.state;
                    let mut no = self.norm_out;
                    let mut fc2_b = self.weights + (blk.fc2.bias as u64);
                    let mut d_arg = d;
                    let mut cnt = (pixels * d) / 2;
                    let mut params: [*mut c_void; 5] = [
                        (&mut st as *mut u64).cast(),
                        (&mut no as *mut u64).cast(),
                        (&mut fc2_b as *mut u64).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut cnt as *mut i32).cast(),
                    ];
                    self.launch(
                        stream,
                        KernelFn::MishBiasResidualNhwc,
                        (pixels * d) / 2,
                        &mut params,
                    )?;
                }
            }
        }

        let tail0 = self.device_model.tail0;
        let tail1 = self.device_model.tail1;
        let tail2 = self.device_model.tail2;
        let sc0 = self.device_model.sc0;
        let sc1 = self.device_model.sc1;
        let sc11 = self.device_model.sc11;

        self.conv(self.projected, self.state, h, w, tail0)?;
        {
            let mut p = self.projected;
            let mut b = self.weights + (tail0.bias as u64);
            let mut ch = 2 * d;
            let mut cnt = pixels * d;
            let mut params: [*mut c_void; 4] = [
                (&mut p as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::MishBiasInplaceNhwc,
                pixels * d,
                &mut params,
            )?;
        }
        self.conv(self.gated, self.projected, h, w, tail1)?;
        {
            let mut g = self.gated;
            let mut b = self.weights + (tail1.bias as u64);
            let mut ch = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 4] = [
                (&mut g as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::MishBiasInplaceNhwc,
                (pixels * d) / 2,
                &mut params,
            )?;
        }
        self.conv(self.state, self.gated, h, w, tail2)?;

        self.conv(self.norm_out, self.rgb_buf, h, w, sc0)?;
        {
            let mut no = self.norm_out;
            let mut b = self.weights + (sc0.bias as u64);
            let mut ch = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 4] = [
                (&mut no as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::MishBiasInplaceNhwc,
                (pixels * d) / 2,
                &mut params,
            )?;
        }
        self.conv(self.gated, self.norm_out, h, w, sc1)?;
        {
            let mut g = self.gated;
            let mut b = self.weights + (sc1.bias as u64);
            let mut ch = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 4] = [
                (&mut g as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::MishBiasInplaceNhwc,
                (pixels * d) / 2,
                &mut params,
            )?;
        }
        self.conv(self.projected, self.rgb_buf, h, w, sc11)?;
        {
            let mut st = self.state;
            let mut t2b = self.weights + (tail2.bias as u64);
            let mut g = self.gated;
            let mut p = self.projected;
            let mut scb = self.weights + (sc11.bias as u64);
            let mut d_arg = d;
            let mut cnt = (pixels * d) / 2;
            let mut params: [*mut c_void; 7] = [
                (&mut st as *mut u64).cast(),
                (&mut t2b as *mut u64).cast(),
                (&mut g as *mut u64).cast(),
                (&mut p as *mut u64).cast(),
                (&mut scb as *mut u64).cast(),
                (&mut d_arg as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            self.launch(
                stream,
                KernelFn::CombineBodyShortcutNhwc,
                (pixels * d) / 2,
                &mut params,
            )?;
        }

        if self.arch.upsampler == UpsamplerKind::Dys as u32 {
            let dys_off = self.device_model.dys_offset;
            let dys_scp = self.device_model.dys_scope;
            let dys_end = self.device_model.dys_end;
            let mut off_stride = lanes(self.arch.offset_ch()) as i32;
            self.conv(self.dys_off_buf, self.state, h, w, dys_off)?;
            self.conv(self.dys_scp_buf, self.state, h, w, dys_scp)?;
            {
                let mut smp = self.dys_smp_buf;
                let mut st = self.state;
                let mut off = self.dys_off_buf;
                let mut ob = self.weights + (dys_off.bias as u64);
                let mut scp = self.dys_scp_buf;
                let mut d_arg = d;
                let mut grp = self.arch.groups() as i32;
                let mut s_arg = s;
                let mut h_arg = h;
                let mut w_arg = w;
                self.elementwise(
                    stream,
                    KernelFn::DysampleNhwc,
                    pixels * s * s * grp,
                    &mut [
                        (&mut smp as *mut u64).cast(),
                        (&mut st as *mut u64).cast(),
                        (&mut off as *mut u64).cast(),
                        (&mut ob as *mut u64).cast(),
                        (&mut scp as *mut u64).cast(),
                        (&mut off_stride as *mut i32).cast(),
                        (&mut d_arg as *mut i32).cast(),
                        (&mut grp as *mut i32).cast(),
                        (&mut s_arg as *mut i32).cast(),
                        (&mut h_arg as *mut i32).cast(),
                        (&mut w_arg as *mut i32).cast(),
                    ],
                )?;
            }
            self.conv(self.dys_end_buf, self.dys_smp_buf, s * h, s * w, dys_end)?;
            {
                let mut out_ptr = output;
                let mut end_ptr = self.dys_end_buf;
                let mut eb = self.weights + (dys_end.bias as u64);
                let mut ch = 3i32;
                let mut lanes_arg = RGB_LANES as i32;
                let mut sh = s * h;
                let mut sw = s * w;
                self.elementwise(
                    stream,
                    if self.fp16 {
                        KernelFn::UnpackRgbNhwcF16
                    } else {
                        KernelFn::UnpackRgbNhwcF32
                    },
                    pixels * 3 * s * s,
                    &mut [
                        (&mut out_ptr as *mut u64).cast(),
                        (&mut end_ptr as *mut u64).cast(),
                        (&mut eb as *mut u64).cast(),
                        (&mut ch as *mut i32).cast(),
                        (&mut lanes_arg as *mut i32).cast(),
                        (&mut sh as *mut i32).cast(),
                        (&mut sw as *mut i32).cast(),
                    ],
                )?;
            }
        } else {
            let up_ens = if self.fold_gps {
                1
            } else {
                self.arch.gps_ensemble()
            };
            let mut up_stride = lanes(3 * (s as usize) * (s as usize) * up_ens) as i32;
            let up = self.device_model.upsample_conv;
            self.conv(self.upsample_buf, self.state, h, w, up)?;
            let mut out_ptr = output;
            let mut up_ptr = self.upsample_buf;
            let mut ub = self.weights + (up.bias as u64);
            let mut ch = 3i32;
            let mut s_arg = s;
            let mut h_arg = h;
            let mut w_arg = w;
            let mut ens_arg = up_ens as i32;
            self.elementwise(
                stream,
                if self.fp16 {
                    KernelFn::GpsShuffleNhwcF16
                } else {
                    KernelFn::GpsShuffleNhwcF32
                },
                pixels * 3 * s * s,
                &mut [
                    (&mut out_ptr as *mut u64).cast(),
                    (&mut up_ptr as *mut u64).cast(),
                    (&mut ub as *mut u64).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut s_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut ens_arg as *mut i32).cast(),
                    (&mut up_stride as *mut i32).cast(),
                ],
            )?;
        }
        Ok(())
    }

    fn execute(&mut self, input: CUdeviceptr, output: CUdeviceptr, target: CUstream) -> Result<()> {
        if let Some(exec) = &self.executable {
            let input_bytes = self.shape.rgb_bytes(self.fp16) as usize;
            let s = self.arch.s();
            if input != self.stage_in.as_ptr() {
                memcpy_d_to_d_async(self.stage_in.as_ptr(), input, input_bytes, target)?;
            }
            exec.launch(target)?;
            if output != self.stage_out.as_ptr() {
                memcpy_d_to_d_async(output, self.stage_out.as_ptr(), input_bytes * s * s, target)?;
            }
            return Ok(());
        }
        self.bind_stream(target)?;
        self.forward(input, output, target)
    }
}

impl Drop for MosrSession {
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

impl KernelSession for MosrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "mosr",
            scale: self.arch.scale,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        }
    }

    fn tensors(&self) -> IoDesc {
        let dtype = if self.fp16 {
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
        let concrete = self.checked_shape(request)?;
        let s = self.arch.scale;
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = concrete.rgb_bytes(self.fp16);
        io.output.shape = Shape::nchw(
            concrete.n as u32,
            3,
            s * (concrete.h as u32),
            s * (concrete.w as u32),
        );
        io.output.bytes = io.input.bytes * u64::from(s * s);
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let elem = if self.fp32 { 4u64 } else { 2u64 };
        let s = u64::from(self.arch.scale);
        Ok(MemoryInfo {
            buffer_bytes: [
                self.device_model.bytes as u64,
                (concrete.pixels() as u64) * (self.arena_channels() as u64) * elem,
                if self.shape == concrete {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                if self.graph {
                    concrete.rgb_bytes(self.fp16) * (1 + s * s)
                } else {
                    0
                },
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, request: Shape) -> Result<()> {
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        self.wait()?;
        self.ensure_staging()?;
        let input_bytes = concrete.rgb_bytes(self.fp16) as usize;
        let s = self.arch.s();
        let output_bytes = input_bytes * s * s;
        let api = CudaRuntime::driver()?;
        let stream = self.stream.raw();
        let st_in = self.stage_in.as_ptr();
        let st_out = self.stage_out.as_ptr();
        let res = (|| -> Result<()> {
            umzi_cuda::check_cuda(
                unsafe {
                    (api.cu_memcpy_h_to_d_async)(st_in, input.as_ptr().cast(), input_bytes, stream)
                },
                "cuMemcpyHtoDAsync",
            )?;
            self.execute(st_in, st_out, stream)?;
            umzi_cuda::check_cuda(
                unsafe {
                    (api.cu_memcpy_d_to_h_async)(
                        output.as_mut_ptr().cast(),
                        st_out,
                        output_bytes,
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
        let concrete = self.checked_shape(request)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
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
        let status = match self.plan_cache.status {
            PlanCacheStatus::Disabled => CacheStatus::Disabled,
            PlanCacheStatus::Miss => CacheStatus::Miss,
            PlanCacheStatus::Hit => CacheStatus::Hit,
            PlanCacheStatus::Rebuilt => CacheStatus::Rebuilt,
            PlanCacheStatus::Unavailable => CacheStatus::Unavailable,
        };
        let mut info = SessionInfo {
            cache_status: status,
            prepared_input: None,
            buffer_bytes: [self.device_model.bytes as u64, 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if self.shape.n > 0 {
            info.prepared_input = Some(self.shape.nchw());
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = self.workspace_bytes as u64;
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                let s = u64::from(self.arch.scale);
                self.shape.rgb_bytes(self.fp16) * (1 + s * s)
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
        let base = if self.fp32 {
            "MoSR NCHW FP32"
        } else if self.fp16 {
            if self.fused_gate {
                "MoSR NHWC FP16 (fused tensor-core gate)"
            } else {
                "MoSR NHWC FP16"
            }
        } else if self.fused_gate {
            "MoSR NHWC mixed precision (fused tensor-core gate)"
        } else {
            "MoSR NHWC mixed precision"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        vec![
            ("timed_plans", i64::from(self.timed_plans)),
            ("plan_workspace_bytes", self.workspace_bytes as i64),
            (
                "peak_plan_workspace_bytes",
                self.peak_workspace_bytes as i64,
            ),
            ("fp16_fallback_plans", i64::from(self.fp16_fallback_plans)),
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
            weights: self.weights,
            cudnn_owned: Some(cudnn_owned),
            stream,
            complete,
            timing,
            arch: self.arch,
            device_model: self.device_model.clone(),
            fp16: self.fp16,
            fp32: self.fp32,
            graph: self.graph,
            pending: false,
            fused_gate: self.fused_gate,
            dw_fp16: self.dw_fp16,
            fold_gps: self.fold_gps,
            workspace_limit: self.workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            arena: DeviceBuffer::empty(ctx),
            rgb_buf: 0,
            state: 0,
            norm_out: 0,
            projected: 0,
            gated: 0,
            upsample_buf: 0,
            dys_off_buf: 0,
            dys_scp_buf: 0,
            dys_smp_buf: 0,
            dys_end_buf: 0,
            shape: MosrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            fp16_fallback_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::MoSR.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}
