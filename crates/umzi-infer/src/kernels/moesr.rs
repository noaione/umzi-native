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
use umzi_cuda::sys::cudnn::{CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC};
use umzi_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache,
    CudaRuntime, CudaStream, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, CudnnDescriptor,
    CudnnHandleGuard, DeviceBuffer, JsonPlanChoice, KernelImage, PlanCacheStatus, PlanKeyBuilder,
    PlanShape, PrimaryContext, bind_conv_variant, check_cudnn, device_used_bytes, device_vram_info,
    drain_failure, launch_kernel, memcpy_d_to_d_async, memset_d8_async, require_device_memory,
    restore_cudnn_plan_json, select_fastest_cudnn_plan, set_func_max_dynamic_shared_size,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::ConvDims;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const CHANNELS: usize = 64;
const SCALE: i32 = 4;
const FULL_HIDDEN: usize = 170;
const REDUCED_HIDDEN: usize = 96;
const THREADS: i32 = 256;
const RGB_LANES: usize = 8;
const FUSED_ROWS: i32 = 8;
const FUSED_COLS: i32 = 16;
const HALO_HALVES: usize = 180 * 64;
const FUSED_SHARED_FULL_F16: usize = (HALO_HALVES + 2 * 192 * 32) * 2;
const FUSED_SHARED_FULL_F32: usize = (HALO_HALVES + 3 * 88 * 32) * 2;
const FUSED_SHARED_REDUCED_F16: usize = (HALO_HALVES + 2 * 192 * 32) * 2;
const FUSED_SHARED_REDUCED_F32: usize = (HALO_HALVES + 3 * 96 * 32) * 2;
const PROJECT_SHARED_BYTES: usize = (2 * 324 * 16 + 2 * 3 * 64 * 16) * 2;
const DEFAULT_WORKSPACE_MIB: u64 = 512;
const MAX_WORKSPACE_MIB: u64 = 4096;
const PLAN_SCHEMA: u32 = 7;
const SAVED_PLAN_MARKER: u32 = 0x4d42;
const CONFIGURATION: [u32; 10] = [
    3,
    3,
    SCALE as u32,
    2,
    CHANNELS as u32,
    9,
    4,
    3,
    FULL_HIDDEN as u32,
    REDUCED_HIDDEN as u32,
];

const fn lanes(count: usize) -> usize {
    (count + 7) & !7
}

const fn expand_width(hidden: usize) -> usize {
    8 * hidden.div_ceil(4)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KernelFn {
    PackF32 = 0,
    PackF16 = 1,
    InputBiasNorm = 2,
    GateFull = 3,
    GateReduced = 4,
    Residual = 5,
    ResidualNorm = 6,
    ReduceNorm = 7,
    ExpandResidualNorm = 8,
    ExpandResidualAdd = 9,
    OutputF32 = 10,
    OutputF16 = 11,
    FillNoise = 12,
    GateBranchFull = 13,
    GateBranchReduced = 14,
    ExpandGateFullF16 = 15,
    ExpandGateFullF32 = 16,
    ExpandGateReducedF16 = 17,
    ExpandGateReducedF32 = 18,
    ProjectFullNormF16 = 19,
    ProjectFullResF16 = 20,
    ProjectFullNormF32 = 21,
    ProjectFullResF32 = 22,
    ProjectReducedNormF16 = 23,
    ProjectReducedResF16 = 24,
    ProjectReducedNormF32 = 25,
    ProjectReducedResF32 = 26,
}

const KERNEL_NAMES: [&str; 27] = [
    "pack_rgb_f32",
    "pack_rgb_f16",
    "input_bias_norm",
    "gate_full_nhwc",
    "gate_reduced_nhwc",
    "gated_residual_nhwc",
    "residual_norm_nhwc",
    "reduce_norm_nhwc",
    "expand_residual_norm_nhwc",
    "expand_residual_add_nhwc",
    "output_nhwc_f32",
    "output_nhwc_f16",
    "fill_noise",
    "gate_branch_tiled_full",
    "gate_branch_tiled_reduced",
    "expand_gate_full_f16",
    "expand_gate_full_f32",
    "expand_gate_reduced_f16",
    "expand_gate_reduced_f32",
    "project_full_norm_f16",
    "project_full_res_f16",
    "project_full_norm_f32",
    "project_full_res_f32",
    "project_reduced_norm_f16",
    "project_reduced_res_f16",
    "project_reduced_norm_f32",
    "project_reduced_res_f32",
];

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct MoesrShape {
    n: i32,
    h: i32,
    w: i32,
}

impl MoesrShape {
    const fn padded(self) -> Self {
        Self {
            n: self.n,
            h: (self.h + 1) & !1,
            w: (self.w + 1) & !1,
        }
    }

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

fn checked_shape(shape: Shape) -> Result<MoesrShape> {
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
            "MoESR requires positive RGB NCHW dimensions that fit native indexing".into(),
        ));
    }
    if h == 1 || w == 1 {
        return Err(InferError::InvalidArgument(
            "MoESR reflection padding requires both spatial dimensions to be at least two".into(),
        ));
    }
    let total = u64::from(n)
        * u64::from((h + 1) & !1)
        * u64::from((w + 1) & !1)
        * (expand_width(FULL_HIDDEN) as u64);
    if total > (i32::MAX as u64) - (THREADS as u64) {
        return Err(InferError::InvalidArgument(
            "Requested MoESR shape exceeds native tensor indexing limits".into(),
        ));
    }
    Ok(MoesrShape {
        n: n as i32,
        h: h as i32,
        w: w as i32,
    })
}

#[derive(Clone, Copy, Default)]
struct Filter {
    weight: usize,
    bias: usize,
}

#[derive(Clone, Copy, Default)]
struct Block {
    norm_weight: usize,
    norm_bias: usize,
    gamma: usize,
    expand: Filter,
    square: Filter,
    row: Filter,
    column: Filter,
    project: Filter,
}

#[derive(Clone, Copy, Default)]
struct Group {
    full: [Block; 4],
    reduced: [Block; 3],
    down: Filter,
    up: Filter,
}

#[derive(Clone)]
struct Network {
    first: Filter,
    last: Filter,
    groups: [Group; 9],
    bytes: usize,
}

impl Network {
    fn take(bytes: &mut usize, size: usize) -> usize {
        let offset = (*bytes + 255) & !255;
        *bytes = offset + size;
        offset
    }

    fn dense(bytes: &mut usize, cin: usize, cout: usize) -> Filter {
        Filter {
            weight: Self::take(bytes, cin * cout * 9 * 2),
            bias: Self::take(bytes, cout * 4),
        }
    }

    fn depthwise(bytes: &mut usize, taps: usize) -> Filter {
        Filter {
            weight: Self::take(bytes, 8 * taps * 4),
            bias: Self::take(bytes, 8 * 4),
        }
    }

    fn gated(bytes: &mut usize, padded: bool, fused: bool, hidden: usize) -> Block {
        let width = if padded { lanes(hidden) } else { hidden };
        let expand_cout = if padded {
            expand_width(hidden)
        } else {
            2 * hidden
        };
        let weight_cout = if padded && fused && hidden == FULL_HIDDEN {
            352
        } else {
            expand_cout
        };
        Block {
            norm_weight: Self::take(bytes, CHANNELS * 4),
            norm_bias: Self::take(bytes, CHANNELS * 4),
            expand: Filter {
                weight: Self::take(bytes, CHANNELS * weight_cout * 9 * 2),
                bias: Self::take(bytes, weight_cout * 4),
            },
            square: Self::depthwise(bytes, 9),
            row: Self::depthwise(bytes, 11),
            column: Self::depthwise(bytes, 11),
            project: Self::dense(bytes, width, CHANNELS),
            gamma: Self::take(bytes, CHANNELS * 4),
        }
    }

    fn new(padded: bool, fused: bool) -> Self {
        let mut bytes = 0usize;
        let first = Self::dense(&mut bytes, if padded { RGB_LANES } else { 3 }, CHANNELS);
        let mut groups = [Group::default(); 9];
        for group in &mut groups {
            for block in &mut group.full {
                *block = Self::gated(&mut bytes, padded, fused, FULL_HIDDEN);
            }
            group.down = Self::dense(&mut bytes, CHANNELS, CHANNELS / 4);
            for block in &mut group.reduced {
                *block = Self::gated(&mut bytes, padded, fused, REDUCED_HIDDEN);
            }
            group.up = Self::dense(&mut bytes, CHANNELS, 4 * CHANNELS);
        }
        let last = Self::dense(
            &mut bytes,
            CHANNELS,
            3 * (SCALE as usize) * (SCALE as usize),
        );
        Self {
            first,
            last,
            groups,
            bytes,
        }
    }
}

fn copy_dense<FOut, FIn>(out: &mut [u8], src: &[u8], copy: &DenseCopy, out_slot: FOut, in_slot: FIn)
where
    FOut: Fn(usize) -> usize,
    FIn: Fn(usize) -> usize,
{
    let DenseCopy {
        to,
        from,
        cin,
        cout,
        to_cin,
    } = *copy;

    for o in 0..cout {
        let target = out_slot(o);
        for tap in 0..9 {
            for i in 0..cin {
                let dst_off = to.weight + ((target * 9 + tap) * to_cin + in_slot(i)) * 2;
                let src_off = from.weight + ((o * 9 + tap) * cin + i) * 2;
                out[dst_off..dst_off + 2].copy_from_slice(&src[src_off..src_off + 2]);
            }
        }
        let dst_bias = to.bias + target * 4;
        let src_bias = from.bias + o * 4;
        out[dst_bias..dst_bias + 4].copy_from_slice(&src[src_bias..src_bias + 4]);
    }
}

fn pack_swizzle32_pass(
    dst: &mut [u8],
    logical: &[u8],
    total_ch: usize,
    ch_start: usize,
    ntile: usize,
) {
    for step in 0..18 {
        let tap = step / 2;
        let kh = step % 2;
        for row in 0..ntile {
            let ch = ch_start + row;
            if ch >= total_ch {
                continue;
            }
            let mask = (row >> 1) & 3;
            for chunk in 0..4 {
                let dst_off = ((step * ntile + row) * 4 + (chunk ^ mask)) * 8 * 2;
                let src_off = ((ch * 9 + tap) * 64 + kh * 32 + chunk * 8) * 2;
                dst[dst_off..dst_off + 16].copy_from_slice(&logical[src_off..src_off + 16]);
            }
        }
    }
}

fn pack_swizzle16_project(dst: &mut [u8], logical: &[u8], width: usize) {
    let slices = width / 16;
    for ks in 0..slices {
        for tap in 0..9 {
            for row in 0..CHANNELS {
                let mask = (row >> 2) & 1;
                for chunk in 0..2 {
                    let dst_off =
                        ((((ks * 9 + tap) * CHANNELS + row) * 2 + (chunk ^ mask)) * 8) * 2;
                    let src_off = ((row * 9 + tap) * width + ks * 16 + chunk * 8) * 2;
                    dst[dst_off..dst_off + 16].copy_from_slice(&logical[src_off..src_off + 16]);
                }
            }
        }
    }
}

const fn unfused_hidden_slot(k: usize, hidden: usize) -> usize {
    let branch = hidden - 24;
    if k >= branch { k - branch } else { 24 + k }
}

const fn fused_project_slot(k: usize, hidden: usize) -> usize {
    let plain = hidden - 24;
    if k < plain {
        k
    } else {
        lanes(hidden) - 24 + (k - plain)
    }
}

fn pack_block(
    out: &mut [u8],
    src: &[u8],
    target: &Block,
    source: &Block,
    hidden: usize,
    fused: bool,
    accumulate_fp16: bool,
) {
    let identity = |c: usize| c;
    let width = lanes(hidden);
    out[target.norm_weight..target.norm_weight + CHANNELS * 4]
        .copy_from_slice(&src[source.norm_weight..source.norm_weight + CHANNELS * 4]);
    out[target.norm_bias..target.norm_bias + CHANNELS * 4]
        .copy_from_slice(&src[source.norm_bias..source.norm_bias + CHANNELS * 4]);
    if !fused {
        copy_dense(
            out,
            src,
            &DenseCopy {
                to: target.expand,
                from: source.expand,
                cin: CHANNELS,
                cout: 2 * hidden,
                to_cin: CHANNELS,
            },
            |o| {
                let value = o >= hidden;
                let slot = unfused_hidden_slot(if value { o - hidden } else { o }, hidden);
                8 * (slot / 4) + if value { 4 } else { 0 } + (slot % 4)
            },
            identity,
        );
    } else {
        let plain = hidden - 24;
        let plain_groups = plain.div_ceil(4);
        let total_ch = expand_width(hidden);
        let mut logical = vec![0u8; total_ch * 9 * CHANNELS * 2];
        for o in 0..(2 * hidden) {
            let value = o >= hidden;
            let k = if value { o - hidden } else { o };
            let g_idx = if k < plain {
                k / 4
            } else {
                plain_groups + (k - plain) / 4
            };
            let sub = if k < plain { k % 4 } else { (k - plain) % 4 };
            let ch = 8 * g_idx + if value { 4 } else { 0 } + sub;
            let row_bytes = 9 * CHANNELS * 2;
            let src_off = source.expand.weight + o * row_bytes;
            let dst_off = ch * row_bytes;
            logical[dst_off..dst_off + row_bytes]
                .copy_from_slice(&src[src_off..src_off + row_bytes]);
            let dst_bias = target.expand.bias + ch * 4;
            let src_bias = source.expand.bias + o * 4;
            out[dst_bias..dst_bias + 4].copy_from_slice(&src[src_bias..src_bias + 4]);
        }
        let dst = &mut out[target.expand.weight..];
        if hidden == FULL_HIDDEN {
            if accumulate_fp16 {
                pack_swizzle32_pass(dst, &logical, total_ch, 0, 192);
                let pass2 = 18 * 192 * 32 * 2;
                pack_swizzle32_pass(&mut dst[pass2..], &logical, total_ch, 192, 160);
            } else {
                for p in 0..4 {
                    let off = p * 18 * 88 * 32 * 2;
                    pack_swizzle32_pass(&mut dst[off..], &logical, total_ch, p * 88, 88);
                }
            }
        } else if accumulate_fp16 {
            pack_swizzle32_pass(dst, &logical, total_ch, 0, 192);
        } else {
            for p in 0..2 {
                let off = p * 18 * 96 * 32 * 2;
                pack_swizzle32_pass(&mut dst[off..], &logical, total_ch, p * 96, 96);
            }
        }
    }

    for (t, s, taps) in [
        (target.square, source.square, 9usize),
        (target.row, source.row, 11usize),
        (target.column, source.column, 11usize),
    ] {
        out[t.weight..t.weight + 8 * taps * 4]
            .copy_from_slice(&src[s.weight..s.weight + 8 * taps * 4]);
        out[t.bias..t.bias + 8 * 4].copy_from_slice(&src[s.bias..s.bias + 8 * 4]);
    }

    if !fused {
        copy_dense(
            out,
            src,
            &DenseCopy {
                to: target.project,
                from: source.project,
                cin: hidden,
                cout: CHANNELS,
                to_cin: width,
            },
            identity,
            |i| unfused_hidden_slot(i, hidden),
        );
    } else {
        let mut logical = vec![0u8; CHANNELS * 9 * width * 2];
        for o in 0..CHANNELS {
            for tap in 0..9 {
                for i in 0..hidden {
                    let dst_off = ((o * 9 + tap) * width + fused_project_slot(i, hidden)) * 2;
                    let src_off = source.project.weight + ((o * 9 + tap) * hidden + i) * 2;
                    logical[dst_off..dst_off + 2].copy_from_slice(&src[src_off..src_off + 2]);
                }
            }
            let dst_bias = target.project.bias + o * 4;
            let src_bias = source.project.bias + o * 4;
            out[dst_bias..dst_bias + 4].copy_from_slice(&src[src_bias..src_bias + 4]);
        }
        let dst = &mut out[target.project.weight..];
        pack_swizzle16_project(dst, &logical, width);
    }
    out[target.gamma..target.gamma + CHANNELS * 4]
        .copy_from_slice(&src[source.gamma..source.gamma + CHANNELS * 4]);
}

fn device_weights(
    from: &Network,
    to: &Network,
    src: &[u8],
    fused: bool,
    accumulate_fp16: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; to.bytes];
    let identity = |c: usize| c;

    copy_dense(
        &mut out,
        src,
        &DenseCopy {
            to: to.first,
            from: from.first,
            cin: 3,
            cout: CHANNELS,
            to_cin: RGB_LANES,
        },
        identity,
        identity,
    );

    for g in 0..from.groups.len() {
        let sgroup = &from.groups[g];
        let tgroup = &to.groups[g];

        for i in 0..sgroup.full.len() {
            pack_block(
                &mut out,
                src,
                &tgroup.full[i],
                &sgroup.full[i],
                FULL_HIDDEN,
                fused,
                accumulate_fp16,
            );
        }
        copy_dense(
            &mut out,
            src,
            &DenseCopy {
                to: tgroup.down,
                from: sgroup.down,
                cin: CHANNELS,
                cout: CHANNELS / 4,
                to_cin: CHANNELS,
            },
            identity,
            identity,
        );
        for i in 0..sgroup.reduced.len() {
            pack_block(
                &mut out,
                src,
                &tgroup.reduced[i],
                &sgroup.reduced[i],
                REDUCED_HIDDEN,
                fused,
                accumulate_fp16,
            );
        }
        copy_dense(
            &mut out,
            src,
            &DenseCopy {
                to: tgroup.up,
                from: sgroup.up,
                cin: CHANNELS,
                cout: 4 * CHANNELS,
                to_cin: CHANNELS,
            },
            identity,
            identity,
        );
    }

    copy_dense(
        &mut out,
        src,
        &DenseCopy {
            to: to.last,
            from: from.last,
            cin: CHANNELS,
            cout: 3 * (SCALE as usize) * (SCALE as usize),
            to_cin: CHANNELS,
        },
        identity,
        identity,
    );
    out
}

struct SharedWeightBuffer {
    _buf: DeviceBuffer,
}

unsafe impl Send for SharedWeightBuffer {}
unsafe impl Sync for SharedWeightBuffer {}

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    functions: [CUfunction; 27],
    _weights: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
}

unsafe impl Send for SharedResources {}
unsafe impl Sync for SharedResources {}

pub struct MoesrSession {
    shared: Arc<SharedResources>,
    unfused_weights: Option<Arc<SharedWeightBuffer>>,
    weights: CUdeviceptr,
    cudnn_owned: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    timing: [CudaEvent; 2],
    model: Network,
    device_model: Network,
    model_path: Option<PathBuf>,
    model_digest: Digest,
    fp16: bool,
    accumulate_fp16: bool,
    fused_gate: bool,
    graph: bool,
    pending: bool,
    workspace_limit: u64,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    initial: DeviceBuffer,
    state: DeviceBuffer,
    reduced: DeviceBuffer,
    normalized: DeviceBuffer,
    projected: DeviceBuffer,
    gated: DeviceBuffer,
    shape: MoesrShape,
    padded: MoesrShape,
    activation_bytes: usize,
    workspace_bytes: usize,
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
    plans: BTreeMap<PlanShape, CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 4], CudnnDescriptor>,
}

impl MoesrSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported MoESR model payload version".into(),
            ));
        }
        let mut reader = BinaryReader::new(package.section(1));
        for &expected in &CONFIGURATION {
            if reader.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported MoESR model architecture".into(),
                ));
            }
        }
        if reader.remaining_len() != 0 || package.section(4).len() != 32 {
            return Err(InferError::InvalidArgument("Invalid MoESR metadata".into()));
        }
        let model = Network::new(false, false);
        let data = package.section(3);
        if !package.section(2).is_empty() || data.len() != model.bytes {
            return Err(InferError::InvalidArgument(
                "Invalid MoESR weight layout".into(),
            ));
        }
        if !matches!(options.precision, Precision::Mixed | Precision::Fp16) {
            return Err(InferError::InvalidArgument(
                "Unsupported MoESR session precision".into(),
            ));
        }

        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        let mut fused_gate = true;
        let mut seen_workspace = false;
        let mut seen_fused = false;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "workspace_mib" => {
                    if seen_workspace {
                        return Err(InferError::InvalidArgument(
                            "Duplicate MoESR option: workspace_mib".into(),
                        ));
                    }
                    if value < 0 || (value as u64) > MAX_WORKSPACE_MIB {
                        return Err(InferError::InvalidArgument(
                            "MoESR option workspace_mib must be between 0 and 4096".into(),
                        ));
                    }
                    workspace_limit = (value as u64) << 20;
                    seen_workspace = true;
                }
                "fused_gate" => {
                    if seen_fused {
                        return Err(InferError::InvalidArgument(
                            "Duplicate MoESR option: fused_gate".into(),
                        ));
                    }
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "MoESR option fused_gate must be 0 or 1".into(),
                        ));
                    }
                    fused_gate = value != 0;
                    seen_fused = true;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown MoESR option: {name} (expected workspace_mib or fused_gate)"
                    )));
                }
            }
        }

        let fp16 = options.precision == Precision::Fp16;
        let accumulate_fp16 = fp16;
        let device_model = Network::new(true, fused_gate);

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::MoESR);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 27];
        for (i, name) in KERNEL_NAMES.iter().enumerate() {
            functions[i] = module.function(name)?;
        }
        for (kernel, shared_bytes) in [
            (KernelFn::ExpandGateFullF16, FUSED_SHARED_FULL_F16),
            (KernelFn::ExpandGateFullF32, FUSED_SHARED_FULL_F32),
            (KernelFn::ExpandGateReducedF16, FUSED_SHARED_REDUCED_F16),
            (KernelFn::ExpandGateReducedF32, FUSED_SHARED_REDUCED_F32),
            (KernelFn::ProjectFullNormF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectFullResF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectFullNormF32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectFullResF32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectReducedNormF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectReducedResF16, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectReducedNormF32, PROJECT_SHARED_BYTES),
            (KernelFn::ProjectReducedResF32, PROJECT_SHARED_BYTES),
        ] {
            set_func_max_dynamic_shared_size(functions[kernel as usize], shared_bytes)?;
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;

        let packed = device_weights(&model, &device_model, data, fused_gate, accumulate_fp16);
        let dev_weights = DeviceBuffer::alloc(
            primary.context,
            primary.device,
            packed.len(),
            "MoESR device weights",
        )?;
        dev_weights.upload(&packed)?;
        let weights_ptr = dev_weights.as_ptr();

        let (cache_environment, cache_environment_error) = if let Some(dir) = &options.cache_dir
            && !dir.as_os_str().is_empty()
        {
            match Self::compute_cache_env(
                &package.digest,
                image,
                primary.device,
                fp16,
                fused_gate,
                workspace_limit,
            ) {
                Ok(digest) => (digest, String::new()),
                Err(err) => ([0u8; 32], err.to_string()),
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
            cudnn_owned: None,
            stream,
            complete,
            timing,
            model,
            device_model,
            model_path: package.path.clone(),
            model_digest: package.digest,
            fp16,
            accumulate_fp16,
            fused_gate,
            graph: options.enable_cuda_graph,
            pending: false,
            workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            initial: DeviceBuffer::empty(ctx),
            state: DeviceBuffer::empty(ctx),
            reduced: DeviceBuffer::empty(ctx),
            normalized: DeviceBuffer::empty(ctx),
            projected: DeviceBuffer::empty(ctx),
            gated: DeviceBuffer::empty(ctx),
            shape: MoesrShape::default(),
            padded: MoesrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: options
                .cache_dir
                .clone()
                .filter(|p| !p.as_os_str().is_empty()),
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::MoESR.id(), PLAN_SCHEMA, true),
            warnings: Vec::new(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    fn compute_cache_env(
        digest: &Digest,
        image: &KernelImage,
        device: i32,
        fp16: bool,
        fused_gate: bool,
        workspace_limit: u64,
    ) -> Result<Digest> {
        Ok(
            PlanKeyBuilder::new(ModelFamily::MoESR.id(), PLAN_SCHEMA, digest, image, device)?
                .flag(fp16)
                .flag(fused_gate)
                .u64(workspace_limit)
                .finish(),
        )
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
        self.plan_cache = CudaPlanCache::new(ModelFamily::MoESR.id(), PLAN_SCHEMA, true);
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.scratch = DeviceBuffer::empty(ctx);
        self.initial = DeviceBuffer::empty(ctx);
        self.state = DeviceBuffer::empty(ctx);
        self.reduced = DeviceBuffer::empty(ctx);
        self.normalized = DeviceBuffer::empty(ctx);
        self.projected = DeviceBuffer::empty(ctx);
        self.gated = DeviceBuffer::empty(ctx);
        self.shape = MoesrShape::default();
        self.padded = MoesrShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.peak_workspace_bytes = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
        self.timed_plans = 0;
    }

    fn activation_sizes(&self, padded: MoesrShape) -> [usize; 6] {
        let pixels = padded.pixels();
        [
            pixels * CHANNELS * 2,
            pixels * CHANNELS * 2,
            (pixels / 4) * CHANNELS * 2,
            pixels * CHANNELS * 2,
            pixels
                * if self.fused_gate {
                    CHANNELS
                } else {
                    expand_width(FULL_HIDDEN)
                }
                * 2,
            pixels * lanes(FULL_HIDDEN) * 2,
        ]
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
        hasher.update(self.padded.n.to_le_bytes());
        hasher.update(self.padded.h.to_le_bytes());
        hasher.update(self.padded.w.to_le_bytes());
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "moesr", &self.plan_key);
    }

    fn make_plan(&mut self, h: i32, w: i32, cin: usize, cout: usize) -> Result<()> {
        let key: PlanShape = [self.padded.n, h, w, cin as i32, cout as i32];
        let limit = self.workspace_limit as usize;
        let cudnn = self.cudnn_raw();
        let stream = self.stream.raw();
        let in_buf = self.gated.as_ptr();
        let weight_buf = self.weights;
        let out_buf = self.projected.as_ptr();

        if let Some(choice) = self.plan_cache.json_plans.get(&key)
            && choice.math == SAVED_PLAN_MARKER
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

        let graph = CudnnConvGraph::new(
            cudnn,
            &ConvGraphSpec {
                shape: ConvShape {
                    n: self.padded.n,
                    h,
                    w,
                    cin: cin as i32,
                    cout: cout as i32,
                    kh: 3,
                    kw: 3,
                },
                groups: 1,
                io_type: CUDNN_DATA_HALF,
                fp16_compute: self.accumulate_fp16,
                layout: CUDNN_TENSOR_NHWC,
                fused_silu: false,
                float_silu_bias: false,
            },
        )?;
        let mut candidates = graph.candidates_matching(cudnn, limit, 0, |_, _| true, true)?;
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
                "No cuDNN convolution for MoESR {cin} to {cout} channels within the workspace limit"
            )));
        };

        self.workspace_bytes = self.workspace_bytes.max(workspace);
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
        let out_bytes = in_bytes * (SCALE as usize) * (SCALE as usize);
        let needed = (if self.stage_out.as_ptr() == 0 {
            out_bytes
        } else {
            0
        }) + (if self.stage_in.as_ptr() == 0 {
            in_bytes
        } else {
            0
        });
        require_device_memory(needed, "MoESR staging buffers", dev)?;
        if self.stage_out.as_ptr() == 0 {
            self.stage_out = DeviceBuffer::alloc(ctx, dev, out_bytes, "MoESR staging output")?;
        }
        if self.stage_in.as_ptr() == 0 {
            self.stage_in = DeviceBuffer::alloc(ctx, dev, in_bytes, "MoESR staging input")?;
        }
        Ok(())
    }

    fn prepare_inner(&mut self, requested: MoesrShape) -> Result<()> {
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
        self.padded = requested.padded();
        let sizes = self.activation_sizes(self.padded);
        let total_act: usize = sizes.iter().sum();
        let stage_bytes = if self.graph {
            (requested.rgb_bytes(self.fp16) as usize) * (1 + (SCALE as usize) * (SCALE as usize))
        } else {
            0
        };
        require_device_memory(total_act + stage_bytes, "MoESR shape buffers", dev)?;
        self.initial = DeviceBuffer::alloc(ctx, dev, sizes[0], "MoESR initial buffer")?;
        self.state = DeviceBuffer::alloc(ctx, dev, sizes[1], "MoESR state buffer")?;
        self.reduced = DeviceBuffer::alloc(ctx, dev, sizes[2], "MoESR reduced buffer")?;
        self.normalized = DeviceBuffer::alloc(ctx, dev, sizes[3], "MoESR normalized buffer")?;
        self.projected = DeviceBuffer::alloc(ctx, dev, sizes[4], "MoESR projected buffer")?;
        self.gated = DeviceBuffer::alloc(ctx, dev, sizes[5], "MoESR gated buffer")?;
        self.activation_bytes = total_act;
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let stream_raw = self.stream.raw();
        self.bind_stream(stream_raw)?;
        let count = (self.padded.pixels() * lanes(FULL_HIDDEN)) as i32;
        self.elementwise(
            stream_raw,
            KernelFn::FillNoise,
            count,
            &mut [(&mut self.gated.as_ptr() as *mut u64).cast()],
        )?;
        self.load_plan_cache();

        let h = self.padded.h;
        let w = self.padded.w;
        self.make_plan(h, w, RGB_LANES, CHANNELS)?;
        if !self.fused_gate {
            self.make_plan(h, w, CHANNELS, expand_width(FULL_HIDDEN))?;
            self.make_plan(h, w, lanes(FULL_HIDDEN), CHANNELS)?;
        }
        self.make_plan(h, w, CHANNELS, CHANNELS / 4)?;
        if !self.fused_gate {
            self.make_plan(h / 2, w / 2, CHANNELS, expand_width(REDUCED_HIDDEN))?;
            self.make_plan(h / 2, w / 2, lanes(REDUCED_HIDDEN), CHANNELS)?;
        }
        self.make_plan(h / 2, w / 2, CHANNELS, 4 * CHANNELS)?;
        self.make_plan(h, w, CHANNELS, 3 * (SCALE as usize) * (SCALE as usize))?;

        self.stream.synchronize()?;
        self.device_used[2] = device_used_bytes()?;
        self.scratch = DeviceBuffer::empty(ctx);
        if self.workspace_bytes > 0
            && !self
                .scratch
                .ensure_scratch(stream_raw, self.workspace_bytes)?
        {
            return Err(InferError::Cuda(CudaError::OutOfMemory {
                operation: "MoESR cuDNN workspace",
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

    fn disable_fused_gate(&mut self, reason: &str) -> Result<()> {
        let Some(path) = &self.model_path else {
            return Err(InferError::InvalidArgument(
                "MoESR model path is unavailable for unfused fallback".into(),
            ));
        };
        let pkg = ModelPackage::open(path)?;
        if pkg.digest != self.model_digest {
            return Err(InferError::InvalidArgument(
                "The Umzi model package changed while the MoESR session was open".into(),
            ));
        }
        let layout = Network::new(true, false);
        let packed = device_weights(
            &self.model,
            &layout,
            pkg.section(3),
            false,
            self.accumulate_fp16,
        );
        let raw_buf = DeviceBuffer::alloc(
            self.shared.primary.context,
            self.shared.primary.device,
            packed.len(),
            "MoESR unfused device weights",
        )?;
        raw_buf.upload(&packed)?;
        self.weights = raw_buf.as_ptr();
        self.unfused_weights = Some(Arc::new(SharedWeightBuffer { _buf: raw_buf }));
        self.device_model = layout;
        self.fused_gate = false;
        if self.cache_environment_error.is_empty() && self.cache_dir.is_some() {
            let mut hasher = Sha256::new();
            hasher.update(self.cache_environment);
            hasher.update(0u32.to_le_bytes());
            self.cache_environment = hasher.finalize().into();
        }
        self.warnings
            .push(format!("Disabled MoESR fused_gate: {reason}"));
        Ok(())
    }

    fn prepare_with_fallback(&mut self, requested: MoesrShape) -> Result<()> {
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
                if !self.fused_gate {
                    return Err(err);
                }
                if self.disable_fused_gate(&err.to_string()).is_err() {
                    return Err(err);
                }
                self.prepare_inner(requested)
            }
        }
    }

    fn launch(
        &self,
        stream: CUstream,
        kernel: KernelFn,
        lanes_count: i32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let block = if matches!(kernel, KernelFn::GateFull | KernelFn::GateReduced) {
            64
        } else {
            THREADS
        };
        let grid_x = ((lanes_count + block - 1) / block) as u32;
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            (grid_x, 1, 1),
            (block as u32, 1, 1),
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
        dims: ConvDims,
        filter: Filter,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;

        let key: PlanShape = [self.padded.n, h, w, cin as i32, cout as i32];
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

    fn project_fused(
        &self,
        launch: &FusedLaunch,
        mut value: CUdeviceptr,
        mut norm_out: CUdeviceptr,
        mut input: CUdeviceptr,
        params_block: &Block,
        next: Option<&Block>,
    ) -> Result<()> {
        let FusedLaunch {
            stream,
            mut h,
            mut w,
            full,
            ..
        } = *launch;

        let mut tiles_x = (w + 15) / 16;
        let mut tiles_y = (h + 15) / 16;
        let mut weight = self.weights + (params_block.project.weight as u64);
        let mut bias = self.weights + (params_block.project.bias as u64);
        let mut gamma = self.weights + (params_block.gamma as u64);
        let mut nw = next.map_or(0, |b| self.weights + (b.norm_weight as u64));
        let mut nb = next.map_or(0, |b| self.weights + (b.norm_bias as u64));
        let kernel = match (full, self.accumulate_fp16, next.is_some()) {
            (true, true, true) => KernelFn::ProjectFullNormF16,
            (true, true, false) => KernelFn::ProjectFullResF16,
            (true, false, true) => KernelFn::ProjectFullNormF32,
            (true, false, false) => KernelFn::ProjectFullResF32,
            (false, true, true) => KernelFn::ProjectReducedNormF16,
            (false, true, false) => KernelFn::ProjectReducedResF16,
            (false, false, true) => KernelFn::ProjectReducedNormF32,
            (false, false, false) => KernelFn::ProjectReducedResF32,
        };
        let mut params: [*mut c_void; 12] = [
            (&mut value as *mut u64).cast(),
            (&mut norm_out as *mut u64).cast(),
            (&mut input as *mut u64).cast(),
            (&mut weight as *mut u64).cast(),
            (&mut bias as *mut u64).cast(),
            (&mut gamma as *mut u64).cast(),
            (&mut nw as *mut u64).cast(),
            (&mut nb as *mut u64).cast(),
            (&mut h as *mut i32).cast(),
            (&mut w as *mut i32).cast(),
            (&mut tiles_x as *mut i32).cast(),
            (&mut tiles_y as *mut i32).cast(),
        ];
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            ((tiles_x * tiles_y * self.padded.n) as u32, 1, 1),
            (128, 1, 1),
            PROJECT_SHARED_BYTES as u32,
            &mut params,
        )?;
        Ok(())
    }

    fn expand_gate(
        &self,
        launch: &FusedLaunch,
        mut input: CUdeviceptr,
        filter: Filter,
    ) -> Result<()> {
        let FusedLaunch {
            stream,
            mut h,
            mut w,
            mut pixels,
            full,
        } = *launch;

        let mut tiles_x = (w + FUSED_COLS - 1) / FUSED_COLS;
        let mut tiles_y = (h + FUSED_ROWS - 1) / FUSED_ROWS;
        let mut out = self.gated.as_ptr();
        let mut branch = self.projected.as_ptr();
        let mut weight = self.weights + (filter.weight as u64);
        let mut bias = self.weights + (filter.bias as u64);
        let (kernel, shared) = match (full, self.accumulate_fp16) {
            (true, true) => (KernelFn::ExpandGateFullF16, FUSED_SHARED_FULL_F16),
            (true, false) => (KernelFn::ExpandGateFullF32, FUSED_SHARED_FULL_F32),
            (false, true) => (KernelFn::ExpandGateReducedF16, FUSED_SHARED_REDUCED_F16),
            (false, false) => (KernelFn::ExpandGateReducedF32, FUSED_SHARED_REDUCED_F32),
        };
        let mut params: [*mut c_void; 10] = [
            (&mut out as *mut u64).cast(),
            (&mut branch as *mut u64).cast(),
            (&mut input as *mut u64).cast(),
            (&mut weight as *mut u64).cast(),
            (&mut bias as *mut u64).cast(),
            (&mut h as *mut i32).cast(),
            (&mut w as *mut i32).cast(),
            (&mut pixels as *mut i32).cast(),
            (&mut tiles_x as *mut i32).cast(),
            (&mut tiles_y as *mut i32).cast(),
        ];
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            ((tiles_x * tiles_y * self.padded.n) as u32, 1, 1),
            (256, 1, 1),
            shared as u32,
            &mut params,
        )?;
        Ok(())
    }

    fn gate_branch_tiled(
        &self,
        stream: CUstream,
        params_block: &Block,
        mut h: i32,
        mut w: i32,
        mut pixels: i32,
        full: bool,
    ) -> Result<()> {
        let mut tiles_x = (w + 15) / 16;
        let mut tiles_y = (h + 15) / 16;
        let mut out = self.gated.as_ptr();
        let mut branch = self.projected.as_ptr();
        let mut eb = self.weights + (params_block.expand.bias as u64);
        let mut sq_w = self.weights + (params_block.square.weight as u64);
        let mut sq_b = self.weights + (params_block.square.bias as u64);
        let mut rw_w = self.weights + (params_block.row.weight as u64);
        let mut rw_b = self.weights + (params_block.row.bias as u64);
        let mut cl_w = self.weights + (params_block.column.weight as u64);
        let mut cl_b = self.weights + (params_block.column.bias as u64);
        let kernel = if full {
            KernelFn::GateBranchFull
        } else {
            KernelFn::GateBranchReduced
        };
        let mut params: [*mut c_void; 14] = [
            (&mut out as *mut u64).cast(),
            (&mut branch as *mut u64).cast(),
            (&mut eb as *mut u64).cast(),
            (&mut sq_w as *mut u64).cast(),
            (&mut sq_b as *mut u64).cast(),
            (&mut rw_w as *mut u64).cast(),
            (&mut rw_b as *mut u64).cast(),
            (&mut cl_w as *mut u64).cast(),
            (&mut cl_b as *mut u64).cast(),
            (&mut h as *mut i32).cast(),
            (&mut w as *mut i32).cast(),
            (&mut pixels as *mut i32).cast(),
            (&mut tiles_x as *mut i32).cast(),
            (&mut tiles_y as *mut i32).cast(),
        ];
        launch_kernel(
            self.shared.functions[kernel as usize],
            stream,
            ((tiles_x * tiles_y * self.padded.n) as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
        )?;
        Ok(())
    }

    fn run_blocks(
        &mut self,
        stream: CUstream,
        chain: &[Block],
        value: CUdeviceptr,
        h: i32,
        w: i32,
        hidden: usize,
    ) -> Result<()> {
        let pixels = self.padded.n * h * w;
        let full = hidden == FULL_HIDDEN;
        let norm_ptr = self.normalized.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let gated_ptr = self.gated.as_ptr();

        for i in 0..chain.len() {
            let params_block = chain[i];
            let next = if i + 1 < chain.len() {
                Some(&chain[i + 1])
            } else {
                None
            };
            if self.fused_gate {
                let launch = FusedLaunch {
                    stream,
                    h,
                    w,
                    pixels,
                    full,
                };
                self.expand_gate(&launch, norm_ptr, params_block.expand)?;
                self.gate_branch_tiled(stream, &params_block, h, w, pixels, full)?;
                self.project_fused(&launch, value, norm_ptr, gated_ptr, &params_block, next)?;
            } else {
                self.conv(
                    proj_ptr,
                    norm_ptr,
                    ConvDims {
                        h,
                        w,
                        cin: CHANNELS,
                        cout: expand_width(hidden),
                    },
                    params_block.expand,
                )?;
                let mut g_ptr = gated_ptr;
                let mut p_ptr = proj_ptr;
                let mut eb = self.weights + (params_block.expand.bias as u64);
                let mut sq_w = self.weights + (params_block.square.weight as u64);
                let mut sq_b = self.weights + (params_block.square.bias as u64);
                let mut rw_w = self.weights + (params_block.row.weight as u64);
                let mut rw_b = self.weights + (params_block.row.bias as u64);
                let mut cl_w = self.weights + (params_block.column.weight as u64);
                let mut cl_b = self.weights + (params_block.column.bias as u64);
                let mut hh = h;
                let mut ww = w;
                let mut px = pixels;
                let mut gate_params: [*mut c_void; 12] = [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut p_ptr as *mut u64).cast(),
                    (&mut eb as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                    (&mut hh as *mut i32).cast(),
                    (&mut ww as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    if full {
                        KernelFn::GateFull
                    } else {
                        KernelFn::GateReduced
                    },
                    pixels * (hidden.div_ceil(4) as i32),
                    &mut gate_params,
                )?;
                self.conv(
                    proj_ptr,
                    gated_ptr,
                    ConvDims {
                        h,
                        w,
                        cin: lanes(hidden),
                        cout: CHANNELS,
                    },
                    params_block.project,
                )?;
                if let Some(nb_block) = next {
                    let mut v_ptr = value;
                    let mut n_ptr = norm_ptr;
                    let mut pr_ptr = proj_ptr;
                    let mut pb = self.weights + (params_block.project.bias as u64);
                    let mut gamma = self.weights + (params_block.gamma as u64);
                    let mut nw = self.weights + (nb_block.norm_weight as u64);
                    let mut nb = self.weights + (nb_block.norm_bias as u64);
                    let mut px = pixels;
                    let mut params: [*mut c_void; 8] = [
                        (&mut v_ptr as *mut u64).cast(),
                        (&mut n_ptr as *mut u64).cast(),
                        (&mut pr_ptr as *mut u64).cast(),
                        (&mut pb as *mut u64).cast(),
                        (&mut gamma as *mut u64).cast(),
                        (&mut nw as *mut u64).cast(),
                        (&mut nb as *mut u64).cast(),
                        (&mut px as *mut i32).cast(),
                    ];
                    self.launch(stream, KernelFn::ResidualNorm, pixels * 32, &mut params)?;
                } else {
                    let mut v_ptr = value;
                    let mut pr_ptr = proj_ptr;
                    let mut pb = self.weights + (params_block.project.bias as u64);
                    let mut gamma = self.weights + (params_block.gamma as u64);
                    self.elementwise(
                        stream,
                        KernelFn::Residual,
                        pixels * (CHANNELS as i32),
                        &mut [
                            (&mut v_ptr as *mut u64).cast(),
                            (&mut pr_ptr as *mut u64).cast(),
                            (&mut pb as *mut u64).cast(),
                            (&mut gamma as *mut u64).cast(),
                        ],
                    )?;
                }
            }
        }
        Ok(())
    }

    fn forward(&mut self, input: CUdeviceptr, output: CUdeviceptr, stream: CUstream) -> Result<()> {
        let pixels = self.padded.pixels() as i32;
        let mut h = self.padded.h;
        let mut w = self.padded.w;
        let mut sh = self.shape.h;
        let mut sw = self.shape.w;
        let norm_ptr = self.normalized.as_ptr();
        let proj_ptr = self.projected.as_ptr();
        let init_ptr = self.initial.as_ptr();
        let state_ptr = self.state.as_ptr();
        let red_ptr = self.reduced.as_ptr();

        {
            let mut n_ptr = norm_ptr;
            let mut in_ptr = input;
            self.elementwise(
                stream,
                if self.fp16 {
                    KernelFn::PackF16
                } else {
                    KernelFn::PackF32
                },
                pixels * (RGB_LANES as i32),
                &mut [
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut in_ptr as *mut u64).cast(),
                    (&mut sh as *mut i32).cast(),
                    (&mut sw as *mut i32).cast(),
                    (&mut h as *mut i32).cast(),
                    (&mut w as *mut i32).cast(),
                ],
            )?;
        }

        let first_filter = self.device_model.first;
        self.conv(
            proj_ptr,
            norm_ptr,
            ConvDims {
                h,
                w,
                cin: RGB_LANES,
                cout: CHANNELS,
            },
            first_filter,
        )?;

        let groups = self.device_model.groups;
        let first_block = groups[0].full[0];
        {
            let mut st = state_ptr;
            let mut ini = init_ptr;
            let mut n_ptr = norm_ptr;
            let mut pr = proj_ptr;
            let mut fb = self.weights + (first_filter.bias as u64);
            let mut nw = self.weights + (first_block.norm_weight as u64);
            let mut nb = self.weights + (first_block.norm_bias as u64);
            let mut px = pixels;
            let mut params: [*mut c_void; 8] = [
                (&mut st as *mut u64).cast(),
                (&mut ini as *mut u64).cast(),
                (&mut n_ptr as *mut u64).cast(),
                (&mut pr as *mut u64).cast(),
                (&mut fb as *mut u64).cast(),
                (&mut nw as *mut u64).cast(),
                (&mut nb as *mut u64).cast(),
                (&mut px as *mut i32).cast(),
            ];
            self.launch(stream, KernelFn::InputBiasNorm, pixels * 32, &mut params)?;
        }

        for g in 0..groups.len() {
            let group = groups[g];
            self.run_blocks(stream, &group.full, state_ptr, h, w, FULL_HIDDEN)?;
            self.conv(
                proj_ptr,
                state_ptr,
                ConvDims {
                    h,
                    w,
                    cin: CHANNELS,
                    cout: CHANNELS / 4,
                },
                group.down,
            )?;
            {
                let mut r_ptr = red_ptr;
                let mut n_ptr = norm_ptr;
                let mut pr = proj_ptr;
                let mut db = self.weights + (group.down.bias as u64);
                let mut nw = self.weights + (group.reduced[0].norm_weight as u64);
                let mut nb = self.weights + (group.reduced[0].norm_bias as u64);
                let mut hh = h / 2;
                let mut ww = w / 2;
                let mut px = pixels / 4;
                let mut params: [*mut c_void; 9] = [
                    (&mut r_ptr as *mut u64).cast(),
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut pr as *mut u64).cast(),
                    (&mut db as *mut u64).cast(),
                    (&mut nw as *mut u64).cast(),
                    (&mut nb as *mut u64).cast(),
                    (&mut hh as *mut i32).cast(),
                    (&mut ww as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ];
                self.launch(stream, KernelFn::ReduceNorm, (pixels / 4) * 32, &mut params)?;
            }
            self.run_blocks(
                stream,
                &group.reduced,
                red_ptr,
                h / 2,
                w / 2,
                REDUCED_HIDDEN,
            )?;
            self.conv(
                proj_ptr,
                red_ptr,
                ConvDims {
                    h: h / 2,
                    w: w / 2,
                    cin: CHANNELS,
                    cout: 4 * CHANNELS,
                },
                group.up,
            )?;
            if g + 1 < groups.len() {
                let next_block = groups[g + 1].full[0];
                let mut st = state_ptr;
                let mut n_ptr = norm_ptr;
                let mut pr = proj_ptr;
                let mut ub = self.weights + (group.up.bias as u64);
                let mut nw = self.weights + (next_block.norm_weight as u64);
                let mut nb = self.weights + (next_block.norm_bias as u64);
                let mut hh = h;
                let mut ww = w;
                let mut px = pixels;
                let mut params: [*mut c_void; 9] = [
                    (&mut st as *mut u64).cast(),
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut pr as *mut u64).cast(),
                    (&mut ub as *mut u64).cast(),
                    (&mut nw as *mut u64).cast(),
                    (&mut nb as *mut u64).cast(),
                    (&mut hh as *mut i32).cast(),
                    (&mut ww as *mut i32).cast(),
                    (&mut px as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    KernelFn::ExpandResidualNorm,
                    pixels * 32,
                    &mut params,
                )?;
            } else {
                let mut st = state_ptr;
                let mut ini = init_ptr;
                let mut pr = proj_ptr;
                let mut ub = self.weights + (group.up.bias as u64);
                let mut hh = h;
                let mut ww = w;
                self.elementwise(
                    stream,
                    KernelFn::ExpandResidualAdd,
                    pixels * (CHANNELS as i32),
                    &mut [
                        (&mut st as *mut u64).cast(),
                        (&mut ini as *mut u64).cast(),
                        (&mut pr as *mut u64).cast(),
                        (&mut ub as *mut u64).cast(),
                        (&mut hh as *mut i32).cast(),
                        (&mut ww as *mut i32).cast(),
                    ],
                )?;
            }
        }

        let last_filter = self.device_model.last;
        self.conv(
            proj_ptr,
            state_ptr,
            ConvDims {
                h,
                w,
                cin: CHANNELS,
                cout: 3 * (SCALE as usize) * (SCALE as usize),
            },
            last_filter,
        )?;
        let mut out_ptr = output;
        let mut pr = proj_ptr;
        let mut lb = self.weights + (last_filter.bias as u64);
        let mut out_h = SCALE * self.shape.h;
        let mut out_w = SCALE * self.shape.w;
        self.elementwise(
            stream,
            if self.fp16 {
                KernelFn::OutputF16
            } else {
                KernelFn::OutputF32
            },
            (self.shape.pixels() as i32) * 3 * SCALE * SCALE,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut pr as *mut u64).cast(),
                (&mut lb as *mut u64).cast(),
                (&mut out_h as *mut i32).cast(),
                (&mut out_w as *mut i32).cast(),
                (&mut h as *mut i32).cast(),
                (&mut w as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    fn execute(&mut self, input: CUdeviceptr, output: CUdeviceptr, target: CUstream) -> Result<()> {
        if let Some(exec) = &self.executable {
            let input_bytes = self.shape.rgb_bytes(self.fp16) as usize;
            if input != self.stage_in.as_ptr() {
                memcpy_d_to_d_async(self.stage_in.as_ptr(), input, input_bytes, target)?;
            }
            exec.launch(target)?;
            if output != self.stage_out.as_ptr() {
                memcpy_d_to_d_async(
                    output,
                    self.stage_out.as_ptr(),
                    input_bytes * (SCALE as usize) * (SCALE as usize),
                    target,
                )?;
            }
            return Ok(());
        }
        self.bind_stream(target)?;
        self.forward(input, output, target)
    }
}

impl Drop for MoesrSession {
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

impl KernelSession for MoesrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "moesr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 2,
            minimum: 2,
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
        let concrete = checked_shape(request)?;
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = concrete.rgb_bytes(self.fp16);
        io.output.shape = MoesrShape {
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
        let p = concrete.padded();
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let sizes = self.activation_sizes(p);
        let act_bytes: usize = sizes.iter().sum();
        Ok(MemoryInfo {
            buffer_bytes: [
                self.device_model.bytes as u64,
                act_bytes as u64,
                if self.shape == concrete {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                if self.graph {
                    concrete.rgb_bytes(self.fp16) * (1 + (SCALE as u64) * (SCALE as u64))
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
        let input_bytes = concrete.rgb_bytes(self.fp16) as usize;
        let output_bytes = input_bytes * (SCALE as usize) * (SCALE as usize);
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
            info.prepared_input = Some(self.padded.nchw());
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = self.workspace_bytes as u64;
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                self.shape.rgb_bytes(self.fp16) * (1 + (SCALE as u64) * (SCALE as u64))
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
        let base = if self.fp16 {
            if self.fused_gate {
                "MoESR fused NHWC FP16"
            } else {
                "MoESR NHWC FP16"
            }
        } else if self.fused_gate {
            "MoESR fused NHWC mixed precision"
        } else {
            "MoESR NHWC mixed precision"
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
            ("fused_gate", i64::from(self.fused_gate)),
            (
                "peak_plan_workspace_bytes",
                self.peak_workspace_bytes as i64,
            ),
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
            cudnn_owned: Some(cudnn_owned),
            stream,
            complete,
            timing,
            model: self.model.clone(),
            device_model: self.device_model.clone(),
            model_path: self.model_path.clone(),
            model_digest: self.model_digest,
            fp16: self.fp16,
            accumulate_fp16: self.accumulate_fp16,
            fused_gate: self.fused_gate,
            graph: self.graph,
            pending: false,
            workspace_limit: self.workspace_limit,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            initial: DeviceBuffer::empty(ctx),
            state: DeviceBuffer::empty(ctx),
            reduced: DeviceBuffer::empty(ctx),
            normalized: DeviceBuffer::empty(ctx),
            projected: DeviceBuffer::empty(ctx),
            gated: DeviceBuffer::empty(ctx),
            shape: MoesrShape::default(),
            padded: MoesrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::MoESR.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}

/// Source and packed filters of one dense 3x3 conv copy, with their channel counts.
#[derive(Clone, Copy)]
struct DenseCopy {
    to: Filter,
    from: Filter,
    cin: usize,
    cout: usize,
    /// Input channel stride of the packed filter.
    to_cin: usize,
}

/// Stream and plane shared by the fused expand/gate/project kernels of one block.
#[derive(Clone, Copy)]
struct FusedLaunch {
    stream: CUstream,
    h: i32,
    w: i32,
    pixels: i32,
    full: bool,
}
