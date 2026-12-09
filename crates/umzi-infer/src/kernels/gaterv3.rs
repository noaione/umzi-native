use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use sha2::{Digest as Sha2Digest, Sha256};
use umzi_common::binary::BinaryReader;
use umzi_common::model::{Dtype, IoDesc, TensorDesc};
use umzi_common::plan_cache::PLAN_FORMAT_VERSION;
use umzi_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
use umzi_cuda::kernels::kernel_images;
use umzi_cuda::sys::cublaslt::{CUBLAS_STATUS_SUCCESS, CUDA_R_16F};
use umzi_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUmodule, CUstream};
use umzi_cuda::sys::cudnn::{
    CUDNN_CONVOLUTION_FWD_ALGO_COUNT, CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_FMA_MATH,
    CUDNN_STATUS_SUCCESS, CUDNN_TENSOR_NHWC, CUDNN_TENSOR_OP_MATH,
};
use umzi_cuda::{
    ConvChoice, ConvShape, CublasLtGemmPlan, CublasLtHandleGuard, CudaError, CudaEvent,
    CudaGraphExec, CudaModule, CudaPlanCache, CudaRuntime, CudaStream, CudnnDescriptor,
    CudnnHandleGuard, CudnnLegacyConv, CudnnSiluPlan, DeviceBuffer, GemmChoice, GemmDesc, GemmIo,
    MatrixShape, PinnedBuffer, PlanCacheStatus, PlanShape, PrimaryContext, check_cublas,
    check_cudnn, cublaslt_version, device_used_bytes, device_vram_info, drain_failure,
    func_num_regs, hash_driver_version, launch_kernel, memcpy_d_to_d_async, memset_d8_async,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const TILE: i32 = 128;
const DEFAULT_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;
const THREADS: i32 = 256;
const GATE_POOL_CHUNK: i32 = 64;
const BAD_TIMING: f32 = 1e30;
const PLAN_SCHEMA: u32 = 1;

const GT_CREATE_GRAPH: u32 = 1;
const GT_CREATE_FP16: u32 = 2;
const GT_CREATE_FUSE_SILU: u32 = 4;
const GT_CREATE_TUNE_PROJECTIONS: u32 = 8;
const GT_CREATE_FUSE_GATE_POOL: u32 = 16;
const GT_CREATE_FP16_QKV: u32 = 32;

const STAT_REPLAY_TUNED_SHAPES: usize = 0;
const STAT_FUSED_GATE_POOL_SITES: usize = 1;
const STAT_FP16_QKV_PROJECTIONS: usize = 2;
const STAT_SPLIT_GATE_REGISTERS: usize = 3;
const STAT_FUSED_GATE_REGISTERS: usize = 4;
const STAT_COUNT: usize = 5;

const GATE_OPTIONS: [(&str, u32); 4] = [
    ("fuse_silu", GT_CREATE_FUSE_SILU),
    ("tune_projections", GT_CREATE_TUNE_PROJECTIONS),
    ("fuse_gate_pool", GT_CREATE_FUSE_GATE_POOL),
    ("fp16_qkv", GT_CREATE_FP16_QKV),
];

const GATE_STATS: [&str; 9] = [
    "replay_tuned_shapes",
    "fused_gate_pool_sites",
    "fp16_qkv_projections",
    "split_gate_registers",
    "fused_gate_registers",
    "fused_silu_count",
    "timed_plans",
    "plan_workspace_bytes",
    "peak_plan_workspace_bytes",
];

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
enum OpKind {
    Pack = 0,
    Conv = 1,
    Rms = 2,
    Local = 3,
    MeanProject = 4,
    LocalSkip = 5,
    Inception = 6,
    GlobalSkip = 7,
    Shuffle = 8,
    Concat = 9,
    Silu = 10,
    Span = 11,
    Depthwise = 12,
    Attention = 13,
    Gate = 14,
    Add = 15,
    Rgb = 16,
    ShuffleConcat = 17,
}

impl OpKind {
    fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Pack),
            1 => Some(Self::Conv),
            2 => Some(Self::Rms),
            3 => Some(Self::Local),
            4 => Some(Self::MeanProject),
            5 => Some(Self::LocalSkip),
            6 => Some(Self::Inception),
            7 => Some(Self::GlobalSkip),
            8 => Some(Self::Shuffle),
            9 => Some(Self::Concat),
            10 => Some(Self::Silu),
            11 => Some(Self::Span),
            12 => Some(Self::Depthwise),
            13 => Some(Self::Attention),
            14 => Some(Self::Gate),
            15 => Some(Self::Add),
            16 => Some(Self::Rgb),
            17 => Some(Self::ShuffleConcat),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct TensorSpec {
    level: i32,
    channels: i32,
}

#[derive(Clone, Copy, Default)]
struct TensorGeom {
    h: i32,
    w: i32,
    c: i32,
    offset: i32,
}

impl TensorGeom {
    const fn pixels(self) -> i32 {
        self.h * self.w
    }

    const fn elements(self) -> i32 {
        self.pixels() * self.c
    }
}

#[derive(Clone, Copy)]
struct Op {
    kind: OpKind,
    out: i32,
    input: [i32; 4],
    weight: [i32; 3],
    x: i32,
    y: i32,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct GateShape {
    n: i32,
    h: i32,
    w: i32,
}

impl GateShape {
    fn checked_dims(n: u32, h: u32, w: u32) -> Result<Self> {
        if n == 0
            || h == 0
            || w == 0
            || n > i32::MAX as u32
            || h > (i32::MAX - 15) as u32
            || w > (i32::MAX - 15) as u32
        {
            return Err(InferError::InvalidArgument(
                "Batch, height and width must be positive and fit native indexing".into(),
            ));
        }
        Ok(Self {
            n: n as i32,
            h: h as i32,
            w: w as i32,
        })
    }

    const fn padded(self, alignment: i32) -> Self {
        let round_up = alignment - 1;
        Self {
            n: self.n,
            h: (self.h + round_up) / alignment * alignment,
            w: (self.w + round_up) / alignment * alignment,
        }
    }

    const fn rgb_bytes(self, fp16: bool) -> u64 {
        (self.n as u64) * (self.h as u64) * (self.w as u64) * 3 * if fp16 { 2 } else { 4 }
    }
}

struct ResolvedModel {
    tensors: Vec<TensorGeom>,
    arena_bytes: usize,
    alias_target: Vec<i32>,
    conv_ld_in: Vec<i32>,
    fused_concat: Vec<bool>,
    inplace_inception: Vec<bool>,
    skip_alloc: Vec<bool>,
}

struct ModelFile {
    specs: Vec<TensorSpec>,
    last_use: Vec<usize>,
    padding_alignment: i32,
    content_digest: Digest,
    weight_bytes: usize,
    ops: Vec<Op>,
}

impl ModelFile {
    fn parse(package: &ModelPackage) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV3 model payload version".into(),
            ));
        }
        let architecture = package.section(1);
        let schedule = package.section(2);
        let weights = package.section(3);
        let checkpoint = package.section(4);
        if architecture.len() != 32 || (!checkpoint.is_empty() && checkpoint.len() != 32) {
            return Err(InferError::InvalidArgument(
                "Invalid GateRV3 model metadata size".into(),
            ));
        }
        let mut reader = BinaryReader::new(architecture);
        let input_channels = reader.read_u32()?;
        let scale = reader.read_u32()?;
        let height_alignment = reader.read_u32()?;
        let width_alignment = reader.read_u32()?;
        let base_channels = reader.read_u32()?;
        let output_channels = reader.read_u32()?;
        if input_channels != 3
            || output_channels != 3
            || scale != 1
            || base_channels != 32
            || (height_alignment != 8 && height_alignment != 16)
            || height_alignment != width_alignment
        {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV3 model architecture or padding alignment".into(),
            ));
        }
        let padding_alignment = height_alignment as i32;
        let tensors = reader.read_u32()? as usize;
        let operations = reader.read_u32()? as usize;
        if !(2..=2000).contains(&operations)
            || tensors != operations + 1
            || schedule.len() != tensors * 8 + operations * 44
            || weights.is_empty()
            || weights.len() > (256usize << 20)
        {
            return Err(InferError::InvalidArgument(
                "Invalid GateRV3 execution data or weights".into(),
            ));
        }

        let mut sr = BinaryReader::new(schedule);
        let mut specs = Vec::with_capacity(tensors);
        for _ in 0..tensors {
            specs.push(TensorSpec {
                level: sr.read_i32()?,
                channels: sr.read_i32()?,
            });
        }
        let mut ops = Vec::with_capacity(operations);
        for i in 0..operations {
            let kind_raw = sr.read_i32()?;
            let kind = OpKind::from_i32(kind_raw).ok_or_else(|| {
                InferError::InvalidArgument(format!("Invalid native model operation {i}"))
            })?;
            let out = sr.read_i32()?;
            let input = [
                sr.read_i32()?,
                sr.read_i32()?,
                sr.read_i32()?,
                sr.read_i32()?,
            ];
            let weight = [sr.read_i32()?, sr.read_i32()?, sr.read_i32()?];
            let x = sr.read_i32()?;
            let y = sr.read_i32()?;
            ops.push(Op {
                kind,
                out,
                input,
                weight,
                x,
                y,
            });
        }

        let deepest_level = if padding_alignment == 8 { 3 } else { 4 };
        let mut max_level = 0i32;
        for spec in &specs {
            if spec.level < -1 || spec.level > deepest_level || !(1..=2560).contains(&spec.channels)
            {
                return Err(InferError::InvalidArgument(
                    "Invalid GateRV3 tensor description".into(),
                ));
            }
            max_level = max_level.max(spec.level);
        }
        if max_level != deepest_level {
            return Err(InferError::InvalidArgument(
                "GateRV3 padding alignment does not match the schedule depth".into(),
            ));
        }
        for spec in [specs[0], *specs.last().unwrap()] {
            if spec.level != 0 || spec.channels != 3 {
                return Err(InferError::InvalidArgument(
                    "Invalid GateRV3 RGB shape".into(),
                ));
            }
        }

        let mut model = Self {
            specs,
            last_use: Vec::new(),
            padding_alignment,
            content_digest: package.digest,
            weight_bytes: weights.len(),
            ops,
        };
        let test_tensors = model.tensor_shapes(GateShape {
            n: 1,
            h: 128,
            w: 128,
        })?;
        model.validate(&test_tensors)?;
        Ok(model)
    }

    fn tensor_shapes(&self, shape: GateShape) -> Result<Vec<TensorGeom>> {
        let mut tensors = Vec::with_capacity(self.specs.len());
        for spec in &self.specs {
            let h = if spec.level < 0 {
                1
            } else {
                shape.h >> spec.level
            };
            let w = if spec.level < 0 {
                1
            } else {
                shape.w >> spec.level
            };
            let limit = (i32::MAX - 256) / spec.channels / shape.n;
            if h <= 0 || w <= 0 || h > limit / w {
                return Err(InferError::InvalidArgument(
                    "Requested shape exceeds native tensor indexing limits".into(),
                ));
            }
            tensors.push(TensorGeom {
                h,
                w,
                c: spec.channels,
                offset: -1,
            });
        }
        Ok(tensors)
    }

    const fn padded(&self, shape: GateShape) -> GateShape {
        shape.padded(self.padding_alignment)
    }

    fn check_shape(&self, shape: GateShape) -> Result<()> {
        let _ = self.tensor_shapes(shape)?;
        Ok(())
    }

    fn validate(&mut self, tensors: &[TensorGeom]) -> Result<()> {
        self.last_use.resize(tensors.len(), 0);
        let ops_len = self.ops.len();
        for i in 0..ops_len {
            let op = self.ops[i];
            let err = || InferError::InvalidArgument(format!("Invalid native model operation {i}"));
            let require = |cond: bool| if cond { Ok(()) } else { Err(err()) };

            require(op.out as usize == i + 1 && op.input[0] >= 0)?;
            let mut ended = false;
            let mut count = 0usize;
            for id in op.input {
                require(id >= -1 && id <= i as i32 && (!ended || id == -1))?;
                ended |= id < 0;
                if id < 0 {
                    continue;
                }
                self.last_use[id as usize] = i;
                count += 1;
            }
            self.last_use[op.out as usize] = i;
            for id in op.weight {
                require(
                    id == -1 || (id >= 0 && id % 256 == 0 && (id as usize) < self.weight_bytes),
                )?;
            }

            let a = tensors[op.input[0] as usize];
            let y = tensors[op.out as usize];
            let b = tensors[if count > 1 {
                op.input[1] as usize
            } else {
                op.input[0] as usize
            }];
            let spatial = |x: TensorGeom, y: TensorGeom| x.h == y.h && x.w == y.w;
            let same = |x: TensorGeom, y: TensorGeom| spatial(x, y) && x.c == y.c;
            let check_weight = |slot: usize, size: usize, optional: bool| -> Result<()> {
                let offset = op.weight[slot];
                if offset < 0 {
                    require(optional)
                } else {
                    require(size <= self.weight_bytes - (offset as usize))
                }
            };
            let local_channels = |c: i32| matches!(c, 32 | 64 | 128 | 256);

            require(if i == 0 {
                op.kind == OpKind::Pack
            } else {
                op.kind != OpKind::Pack
            })?;
            require(if i + 1 == ops_len {
                op.kind == OpKind::Rgb
            } else {
                op.kind != OpKind::Rgb
            })?;

            match op.kind {
                OpKind::Pack => require(count == 1 && a.c == 3 && y.c == 8 && spatial(a, y))?,
                OpKind::Conv => {
                    require(
                        count == 1
                            && spatial(a, y)
                            && (op.x == 1 || op.x == 3)
                            && op.y >= 0
                            && op.y < a.c
                            && (op.x == 1 || op.y == 0)
                            && (a.c - op.y) % 8 == 0
                            && op.y % 8 == 0
                            && y.c % 8 == 0,
                    )?;
                    let w_sz = ((a.c - op.y) as usize)
                        * (y.c as usize)
                        * (op.x as usize)
                        * (op.x as usize)
                        * 2;
                    check_weight(0, w_sz, false)?;
                    check_weight(1, (y.c as usize) * 2, true)?;
                }
                OpKind::Rms => {
                    require(same(a, y) && (local_channels(y.c) || y.c == 512))?;
                    if count > 1 {
                        require(
                            i > 0
                                && op.input[0] as usize == i
                                && matches!(
                                    self.ops[i - 1].kind,
                                    OpKind::LocalSkip | OpKind::GlobalSkip
                                ),
                        )?;
                        let previous = self.ops[i - 1].input;
                        for j in 1..4 {
                            require(op.input[j] == previous[j - 1])?;
                        }
                    } else {
                        require(
                            i == 0
                                || !matches!(
                                    self.ops[i - 1].kind,
                                    OpKind::LocalSkip | OpKind::GlobalSkip
                                ),
                        )?;
                    }
                    check_weight(0, (y.c as usize) * 2, false)?;
                    check_weight(1, (y.c as usize) * 2, false)?;
                }
                OpKind::Local => {
                    require(count == 1 && spatial(a, y) && local_channels(y.c) && a.c == 2 * y.c)?;
                    check_weight(0, (y.c as usize) * 72, false)?;
                    check_weight(1, (y.c as usize) * 4, false)?;
                }
                OpKind::MeanProject => {
                    require(
                        count == 1 && y.h == 1 && y.w == 1 && local_channels(y.c) && a.c == y.c,
                    )?;
                    check_weight(0, (y.c as usize) * (y.c as usize) * 2, false)?;
                    check_weight(1, (y.c as usize) * 2, false)?;
                }
                OpKind::LocalSkip => {
                    require(
                        count == 3
                            && local_channels(y.c)
                            && same(a, y)
                            && same(tensors[op.input[2] as usize], y)
                            && b.h == 1
                            && b.w == 1
                            && b.c == y.c,
                    )?;
                    check_weight(0, (y.c as usize) * 2, false)?;
                }
                OpKind::Inception => {
                    let c = 2 * y.c / 3;
                    require(
                        count == 1
                            && spatial(a, y)
                            && local_channels(c)
                            && y.c == 3 * c / 2
                            && a.c == 2 * y.c,
                    )?;
                    check_weight(0, 31 * ((c / 8) as usize) * 2, false)?;
                    check_weight(1, 3 * ((c / 8) as usize) * 2, false)?;
                }
                OpKind::GlobalSkip => {
                    require(
                        (count == 1 || count == 2)
                            && same(a, y)
                            && (local_channels(y.c) || y.c == 512),
                    )?;
                    if count == 2 {
                        require(same(b, y))?;
                        check_weight(0, (y.c as usize) * 2, false)?;
                    }
                }
                OpKind::Shuffle => {
                    require(
                        count == 1
                            && op.x == 0
                            && a.h == y.h * 2
                            && a.w == y.w * 2
                            && y.c == a.c * 4,
                    )?;
                }
                OpKind::Concat => {
                    let mut channels = 0i32;
                    for j in 0..count {
                        let input = tensors[op.input[j] as usize];
                        require(spatial(input, y) && input.c % 8 == 0)?;
                        channels += input.c;
                    }
                    require(channels == y.c && count >= 2)?;
                }
                OpKind::Silu => require(count == 1 && same(a, y) && y.c % 2 == 0)?,
                OpKind::Span | OpKind::Add => {
                    require(count == 2 && same(a, y) && same(b, y) && y.c % 2 == 0)?
                }
                OpKind::Depthwise => {
                    require(count == 1 && spatial(a, y) && a.c == 2560 && y.c == 1536)?;
                    check_weight(0, 9 * 1536 * 2, false)?;
                    check_weight(1, 1536 * 2, false)?;
                }
                OpKind::Attention => {
                    require(count == 1 && spatial(a, y) && a.c == 1536 && y.c == 512)?;
                    check_weight(0, 16 * 4, true)?;
                }
                OpKind::Gate => {
                    require(
                        count == 2
                            && spatial(a, y)
                            && spatial(b, y)
                            && a.c == 2560
                            && b.c == 512
                            && y.c == 768,
                    )?;
                }
                OpKind::Rgb => {
                    require(
                        count == 2
                            && op.input[1] == 0
                            && spatial(a, y)
                            && same(b, y)
                            && a.c == 8
                            && y.c == 3,
                    )?;
                    check_weight(0, 4, false)?;
                    check_weight(1, 2, false)?;
                }
                OpKind::ShuffleConcat => {
                    require(
                        count == 2
                            && a.h * 2 == y.h
                            && a.w * 2 == y.w
                            && spatial(b, y)
                            && local_channels(y.c / 2)
                            && y.c == 2 * b.c
                            && a.c == 2 * y.c,
                    )?;
                }
            }
        }
        for i in 0..ops_len.saturating_sub(1) {
            if self.ops[i].kind == OpKind::Conv
                && self.ops[i].x == 3
                && self.ops[i + 1].kind == OpKind::Silu
            {
                let source = self.ops[i].input[0] as usize;
                self.last_use[source] = self.last_use[source].max(i + 1);
            }
        }
        Ok(())
    }

    fn resolve(&self, shape: GateShape) -> Result<ResolvedModel> {
        let mut tensors = self.tensor_shapes(shape)?;
        let num_tensors = tensors.len();
        let mut uses = vec![0i32; num_tensors];
        for op in &self.ops {
            for &id in &op.input {
                if id >= 0 {
                    uses[id as usize] += 1;
                }
            }
        }
        let mut effective_last = self.last_use.clone();
        let mut alias_target = vec![-1i32; num_tensors];
        let mut skip_alloc = vec![false; num_tensors];
        let mut fused_concat = vec![false; self.ops.len()];
        let mut inplace_inception = vec![false; self.ops.len()];
        let mut conv_ld_in: Vec<i32> = self
            .ops
            .iter()
            .map(|op| tensors[op.input[0] as usize].c)
            .collect();

        for i in 0..self.ops.len().saturating_sub(1) {
            let cat = self.ops[i];
            let next = self.ops[i + 1];
            if cat.kind != OpKind::Concat
                || next.kind != OpKind::Conv
                || next.x != 1
                || next.y != 0
                || next.input[0] != cat.out
                || uses[cat.out as usize] != 1
            {
                continue;
            }
            let mut internal_inputs = true;
            for &id in &cat.input {
                if id == 0 || id >= (num_tensors as i32 - 1) {
                    internal_inputs = false;
                }
            }
            if !internal_inputs {
                continue;
            }
            fused_concat[i] = true;
            skip_alloc[cat.out as usize] = true;
            for &id in &cat.input {
                if id >= 0 {
                    let uid = id as usize;
                    effective_last[uid] = effective_last[uid].max(i + 1);
                }
            }
        }

        for i in 0..self.ops.len() {
            let op = self.ops[i];
            if op.kind != OpKind::Inception
                || op.input[1] >= 0
                || self.specs[op.out as usize].level != 0
            {
                continue;
            }
            let in_id = op.input[0];
            let out_id = op.out;
            if in_id <= 0
                || in_id + 1 >= num_tensors as i32
                || uses[in_id as usize] != 1
                || effective_last[in_id as usize] != i
            {
                continue;
            }
            let mut conv_consumers_only = true;
            for &consumer in &self.ops[(i + 1)..] {
                for (slot, &cid) in consumer.input.iter().enumerate() {
                    if cid != out_id {
                        continue;
                    }
                    if slot != 0
                        || consumer.kind != OpKind::Conv
                        || consumer.x != 1
                        || consumer.y != 0
                        || consumer.input[1] >= 0
                    {
                        conv_consumers_only = false;
                    }
                }
            }
            if !conv_consumers_only {
                continue;
            }
            inplace_inception[i] = true;
            skip_alloc[out_id as usize] = true;
            alias_target[out_id as usize] = in_id;
            effective_last[in_id as usize] =
                effective_last[in_id as usize].max(effective_last[out_id as usize]);
            for c in (i + 1)..self.ops.len() {
                if self.ops[c].input[0] == out_id {
                    conv_ld_in[c] = tensors[in_id as usize].c;
                }
            }
        }

        #[derive(Clone, Copy)]
        struct Lifetime {
            id: usize,
            first: usize,
            last: usize,
            bytes: usize,
        }
        let mut lifetimes = Vec::new();
        for i in 1..(num_tensors - 1) {
            if skip_alloc[i] {
                continue;
            }
            let mut first = i - 1;
            if self.ops[first].kind == OpKind::Rms && self.ops[first].input[1] >= 0 {
                first -= 1;
            }
            let bytes = ((tensors[i].elements() as usize) * 2 + 255) & !255;
            lifetimes.push(Lifetime {
                id: i,
                first,
                last: effective_last[i],
                bytes,
            });
        }

        let pack_classic = || -> (Vec<i32>, usize) {
            let mut ordered = lifetimes.clone();
            ordered.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.first.cmp(&b.first)));
            let mut offsets = vec![0i32; num_tensors];
            let mut extent = 0usize;
            for idx in 0..ordered.len() {
                let cursor = ordered[idx];
                let mut conflicts: Vec<(usize, usize)> = Vec::new();
                for &other in &ordered[..idx] {
                    if cursor.first <= other.last && other.first <= cursor.last {
                        conflicts.push((offsets[other.id] as usize, other.bytes));
                    }
                }
                conflicts.sort_unstable();
                let mut offset = 0usize;
                for (start, bytes) in conflicts {
                    if offset + cursor.bytes <= start {
                        break;
                    }
                    offset = offset.max(start + bytes);
                }
                offsets[cursor.id] = if offset > i32::MAX as usize {
                    -1
                } else {
                    offset as i32
                };
                extent = extent.max(offset + cursor.bytes);
            }
            (offsets, extent)
        };

        let pack_bounded = || -> (Vec<i32>, usize) {
            let mut peak_live = 0usize;
            for step in 0..self.ops.len() {
                let live: usize = lifetimes
                    .iter()
                    .filter(|t| t.first <= step && step <= t.last)
                    .map(|t| t.bytes)
                    .sum();
                peak_live = peak_live.max(live);
            }
            let mut ordered = lifetimes.clone();
            ordered.sort_by(|a, b| {
                b.bytes.cmp(&a.bytes).then_with(|| {
                    let span_a = a.last - a.first;
                    let span_b = b.last - b.first;
                    span_b.cmp(&span_a).then_with(|| a.first.cmp(&b.first))
                })
            });
            let mut offsets = vec![0i32; num_tensors];
            let mut extent = 0usize;
            for idx in 0..ordered.len() {
                let cursor = ordered[idx];
                let mut conflicts: Vec<(usize, usize)> = Vec::new();
                for &other in &ordered[..idx] {
                    if cursor.first <= other.last && other.first <= cursor.last {
                        conflicts.push((offsets[other.id] as usize, other.bytes));
                    }
                }
                conflicts.sort_unstable();
                let mut gaps: Vec<(usize, usize)> = Vec::new();
                let mut off = 0usize;
                for (start, bytes) in conflicts {
                    if off + cursor.bytes <= start {
                        gaps.push((off, start));
                    }
                    off = off.max(start + bytes);
                }
                gaps.push((off, peak_live));
                let mut chosen = off;
                let mut placed_top = false;
                if cursor.bytes >= peak_live / 2 {
                    for &(lo, hi_raw) in gaps.iter().rev() {
                        let hi = hi_raw.min(peak_live);
                        if hi >= lo + cursor.bytes {
                            chosen = hi - cursor.bytes;
                            placed_top = true;
                            break;
                        }
                    }
                }
                if !placed_top {
                    for &(lo, hi) in &gaps {
                        if hi >= lo + cursor.bytes {
                            chosen = lo;
                            break;
                        }
                    }
                }
                offsets[cursor.id] = if chosen > i32::MAX as usize {
                    -1
                } else {
                    chosen as i32
                };
                extent = extent.max(chosen + cursor.bytes);
            }
            (offsets, extent)
        };

        let (classic_offsets, classic_extent) = pack_classic();
        let (bounded_offsets, bounded_extent) = pack_bounded();
        let (chosen_offsets, extent) = if bounded_extent < classic_extent {
            (bounded_offsets, bounded_extent)
        } else {
            (classic_offsets, classic_extent)
        };

        for t in &lifetimes {
            if chosen_offsets[t.id] < 0 {
                return Err(InferError::InvalidArgument(
                    "Requested shape exceeds native arena offset limits".into(),
                ));
            }
            tensors[t.id].offset = chosen_offsets[t.id];
        }
        for i in 1..(num_tensors - 1) {
            if alias_target[i] >= 0 {
                tensors[i].offset = tensors[alias_target[i] as usize].offset;
            }
        }
        Ok(ResolvedModel {
            tensors,
            arena_bytes: extent * (shape.n as usize),
            alias_target,
            conv_ld_in,
            fused_concat,
            inplace_inception,
            skip_alloc,
        })
    }
}

struct MatmulPlan {
    plan: CublasLtGemmPlan,
    input_tensor: usize,
    weight_offset: usize,
    accumulate: bool,
}

struct ActiveRunner {
    context: umzi_cuda::sys::cuda::CUcontext,
    module: CUmodule,
    stream: CudaStream,
    timing: [CudaEvent; 2],
    weights: CUdeviceptr,
    cudnn: umzi_cuda::sys::cudnn::CudnnHandle,
    blas: umzi_cuda::sys::cublaslt::CublasLtHandle,
    batch: i32,
    height: i32,
    width: i32,
    fp16: bool,
    fuse_silu: bool,
    tune_projections: bool,
    fuse_gate_pool: bool,
    fp16_qkv: bool,
    io_bytes: usize,
    weight_bytes: usize,
    arena_bytes: usize,
    workspace_bytes: usize,
    peak_workspace_bytes: usize,
    scratch_limit_bytes: usize,
    tuning_arena_cleared: bool,
    arena: DeviceBuffer,
    scratch: DeviceBuffer,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    host_input: PinnedBuffer,
    host_output: PinnedBuffer,
    executable: Option<CudaGraphExec>,
    tensors: Vec<TensorGeom>,
    conv_ld_in: Vec<i32>,
    fused_concat: Vec<bool>,
    inplace_inception: Vec<bool>,
    conv3x3_fused: Vec<u8>,
    ops: Vec<Op>,
    addresses: Vec<CUdeviceptr>,
    convolutions: BTreeMap<PlanShape, CudnnLegacyConv>,
    conv_key_by_op: Vec<Option<PlanShape>>,
    matmuls: Vec<Vec<MatmulPlan>>,
    gemm_algorithms: BTreeMap<PlanShape, GemmChoice>,
    kernels: HashMap<String, CUfunction>,
    kernel_by_op: Vec<Option<CUfunction>>,
    add_bias: CUfunction,
    mean_project: CUfunction,
    dynamic_mean_project: Option<CUfunction>,
    gate_pool_kernel: Option<CUfunction>,
    apply_channel_attention: Option<CUfunction>,
    pool_fused: Vec<bool>,
    silu_plan: Option<CudnnSiluPlan>,
    silu_sites: Vec<usize>,
    silu_bindings: Vec<Option<CudnnDescriptor>>,
    fused_silu_count: i32,
    timed_plans: i32,
    setup_ms: [f64; 4],
    startup_used: [u64; 4],
    optimization_stats: [i32; STAT_COUNT],
    plan_key: Digest,
    plan_cache: CudaPlanCache,
    fusion_diagnostic: String,
}

unsafe impl Send for ActiveRunner {}

impl ActiveRunner {
    fn initialize_shape(
        shared: &SharedResources,
        shape: GateShape,
        cudnn: umzi_cuda::sys::cudnn::CudnnHandle,
        blas: umzi_cuda::sys::cublaslt::CublasLtHandle,
        resolved: ResolvedModel,
    ) -> Result<Self> {
        let flags = shared.flags;
        let selected_device = shared.primary.device;
        let context = shared.primary.context;
        let module = shared.module.raw();
        let weights = shared.weights.as_ptr();
        let model = &shared.model;
        let workspace_limit = shared.workspace_limit;

        let stage_start = Instant::now();
        let fp16 = (flags & GT_CREATE_FP16) != 0;
        let fuse_silu = (flags & GT_CREATE_FUSE_SILU) != 0;
        let tune_projections = (flags & GT_CREATE_TUNE_PROJECTIONS) != 0;
        let fuse_gate_pool = (flags & GT_CREATE_FUSE_GATE_POOL) != 0;
        let fp16_qkv = !fp16 && (flags & GT_CREATE_FP16_QKV) != 0;
        let io_bytes = (shape.rgb_bytes(fp16) / (shape.n as u64)) as usize;

        let stream = CudaStream::new_non_blocking(context)?;
        let timing = [
            CudaEvent::new(context, false)?,
            CudaEvent::new(context, false)?,
        ];
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.set_stream)(cudnn, stream.raw()) },
            "cudnnSetStream",
        )?;

        let mut plan_cache = CudaPlanCache::new(ModelFamily::GateRV3.id(), PLAN_SCHEMA, false);
        let mut plan_key = [0u8; 32];
        if let Some(dir) = &shared.cache
            && !dir.as_os_str().is_empty()
        {
            match Self::compute_plan_key(shared, shape, fp16, tune_projections, fp16_qkv) {
                Ok(key) => {
                    plan_key = key;
                    plan_cache.open(dir, "gaterv3", &plan_key);
                }
                Err(e) => plan_cache.unavailable(e.to_string()),
            }
        }

        let startup0 = device_used_bytes()?;
        let arena = DeviceBuffer::alloc(
            context,
            selected_device,
            resolved.arena_bytes,
            "activation arena",
        )?;
        let num_tensors = resolved.tensors.len();
        let mut addresses = vec![0u64; num_tensors];
        let arena_ptr = arena.as_ptr();
        for i in 1..(num_tensors - 1) {
            if resolved.alias_target[i] >= 0 {
                addresses[i] = addresses[resolved.alias_target[i] as usize];
            } else if !resolved.skip_alloc[i] {
                addresses[i] = arena_ptr + (resolved.tensors[i].offset as u64) * (shape.n as u64);
            }
        }

        let mut runner = Self {
            context,
            module,
            stream,
            timing,
            weights,
            cudnn,
            blas,
            batch: shape.n,
            height: shape.h,
            width: shape.w,
            fp16,
            fuse_silu,
            tune_projections,
            fuse_gate_pool,
            fp16_qkv,
            io_bytes,
            weight_bytes: model.weight_bytes,
            arena_bytes: resolved.arena_bytes,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            scratch_limit_bytes: workspace_limit,
            tuning_arena_cleared: false,
            arena,
            scratch: DeviceBuffer::empty(context),
            stage_in: DeviceBuffer::empty(context),
            stage_out: DeviceBuffer::empty(context),
            host_input: PinnedBuffer::alloc(0)?,
            host_output: PinnedBuffer::alloc(0)?,
            executable: None,
            tensors: resolved.tensors,
            conv_ld_in: resolved.conv_ld_in,
            fused_concat: resolved.fused_concat,
            inplace_inception: resolved.inplace_inception,
            conv3x3_fused: Vec::new(),
            ops: model.ops.clone(),
            addresses,
            convolutions: BTreeMap::new(),
            conv_key_by_op: Vec::new(),
            matmuls: Vec::new(),
            gemm_algorithms: BTreeMap::new(),
            kernels: HashMap::new(),
            kernel_by_op: Vec::new(),
            add_bias: CUfunction::NULL,
            mean_project: CUfunction::NULL,
            dynamic_mean_project: None,
            gate_pool_kernel: None,
            apply_channel_attention: None,
            pool_fused: Vec::new(),
            silu_plan: None,
            silu_sites: Vec::new(),
            silu_bindings: Vec::new(),
            fused_silu_count: 0,
            timed_plans: 0,
            setup_ms: [0.0; 4],
            startup_used: [startup0, 0, 0, 0],
            optimization_stats: [0; STAT_COUNT],
            plan_key,
            plan_cache,
            fusion_diagnostic: String::new(),
        };

        runner.finish_setup(flags, selected_device, stage_start)?;
        Ok(runner)
    }

    fn compute_plan_key(
        shared: &SharedResources,
        shape: GateShape,
        fp16: bool,
        tune_projections: bool,
        fp16_qkv: bool,
    ) -> Result<Digest> {
        let device = shared.primary.device;
        let build = &shared.build;
        let content_digest = &shared.model.content_digest;
        let scratch_limit_bytes = shared.workspace_limit;

        let driver = CudaRuntime::driver()?;
        let cudnn_api = CudaRuntime::cudnn()?;
        let mut uuid = umzi_cuda::sys::cuda::CUuuid::default();
        umzi_cuda::check_cuda(
            unsafe { (driver.cu_device_get_uuid)(&mut uuid, device) },
            "cuDeviceGetUuid",
        )?;
        let algo_size = std::mem::size_of::<umzi_cuda::sys::cublaslt::CublasLtMatmulAlgo>() as u32;
        let opt_flags =
            u32::from(fp16) | (u32::from(tune_projections) << 1) | (u32::from(fp16_qkv) << 2);
        let mut hasher = Sha256::new();
        hasher.update(build);
        hasher.update(content_digest);
        hasher.update(shape.n.to_le_bytes());
        hasher.update(shape.h.to_le_bytes());
        hasher.update(shape.w.to_le_bytes());
        hasher.update(PLAN_FORMAT_VERSION.to_le_bytes());
        hasher.update(ModelFamily::GateRV3.id().to_le_bytes());
        hasher.update(PLAN_SCHEMA.to_le_bytes());
        hasher.update((std::mem::size_of::<*const c_void>() as u32).to_le_bytes());
        hasher.update(algo_size.to_le_bytes());
        hasher.update((scratch_limit_bytes as u32).to_le_bytes());
        hasher.update(opt_flags.to_le_bytes());
        hasher.update(uuid.bytes);
        hash_driver_version(&mut hasher)?;
        hasher.update(unsafe { (cudnn_api.get_version)() }.to_le_bytes());
        hasher.update(cublaslt_version()?.to_le_bytes());
        Ok(hasher.finalize().into())
    }

    fn finish_setup(&mut self, flags: u32, device: i32, mut stage_start: Instant) -> Result<()> {
        self.startup_used[1] = device_used_bytes()?;
        self.setup_ms[0] = stage_start.elapsed().as_secs_f64() * 1000.0;
        stage_start = Instant::now();

        self.prepare()?;
        if self.fuse_silu {
            self.prepare_silu();
        }
        self.stream.synchronize()?;
        self.startup_used[2] = device_used_bytes()?;
        self.setup_ms[1] = stage_start.elapsed().as_secs_f64() * 1000.0;

        stage_start = Instant::now();
        self.scratch = DeviceBuffer::empty(self.context);
        if self.workspace_bytes > 0 {
            self.scratch = DeviceBuffer::alloc(
                self.context,
                device,
                self.workspace_bytes,
                "inference workspace",
            )?;
            self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.workspace_bytes);
        }
        if self.silu_plan.is_some() {
            self.bind_silu();
        }

        if (flags & GT_CREATE_GRAPH) != 0 {
            self.ensure_device_staging(device)?;
            let stream_raw = self.stream.raw();
            memset_d8_async(
                *self.addresses.first().unwrap(),
                0,
                self.io_bytes * (self.batch as usize),
                stream_raw,
            )?;
            self.forward(stream_raw)?;
            self.stream.synchronize()?;
            self.setup_ms[2] = stage_start.elapsed().as_secs_f64() * 1000.0;

            stage_start = Instant::now();
            if let Err(err) = self.capture_graph() {
                if self.fused_silu_count == 0 {
                    return Err(err);
                }
                self.executable = None;
                self.disable_fusion(err.to_string());
                self.capture_graph()?;
            }
            self.setup_ms[3] = stage_start.elapsed().as_secs_f64() * 1000.0;
        }
        self.startup_used[3] = device_used_bytes()?;
        let plan_key = self.plan_key;
        self.plan_cache.save(&plan_key);
        Ok(())
    }

    fn capture_graph(&mut self) -> Result<()> {
        let stream_raw = self.stream.raw();
        let this_ptr = self as *mut Self;
        let exec = CudaGraphExec::capture(self.context, stream_raw, || {
            unsafe { (*this_ptr).forward(stream_raw) }
                .map_err(|e| CudaError::Unsupported(e.to_string()))
        })?;
        self.executable = Some(exec);
        Ok(())
    }

    fn lookup(&mut self, name: &str) -> Result<CUfunction> {
        if let Some(&func) = self.kernels.get(name) {
            return Ok(func);
        }
        let api = CudaRuntime::driver()?;
        let cname = std::ffi::CString::new(name)
            .map_err(|_| InferError::InvalidArgument(format!("Invalid kernel name: {name}")))?;
        let mut func: CUfunction = CUfunction::NULL;
        umzi_cuda::check_cuda(
            unsafe { (api.cu_module_get_function)(&mut func, self.module, cname.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        self.kernels.insert(name.to_string(), func);
        Ok(func)
    }

    fn ensure_tuning_workspace(&mut self) -> Result<()> {
        if !self.tuning_arena_cleared {
            let api = CudaRuntime::driver()?;
            umzi_cuda::check_cuda(
                unsafe {
                    (api.cu_memset_d8_async)(
                        self.arena.as_ptr(),
                        0x28,
                        self.arena_bytes,
                        self.stream.raw(),
                    )
                },
                "cuMemsetD8Async",
            )?;
            self.tuning_arena_cleared = true;
        }
        if self.scratch.as_ptr() != 0 || self.scratch_limit_bytes == 0 {
            return Ok(());
        }
        self.scratch = DeviceBuffer::alloc_unchecked(
            self.context,
            self.scratch_limit_bytes,
            "tuning workspace",
        )?;
        self.peak_workspace_bytes = self.peak_workspace_bytes.max(self.scratch_limit_bytes);
        self.startup_used[1] = device_used_bytes()?;
        Ok(())
    }

    const fn variable_pool(&self) -> bool {
        self.height != TILE || self.width != TILE
    }

    const fn variable_spatial(channels: i32, tensor: TensorGeom) -> bool {
        let expected = TILE * 32 / channels;
        tensor.h != expected || tensor.w != expected
    }

    fn fused_norm(&self, index: usize) -> bool {
        index < self.ops.len()
            && matches!(self.ops[index].kind, OpKind::Rms)
            && self.ops[index].input[1] >= 0
    }

    const fn weight_ptr(&self, offset: i32) -> CUdeviceptr {
        if offset < 0 {
            0
        } else {
            self.weights + (offset as u64)
        }
    }

    fn tensor_ptr(&self, id: i32) -> CUdeviceptr {
        if id < 0 {
            0
        } else {
            self.addresses[id as usize]
        }
    }

    fn channels(&self, id: i32) -> i32 {
        if id < 0 {
            0
        } else {
            self.tensors[id as usize].c
        }
    }

    fn measure_direct<F>(&self, stream: CUstream, mut run: F) -> Result<f32>
    where
        F: FnMut() -> Result<bool>,
    {
        if !run()? {
            return Ok(BAD_TIMING);
        }
        self.timing[0].record(stream)?;
        for _ in 0..5 {
            if !run()? {
                return Ok(BAD_TIMING);
            }
        }
        self.timing[1].record(stream)?;
        self.timing[1].synchronize()?;
        self.timing[1]
            .elapsed_ms_since(&self.timing[0])
            .map_err(Into::into)
    }

    fn measure_replay<F>(&self, stream: CUstream, mut run: F) -> Result<f32>
    where
        F: FnMut() -> Result<bool>,
    {
        if !run()? {
            return Ok(BAD_TIMING);
        }
        self.stream.synchronize()?;
        let launches = 8usize;
        let Ok(exec) = CudaGraphExec::capture(self.context, stream, || {
            for _ in 0..launches {
                let ok = run().map_err(|e| CudaError::Unsupported(e.to_string()))?;
                if !ok {
                    return Err(CudaError::Unsupported(
                        "Candidate returned error during graph capture".into(),
                    ));
                }
            }
            Ok(())
        }) else {
            return Ok(BAD_TIMING);
        };
        if exec.launch(stream).is_err() || self.stream.synchronize().is_err() {
            return Ok(BAD_TIMING);
        }
        let mut elapsed = [0.0f32; 3];
        for ms in &mut elapsed {
            self.timing[0].record(stream)?;
            exec.launch(stream)?;
            self.timing[1].record(stream)?;
            self.timing[1].synchronize()?;
            *ms = self.timing[1].elapsed_ms_since(&self.timing[0])?;
        }
        elapsed.sort_by(|a, b| a.total_cmp(b));
        Ok(elapsed[1] / (launches as f32))
    }

    fn build_matmul(&mut self, index: usize, spec: &MatmulSpec, op: &Op) -> Result<MatmulPlan> {
        let MatmulSpec {
            cin,
            cout,
            count,
            ld_in,
            ld_w,
            bias_offset,
            cache_tag,
            input_tensor,
            weight_offset,
            accumulate,
            selective,
            replay,
        } = *spec;

        if selective {
            self.optimization_stats[STAT_FP16_QKV_PROJECTIONS] += 1;
        }
        let half_compute = self.fp16 || selective;
        let mut plan = CublasLtGemmPlan::new(&GemmDesc {
            half_compute,
            with_bias: bias_offset >= 0,
            bias_type: None,
            weight: MatrixShape {
                rows: cin as u64,
                cols: cout as u64,
                ld: i64::from(ld_w),
            },
            input: MatrixShape {
                rows: cin as u64,
                cols: count as u64,
                ld: i64::from(ld_in),
            },
            output_type: CUDA_R_16F,
            output: MatrixShape {
                rows: cout as u64,
                cols: count as u64,
                ld: i64::from(cout),
            },
        })?;
        if bias_offset >= 0 {
            plan.set_bias_pointer(self.weight_ptr(bias_offset))?;
        }
        let key: PlanShape = [cin, cout, count, ld_in, cache_tag];
        if let Some(&cached) = self.gemm_algorithms.get(&key) {
            plan.algorithm = cached.algorithm;
            plan.workspace = cached.workspace as usize;
            return Ok(MatmulPlan {
                plan,
                input_tensor,
                weight_offset,
                accumulate,
            });
        }
        if let Some(&saved) = self.plan_cache.gemms.get(&key)
            && saved.workspace <= self.scratch_limit_bytes as u64
            && let Some(checked) = plan.check_algo(self.blas, &saved.algorithm)?
            && checked.workspace_size as u64 == saved.workspace
        {
            plan.algorithm = saved.algorithm;
            plan.workspace = checked.workspace_size;
            self.workspace_bytes = self.workspace_bytes.max(plan.workspace);
            self.gemm_algorithms.insert(key, saved);
            return Ok(MatmulPlan {
                plan,
                input_tensor,
                weight_offset,
                accumulate,
            });
        }

        self.ensure_tuning_workspace()?;
        self.plan_cache.record_tuning();
        let baseline_candidates = 8usize;
        let max_cands = if replay { 24 } else { baseline_candidates };
        let results = plan.heuristics(self.blas, self.scratch_limit_bytes as u64, max_cands)?;
        let out_ptr = self.tensor_ptr(op.out);
        let in_ptr = self.tensor_ptr(input_tensor as i32) + ((2 * op.y) as u64);
        let weight_ptr = self.weight_ptr(op.weight[0]) + (weight_offset as u64);
        let scratch_ptr = self.scratch.as_ptr();
        let stream_raw = self.stream.raw();
        let blas = self.blas;

        let mut best = BAD_TIMING;
        let mut chosen: Option<(umzi_cuda::sys::cublaslt::CublasLtMatmulAlgo, usize)> = None;
        let try_candidates =
            |runner: &Self,
             slice: &[umzi_cuda::sys::cublaslt::CublasLtMatmulHeuristicResult],
             graph_replay: bool,
             best: &mut f32,
             chosen: &mut Option<(umzi_cuda::sys::cublaslt::CublasLtMatmulAlgo, usize)>|
             -> Result<()> {
                for cand in slice {
                    if cand.state != CUBLAS_STATUS_SUCCESS
                        || cand.workspace_size > runner.scratch_limit_bytes
                    {
                        continue;
                    }
                    let algo = cand.algo;
                    let ws = cand.workspace_size;
                    let run = || {
                        let io = GemmIo {
                            out: out_ptr,
                            input: in_ptr,
                            weight: weight_ptr,
                            bias: None,
                            accumulate,
                        };
                        let st =
                            plan.matmul_status(blas, &algo, scratch_ptr, ws, io, stream_raw)?;
                        Ok(st == CUBLAS_STATUS_SUCCESS)
                    };
                    let elapsed = if graph_replay {
                        runner.measure_replay(stream_raw, run)?
                    } else {
                        runner.measure_direct(stream_raw, run)?
                    };
                    if elapsed < *best {
                        *best = elapsed;
                        *chosen = Some((algo, ws));
                    }
                }
                Ok(())
            };

        if replay {
            try_candidates(self, &results, true, &mut best, &mut chosen)?;
            if best != BAD_TIMING {
                self.optimization_stats[STAT_REPLAY_TUNED_SHAPES] += 1;
            }
        }
        if best == BAD_TIMING {
            let limit = results.len().min(baseline_candidates);
            try_candidates(self, &results[..limit], false, &mut best, &mut chosen)?;
        }
        let Some((algo, ws)) = chosen else {
            return Err(InferError::InvalidArgument(format!(
                "No working cuBLASLt plan for operation {index}"
            )));
        };
        plan.algorithm = algo;
        plan.workspace = ws;
        self.workspace_bytes = self.workspace_bytes.max(ws);
        self.timed_plans += 1;
        let selected = GemmChoice {
            algorithm: algo,
            workspace: ws as u64,
        };
        self.gemm_algorithms.insert(key, selected);
        self.plan_cache.gemms.insert(key, selected);
        Ok(MatmulPlan {
            plan,
            input_tensor,
            weight_offset,
            accumulate,
        })
    }

    fn prepare_matmul(
        &mut self,
        index: usize,
        a: TensorGeom,
        out: TensorGeom,
        op: &Op,
    ) -> Result<()> {
        let selective = self.fp16_qkv && a.c == 512 && out.c == 2560;
        let replay = self.tune_projections && (a.pixels() >= 4096 || a.c >= 512);
        let cin = a.c - op.y;
        let count = out.pixels() * self.batch;
        let ld_in = self.conv_ld_in[index];
        let plan = self.build_matmul(
            index,
            &MatmulSpec {
                cin,
                cout: out.c,
                count,
                ld_in,
                ld_w: cin,
                bias_offset: op.weight[1],
                cache_tag: i32::from(op.weight[1] >= 0),
                input_tensor: op.input[0] as usize,
                weight_offset: 0,
                accumulate: false,
                selective,
                replay,
            },
            op,
        )?;
        self.matmuls[index].push(plan);
        Ok(())
    }

    fn prepare_concat_matmul(
        &mut self,
        index: usize,
        cat: Op,
        cat_out: TensorGeom,
        out: TensorGeom,
        op: &Op,
    ) -> Result<()> {
        let selective = self.fp16_qkv && cat_out.c == 512 && out.c == 2560;
        let replay = self.tune_projections && (cat_out.pixels() >= 4096 || cat_out.c >= 512);
        let count = out.pixels() * self.batch;
        let ld_w = cat_out.c;
        let mut ch_off = 0usize;
        for (k, &cid) in cat.input.iter().enumerate().take(4) {
            if cid < 0 {
                break;
            }
            let part = self.tensors[cid as usize];
            let bias_off = if k == 0 { op.weight[1] } else { -1 };
            let base_tag = if k == 0 {
                if op.weight[1] >= 0 { 2 } else { 6 }
            } else {
                4
            };
            let tag = base_tag | (ld_w << 3);
            let plan = self.build_matmul(
                index,
                &MatmulSpec {
                    cin: part.c,
                    cout: out.c,
                    count,
                    ld_in: part.c,
                    ld_w,
                    bias_offset: bias_off,
                    cache_tag: tag,
                    input_tensor: cid as usize,
                    weight_offset: ch_off * 2,
                    accumulate: k > 0,
                    selective,
                    replay,
                },
                op,
            )?;
            self.matmuls[index].push(plan);
            ch_off += part.c as usize;
        }
        Ok(())
    }

    fn prepare_conv(
        &mut self,
        index: usize,
        in_t: TensorGeom,
        out_t: TensorGeom,
        op: &Op,
    ) -> Result<()> {
        let key: PlanShape = [in_t.h, in_t.w, in_t.c, out_t.c, op.x];
        if !self.convolutions.contains_key(&key) {
            let compute_type = if self.fp16 {
                CUDNN_DATA_HALF
            } else {
                CUDNN_DATA_FLOAT
            };
            let mut conv = CudnnLegacyConv::new_unselected(
                ConvShape {
                    n: self.batch,
                    h: in_t.h,
                    w: in_t.w,
                    cin: in_t.c,
                    cout: out_t.c,
                    kh: op.x,
                    kw: op.x,
                },
                CUDNN_DATA_HALF,
                compute_type,
                CUDNN_TENSOR_NHWC,
            )?;
            let mut restored = false;
            if let Some(&saved) = self.plan_cache.convolutions.get(&key)
                && (saved.algorithm as usize) < CUDNN_CONVOLUTION_FWD_ALGO_COUNT
                && (saved.math as i32) <= CUDNN_FMA_MATH
                && saved.workspace <= self.scratch_limit_bytes as u64
                && let Some(required) =
                    conv.try_configure_algo(self.cudnn, saved.algorithm as i32, saved.math as i32)
                && (required as u64) == saved.workspace
            {
                self.workspace_bytes = self.workspace_bytes.max(required);
                restored = true;
            }
            if !restored {
                self.ensure_tuning_workspace()?;
                self.plan_cache.record_tuning();
                conv.set_math_type(CUDNN_TENSOR_OP_MATH)?;
                let results = conv.heuristic_algorithms(self.cudnn)?;
                let in_ptr = self.tensor_ptr(op.input[0]);
                let w_ptr = self.weight_ptr(op.weight[0]);
                let out_ptr = self.tensor_ptr(op.out);
                let scratch_ptr = self.scratch.as_ptr();
                let cudnn = self.cudnn;
                let stream_raw = self.stream.raw();
                let mut best = BAD_TIMING;
                let mut chosen: Option<(i32, i32, usize)> = None;
                for cand in &results {
                    if cand.status != CUDNN_STATUS_SUCCESS || cand.memory > self.scratch_limit_bytes
                    {
                        continue;
                    }
                    conv.set_math_type(cand.math_type)?;
                    conv.algorithm = cand.algo;
                    conv.workspace = cand.memory;
                    let elapsed = self.measure_direct(stream_raw, || {
                        let st = conv.forward_status(
                            cudnn,
                            in_ptr,
                            w_ptr,
                            scratch_ptr,
                            cand.memory,
                            out_ptr,
                        )?;
                        Ok(st == CUDNN_STATUS_SUCCESS)
                    })?;
                    if elapsed < best {
                        best = elapsed;
                        chosen = Some((cand.algo, cand.math_type, cand.memory));
                    }
                }
                let Some((algo, math, ws)) = chosen else {
                    return Err(InferError::InvalidArgument(format!(
                        "No cuDNN plan for operation {index}"
                    )));
                };
                conv.algorithm = algo;
                conv.workspace = ws;
                conv.set_math_type(math)?;
                self.workspace_bytes = self.workspace_bytes.max(ws);
                self.timed_plans += 1;
                self.plan_cache.convolutions.insert(
                    key,
                    ConvChoice {
                        algorithm: algo as u32,
                        math: math as u32,
                        workspace: ws as u64,
                    },
                );
            }
            self.convolutions.insert(key, conv);
        }
        self.conv_key_by_op[index] = Some(key);
        Ok(())
    }

    fn prepare(&mut self) -> Result<()> {
        let ops_len = self.ops.len();
        self.conv_key_by_op = vec![None; ops_len];
        self.matmuls = (0..ops_len).map(|_| Vec::new()).collect();
        self.kernel_by_op = vec![None; ops_len];
        self.pool_fused = vec![false; ops_len];
        self.conv3x3_fused = vec![0; ops_len];

        let mut tensor_uses = vec![0i32; self.tensors.len()];
        for op in &self.ops {
            for &id in &op.input {
                if id >= 0 {
                    tensor_uses[id as usize] += 1;
                }
            }
        }
        let distinct_storage = |a_id: i32, b_id: i32| -> bool {
            if a_id == b_id {
                return false;
            }
            let pa = self.addresses[a_id as usize];
            let pb = self.addresses[b_id as usize];
            if pa == 0 || pb == 0 {
                return true;
            }
            let ea = pa + (self.tensors[a_id as usize].elements() as u64) * 2 * (self.batch as u64);
            let eb = pb + (self.tensors[b_id as usize].elements() as u64) * 2 * (self.batch as u64);
            pa.max(pb) >= ea.min(eb)
        };

        for i in 0..ops_len.saturating_sub(1) {
            if self.fused_concat[i] {
                continue;
            }
            let op = self.ops[i];
            let next = self.ops[i + 1];
            if op.kind != OpKind::Conv
                || op.x != 3
                || op.y != 0
                || op.weight[1] >= 0
                || tensor_uses[op.out as usize] != 1
            {
                continue;
            }
            let in_t = self.tensors[op.input[0] as usize];
            let conv_out = self.tensors[op.out as usize];
            if in_t.c != 32
                || conv_out.c != 32
                || in_t.h != conv_out.h
                || in_t.w != conv_out.w
                || self.batch > 65535
            {
                continue;
            }
            if next.kind == OpKind::Silu
                && next.input[0] == op.out
                && distinct_storage(op.input[0], next.out)
            {
                self.conv3x3_fused[i] = 1;
                self.conv3x3_fused[i + 1] = 3;
            } else if next.kind == OpKind::Span
                && next.input[0] == op.out
                && next.input[1] >= 0
                && distinct_storage(op.input[0], next.out)
                && distinct_storage(next.input[1], next.out)
            {
                self.conv3x3_fused[i] = 2;
                self.conv3x3_fused[i + 1] = 3;
            }
        }

        self.add_bias = self.lookup(if self.fp16 { "bias16" } else { "bias" })?;
        self.mean_project = self.lookup(if self.fp16 {
            "mean_project16"
        } else {
            "mean_project"
        })?;
        if self.fp16 && self.variable_pool() {
            self.dynamic_mean_project = Some(self.lookup("mean_project16_dynamic")?);
        }
        if self.fuse_gate_pool {
            let base = if self.fp16 {
                "gate_pool16_32"
            } else {
                "gate_pool32"
            };
            let name = if self.variable_pool() {
                format!("{base}_dynamic")
            } else {
                base.to_string()
            };
            self.gate_pool_kernel = Some(self.lookup(&name)?);
        }

        let op_names: [Option<&str>; 18] = [
            Some("pack"),
            None,
            None,
            None,
            Some("mean_partial"),
            Some("local_skip"),
            None,
            Some("global_skip"),
            Some("shuffle"),
            Some("concat"),
            Some("silu"),
            Some("span_gate"),
            Some("depthwise"),
            Some("attention"),
            Some("gate"),
            Some("add"),
            Some("rgb"),
            Some("shuffle_concat"),
        ];

        for i in 0..ops_len {
            if self.fused_concat[i] || self.conv3x3_fused[i] == 3 {
                continue;
            }
            let op = self.ops[i];
            let out = self.tensors[op.out as usize];
            if op.kind == OpKind::MeanProject {
                let gated = self.tensors[op.input[0] as usize];
                let pixels = gated.pixels();
                let fused = self.fuse_gate_pool
                    && i > 0
                    && self.ops[i - 1].kind == OpKind::Local
                    && self.ops[i - 1].out == op.input[0]
                    && gated.h == self.height
                    && gated.w == self.width
                    && gated.c == 32
                    && out.c == 32;
                self.pool_fused[i] = fused;
                let chunk = if fused { GATE_POOL_CHUNK } else { 256 };
                let partial_bytes = ((pixels + chunk - 1) / chunk) as usize
                    * (self.batch as usize)
                    * (out.c as usize)
                    * if self.fp16 { 2 } else { 4 };
                self.workspace_bytes = self.workspace_bytes.max(partial_bytes);
                if fused {
                    self.optimization_stats[STAT_FUSED_GATE_POOL_SITES] += 1;
                    if let Some(split_fn) = self.kernel_by_op[i - 1] {
                        self.optimization_stats[STAT_SPLIT_GATE_REGISTERS] =
                            func_num_regs(split_fn)?;
                    }
                    if let Some(gp_fn) = self.gate_pool_kernel {
                        self.optimization_stats[STAT_FUSED_GATE_REGISTERS] = func_num_regs(gp_fn)?;
                    }
                }
            }

            if op.kind == OpKind::Conv {
                let in_t = self.tensors[op.input[0] as usize];
                if op.x == 1 {
                    if i > 0 && self.fused_concat[i - 1] {
                        let cat = self.ops[i - 1];
                        if in_t.c == 128
                            && out.c == 32
                            && cat.input[0] >= 0
                            && cat.input[1] >= 0
                            && cat.input[2] >= 0
                            && cat.input[3] >= 0
                            && self.tensors[cat.input[0] as usize].c == 32
                            && self.tensors[cat.input[1] as usize].c == 32
                            && self.tensors[cat.input[2] as usize].c == 32
                            && self.tensors[cat.input[3] as usize].c == 32
                        {
                            let k = self.lookup(if self.fp16 {
                                "concat_conv1x1_32_16"
                            } else {
                                "concat_conv1x1_32"
                            })?;
                            self.kernel_by_op[i] = Some(k);
                        } else {
                            self.prepare_concat_matmul(i, cat, in_t, out, &op)?;
                        }
                    } else {
                        self.prepare_matmul(i, in_t, out, &op)?;
                    }
                } else if self.conv3x3_fused[i] == 1 {
                    self.kernel_by_op[i] = Some(self.lookup("conv3x3_32_silu")?);
                } else if self.conv3x3_fused[i] == 2 {
                    self.kernel_by_op[i] = Some(self.lookup("conv3x3_32_span")?);
                } else {
                    self.prepare_conv(i, in_t, out, &op)?;
                }
            } else if op.kind == OpKind::Attention && op.weight[0] >= 0 {
                if out.pixels() == 64 {
                    self.kernel_by_op[i] = Some(self.lookup("attention_channels")?);
                } else {
                    self.kernel_by_op[i] = Some(self.lookup("channel_attention_probabilities")?);
                    self.apply_channel_attention = Some(self.lookup("channel_attention_apply")?);
                    let prob_bytes = (self.batch as usize) * 16 * 32 * 32 * 2;
                    self.workspace_bytes = self.workspace_bytes.max(prob_bytes);
                }
            } else if op.kind == OpKind::Rms {
                let mut name = if self.fp16 { "rms16_" } else { "rms" }.to_string();
                if self.fused_norm(i) {
                    if i == 0
                        || !matches!(self.ops[i - 1].kind, OpKind::LocalSkip | OpKind::GlobalSkip)
                    {
                        return Err(InferError::InvalidArgument(
                            "Invalid fused RMS operation".into(),
                        ));
                    }
                    name = if self.ops[i - 1].kind == OpKind::LocalSkip {
                        "local_norm"
                    } else {
                        "global_norm"
                    }
                    .to_string();
                    if self.fp16 {
                        name.push_str("16_");
                    }
                }
                name.push_str(&out.c.to_string());
                self.kernel_by_op[i] = Some(self.lookup(&name)?);
            } else if matches!(op.kind, OpKind::Local | OpKind::Inception) {
                let channels = if op.kind == OpKind::Local {
                    out.c
                } else {
                    2 * out.c / 3
                };
                let base = if op.kind == OpKind::Local {
                    if self.fp16 {
                        "local_gate16_"
                    } else {
                        "local_gate"
                    }
                } else if self.fp16 {
                    "inception16_"
                } else {
                    "inception"
                };
                let mut name = format!("{base}{channels}");
                if Self::variable_spatial(channels, out) {
                    name.push_str("_dynamic");
                }
                self.kernel_by_op[i] = Some(self.lookup(&name)?);
            } else {
                let mut name = op_names[op.kind as usize].unwrap().to_string();
                if self.fp16
                    && !matches!(
                        op.kind,
                        OpKind::Shuffle | OpKind::Concat | OpKind::ShuffleConcat
                    )
                {
                    name.push_str("16");
                }
                if (op.kind == OpKind::MeanProject && self.variable_pool())
                    || (op.kind == OpKind::Depthwise && (out.h != 8 || out.w != 8))
                    || (op.kind == OpKind::Attention && out.pixels() != 64)
                {
                    name.push_str("_dynamic");
                }
                self.kernel_by_op[i] = Some(self.lookup(&name)?);
            }
        }
        Ok(())
    }

    fn disable_fusion(&mut self, diagnostic: String) {
        self.silu_bindings.clear();
        self.silu_plan = None;
        self.fused_silu_count = 0;
        self.fusion_diagnostic = diagnostic;
    }

    fn prepare_silu(&mut self) {
        let mut uses = vec![0i32; self.tensors.len()];
        for op in &self.ops {
            for &id in &op.input {
                if id >= 0 {
                    uses[id as usize] += 1;
                }
            }
        }
        for i in 0..self.ops.len().saturating_sub(1) {
            if self.conv3x3_fused[i] != 0 {
                continue;
            }
            let conv = self.ops[i];
            let silu = self.ops[i + 1];
            if conv.kind != OpKind::Conv
                || conv.x != 3
                || conv.weight[1] >= 0
                || silu.kind != OpKind::Silu
                || silu.input[0] != conv.out
                || uses[conv.out as usize] != 1
            {
                continue;
            }
            let x = self.tensors[conv.input[0] as usize];
            let y = self.tensors[silu.out as usize];
            if x.h != self.height
                || x.w != self.width
                || x.c != 32
                || y.h != self.height
                || y.w != self.width
                || y.c != 32
            {
                continue;
            }
            let x_start = x.offset as usize;
            let y_start = y.offset as usize;
            let x_end = x_start + (x.elements() as usize) * 2;
            let y_end = y_start + (y.elements() as usize) * 2;
            if x_start.max(y_start) < x_end.min(y_end) {
                continue;
            }
            self.silu_sites.push(i);
        }
        if self.silu_sites.is_empty() {
            self.fusion_diagnostic =
                "Schedule has no compatible non-aliasing convolution/SiLU sites".into();
            return;
        }
        match CudnnSiluPlan::initialize(
            self.cudnn,
            self.batch,
            self.height,
            self.width,
            self.fp16,
            self.scratch_limit_bytes,
        ) {
            Ok(plan) => {
                self.workspace_bytes = self.workspace_bytes.max(plan.workspace);
                self.silu_plan = Some(plan);
            }
            Err(e) => self.disable_fusion(e.to_string()),
        }
    }

    fn bind_silu(&mut self) {
        if self.silu_plan.is_none() {
            return;
        }
        let result = (|| -> Result<()> {
            self.silu_bindings.clear();
            self.silu_bindings.resize_with(self.ops.len(), || None);
            for &i in &self.silu_sites {
                let conv = self.ops[i];
                let desc = CudnnSiluPlan::bind(
                    self.tensor_ptr(conv.input[0]),
                    self.weight_ptr(conv.weight[0]),
                    self.tensor_ptr(self.ops[i + 1].out),
                    self.scratch.as_ptr(),
                )?;
                self.silu_bindings[i] = Some(desc);
            }
            let first_site = self.silu_sites[0];
            self.silu_plan
                .as_ref()
                .unwrap()
                .run(self.cudnn, self.silu_bindings[first_site].as_ref().unwrap())?;
            self.stream.synchronize()?;
            self.fused_silu_count = self.silu_sites.len() as i32;
            Ok(())
        })();
        if let Err(e) = result {
            self.disable_fusion(e.to_string());
        }
    }

    fn forward(&self, target: CUstream) -> Result<()> {
        let mut i = 0usize;
        while i < self.ops.len() {
            let idx = i;
            i += 1;
            if self.fused_concat[idx] || self.conv3x3_fused[idx] == 3 {
                continue;
            }
            if self.fused_silu_count > 0 {
                if let Some(binding) = &self.silu_bindings[idx] {
                    self.silu_plan.as_ref().unwrap().run(self.cudnn, binding)?;
                    continue;
                }
                if idx > 0 && self.silu_bindings[idx - 1].is_some() {
                    continue;
                }
            }
            let op = self.ops[idx];
            let o = self.tensors[op.out as usize];
            let in_t = self.tensors[op.input[0] as usize];
            let mut a = self.tensor_ptr(op.input[0]);
            let mut b = self.tensor_ptr(op.input[1]);
            let mut c = self.tensor_ptr(op.input[2]);
            let mut d = self.tensor_ptr(op.input[3]);
            let mut w0 = self.weight_ptr(op.weight[0]);
            let mut w1 = self.weight_ptr(op.weight[1]);
            let mut y = self.addresses[op.out as usize];
            let mut total = o.elements() * self.batch;
            let mut pixels = o.pixels();
            let grid = ((total + THREADS - 1) / THREADS) as u32;

            if matches!(op.kind, OpKind::LocalSkip | OpKind::GlobalSkip) && self.fused_norm(idx + 1)
            {
                let next = self.ops[idx + 1];
                let per_block = if o.c == 32 { 16 } else { 8 };
                let mut nw0 = self.weight_ptr(next.weight[0]);
                let mut nw1 = self.weight_ptr(next.weight[1]);
                let mut next_out = self.tensor_ptr(next.out);
                let mut pb = pixels * self.batch;
                let gx = ((pb + per_block - 1) / per_block) as u32;
                let k = self.kernel_by_op[idx + 1].unwrap();
                let mut params: [*mut c_void; 10] = [
                    (&mut y as *mut u64).cast(),
                    (&mut next_out as *mut u64).cast(),
                    (&mut a as *mut u64).cast(),
                    (&mut b as *mut u64).cast(),
                    (&mut c as *mut u64).cast(),
                    (&mut w0 as *mut u64).cast(),
                    (&mut nw0 as *mut u64).cast(),
                    (&mut nw1 as *mut u64).cast(),
                    (&mut pixels as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                launch_kernel(
                    k,
                    target,
                    (gx, 1, 1),
                    (THREADS as u32, 1, 1),
                    0,
                    &mut params,
                )?;
                continue;
            }

            let kernel = self.kernel_by_op[idx];
            match op.kind {
                OpKind::Pack => {
                    let mut params: [*mut c_void; 4] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Conv => {
                    if !self.matmuls[idx].is_empty() {
                        for m in &self.matmuls[idx] {
                            let in_ptr =
                                self.tensor_ptr(m.input_tensor as i32) + ((2 * op.y) as u64);
                            let wt_ptr = self.weight_ptr(op.weight[0]) + (m.weight_offset as u64);
                            let io = GemmIo {
                                out: y,
                                input: in_ptr,
                                weight: wt_ptr,
                                bias: None,
                                accumulate: m.accumulate,
                            };
                            let st = m.plan.matmul_status(
                                self.blas,
                                &m.plan.algorithm,
                                self.scratch.as_ptr(),
                                m.plan.workspace,
                                io,
                                target,
                            )?;
                            check_cublas(st, "cublasLtMatmul")?;
                        }
                    } else if let Some(k) = kernel {
                        if self.conv3x3_fused[idx] != 0 {
                            let target_op = self.ops[idx + 1];
                            let mut skip_ptr = if self.conv3x3_fused[idx] == 2 {
                                self.tensor_ptr(target_op.input[1])
                            } else {
                                0
                            };
                            let mut t_out = self.tensor_ptr(target_op.out);
                            let mut oh = o.h;
                            let mut ow = o.w;
                            let mut params: [*mut c_void; 6] = [
                                (&mut t_out as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut skip_ptr as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut oh as *mut i32).cast(),
                                (&mut ow as *mut i32).cast(),
                            ];
                            launch_kernel(
                                k,
                                target,
                                (
                                    ((ow + 15) / 16) as u32,
                                    ((oh + 15) / 16) as u32,
                                    self.batch as u32,
                                ),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        } else if idx > 0 && self.fused_concat[idx - 1] {
                            let mut px = o.pixels() * self.batch;
                            let cat = self.ops[idx - 1];
                            let mut x0 = self.tensor_ptr(cat.input[0]);
                            let mut x1 = self.tensor_ptr(cat.input[1]);
                            let mut x2 = self.tensor_ptr(cat.input[2]);
                            let mut x3 = self.tensor_ptr(cat.input[3]);
                            let mut params: [*mut c_void; 8] = [
                                (&mut y as *mut u64).cast(),
                                (&mut x0 as *mut u64).cast(),
                                (&mut x1 as *mut u64).cast(),
                                (&mut x2 as *mut u64).cast(),
                                (&mut x3 as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut px as *mut i32).cast(),
                            ];
                            launch_kernel(
                                k,
                                target,
                                (((px + 127) / 128) as u32, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        } else {
                            let mut px = o.pixels() * self.batch;
                            let mut ld_in = self.conv_ld_in[idx];
                            let mut params: [*mut c_void; 6] = [
                                (&mut y as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut ld_in as *mut i32).cast(),
                                (&mut px as *mut i32).cast(),
                            ];
                            launch_kernel(
                                k,
                                target,
                                (((px + 127) / 128) as u32, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        }
                    } else {
                        let key = self.conv_key_by_op[idx].unwrap();
                        let conv = &self.convolutions[&key];
                        conv.forward(self.cudnn, a, w0, self.scratch.as_ptr(), conv.workspace, y)?;
                        if w1 != 0 {
                            let mut oc = o.c;
                            let mut params: [*mut c_void; 4] = [
                                (&mut y as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut oc as *mut i32).cast(),
                                (&mut total as *mut i32).cast(),
                            ];
                            launch_kernel(
                                self.add_bias,
                                target,
                                (grid, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        }
                    }
                }
                OpKind::Rms => {
                    if !self.fused_norm(idx) {
                        let per_block = if o.c == 32 { 16 } else { 8 };
                        let mut pb = pixels * self.batch;
                        let gx = ((pb + per_block - 1) / per_block) as u32;
                        let mut params: [*mut c_void; 5] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            (gx, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::Local => {
                    if idx + 1 < self.ops.len() && self.pool_fused[idx + 1] {
                        let gp = self.gate_pool_kernel.unwrap();
                        let mut sc = self.scratch.as_ptr();
                        if self.variable_pool() {
                            let mut chunks = (pixels + GATE_POOL_CHUNK - 1) / GATE_POOL_CHUNK;
                            let mut oh = o.h;
                            let mut ow = o.w;
                            let gx = (self.batch * chunks) as u32;
                            let mut params: [*mut c_void; 8] = [
                                (&mut y as *mut u64).cast(),
                                (&mut sc as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut oh as *mut i32).cast(),
                                (&mut ow as *mut i32).cast(),
                                (&mut chunks as *mut i32).cast(),
                            ];
                            launch_kernel(
                                gp,
                                target,
                                (gx, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        } else {
                            let gx = ((pixels * self.batch) / GATE_POOL_CHUNK) as u32;
                            let mut params: [*mut c_void; 5] = [
                                (&mut y as *mut u64).cast(),
                                (&mut sc as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                            ];
                            launch_kernel(
                                gp,
                                target,
                                (gx, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        }
                    } else {
                        let mut pairs = total / 2;
                        let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                        if Self::variable_spatial(o.c, o) {
                            let mut oh = o.h;
                            let mut ow = o.w;
                            let mut params: [*mut c_void; 7] = [
                                (&mut y as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut oh as *mut i32).cast(),
                                (&mut ow as *mut i32).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            launch_kernel(
                                kernel.unwrap(),
                                target,
                                (gx, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        } else {
                            let mut params: [*mut c_void; 5] = [
                                (&mut y as *mut u64).cast(),
                                (&mut a as *mut u64).cast(),
                                (&mut w0 as *mut u64).cast(),
                                (&mut w1 as *mut u64).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            launch_kernel(
                                kernel.unwrap(),
                                target,
                                (gx, 1, 1),
                                (THREADS as u32, 1, 1),
                                0,
                                &mut params,
                            )?;
                        }
                    }
                }
                OpKind::MeanProject => {
                    let mut chunk = if self.pool_fused[idx] {
                        GATE_POOL_CHUNK
                    } else {
                        256
                    };
                    let mut chunks = (in_t.pixels() + chunk - 1) / chunk;
                    let mut sc = self.scratch.as_ptr();
                    let mut in_px = in_t.pixels();
                    let mut oc = o.c;
                    if !self.pool_fused[idx] {
                        let sites = (self.batch * chunks) as u32;
                        let ch_groups = (oc / 32) as u32;
                        let (gx, gy) = if self.variable_pool() {
                            (ch_groups * sites, 1)
                        } else {
                            (ch_groups, sites)
                        };
                        let mut params: [*mut c_void; 5] = [
                            (&mut sc as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut in_px as *mut i32).cast(),
                            (&mut oc as *mut i32).cast(),
                            (&mut chunks as *mut i32).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            (gx, gy, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                    if let Some(dmp) = self.dynamic_mean_project {
                        let mut params: [*mut c_void; 8] = [
                            (&mut y as *mut u64).cast(),
                            (&mut sc as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut in_px as *mut i32).cast(),
                            (&mut oc as *mut i32).cast(),
                            (&mut chunks as *mut i32).cast(),
                            (&mut chunk as *mut i32).cast(),
                        ];
                        launch_kernel(
                            dmp,
                            target,
                            (self.batch as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else {
                        let mut params: [*mut c_void; 7] = [
                            (&mut y as *mut u64).cast(),
                            (&mut sc as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut in_px as *mut i32).cast(),
                            (&mut oc as *mut i32).cast(),
                            (&mut chunks as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.mean_project,
                            target,
                            (self.batch as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::LocalSkip => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut oc2 = o.c / 2;
                    let mut params: [*mut c_void; 8] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut c as *mut u64).cast(),
                        (&mut w0 as *mut u64).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut oc2 as *mut i32).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Inception => {
                    let mut inplace = i32::from(self.inplace_inception[idx]);
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    if Self::variable_spatial(2 * o.c / 3, o) {
                        let mut oh = o.h;
                        let mut ow = o.w;
                        let mut params: [*mut c_void; 8] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut oh as *mut i32).cast(),
                            (&mut ow as *mut i32).cast(),
                            (&mut inplace as *mut i32).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            (gx, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else {
                        let mut params: [*mut c_void; 6] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut inplace as *mut i32).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            (gx, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::GlobalSkip => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut oc2 = o.c / 2;
                    let mut params: [*mut c_void; 6] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut w0 as *mut u64).cast(),
                        (&mut oc2 as *mut i32).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Shuffle => {
                    let mut oh = o.h;
                    let mut ow = o.w;
                    let mut oc = o.c;
                    let mut opx = op.x;
                    let mut params: [*mut c_void; 7] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut oh as *mut i32).cast(),
                        (&mut ow as *mut i32).cast(),
                        (&mut oc as *mut i32).cast(),
                        (&mut opx as *mut i32).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Concat => {
                    let mut ca = in_t.c / 8;
                    let mut cb = self.channels(op.input[1]) / 8;
                    let mut cc = self.channels(op.input[2]) / 8;
                    let mut cd = self.channels(op.input[3]) / 8;
                    let mut co8 = o.c / 8;
                    let mut t8 = total / 8;
                    let gx = ((t8 + THREADS - 1) / THREADS) as u32;
                    let mut params: [*mut c_void; 11] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut c as *mut u64).cast(),
                        (&mut d as *mut u64).cast(),
                        (&mut ca as *mut i32).cast(),
                        (&mut cb as *mut i32).cast(),
                        (&mut cc as *mut i32).cast(),
                        (&mut cd as *mut i32).cast(),
                        (&mut co8 as *mut i32).cast(),
                        (&mut t8 as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Silu => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut params: [*mut c_void; 3] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Span => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut params: [*mut c_void; 4] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Depthwise => {
                    let mut inc = in_t.c;
                    if o.h == 8 && o.w == 8 {
                        let mut params: [*mut c_void; 6] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut inc as *mut i32).cast(),
                            (&mut total as *mut i32).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            (grid, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else {
                        let mut oh = o.h;
                        let mut ow = o.w;
                        let mut params: [*mut c_void; 8] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut w1 as *mut u64).cast(),
                            (&mut inc as *mut i32).cast(),
                            (&mut oh as *mut i32).cast(),
                            (&mut ow as *mut i32).cast(),
                            (&mut total as *mut i32).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            (grid, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::Attention => {
                    let mut sc = self.scratch.as_ptr();
                    if w0 != 0 && pixels != 64 {
                        let mut params1: [*mut c_void; 4] = [
                            (&mut sc as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                            (&mut pixels as *mut i32).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            ((self.batch * 16) as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params1,
                        )?;
                        let mut params2: [*mut c_void; 4] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut sc as *mut u64).cast(),
                            (&mut pixels as *mut i32).cast(),
                        ];
                        launch_kernel(
                            self.apply_channel_attention.unwrap(),
                            target,
                            ((self.batch * 16 * ((pixels + 63) / 64)) as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params2,
                        )?;
                    } else if w0 != 0 {
                        let mut params: [*mut c_void; 3] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut w0 as *mut u64).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            ((self.batch * 16) as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else if pixels == 64 {
                        let mut params: [*mut c_void; 2] =
                            [(&mut y as *mut u64).cast(), (&mut a as *mut u64).cast()];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            ((self.batch * 16) as u32, 1, 1),
                            (THREADS as u32, 1, 1),
                            0,
                            &mut params,
                        )?;
                    } else {
                        let mut params: [*mut c_void; 3] = [
                            (&mut y as *mut u64).cast(),
                            (&mut a as *mut u64).cast(),
                            (&mut pixels as *mut i32).cast(),
                        ];
                        launch_kernel(
                            kernel.unwrap(),
                            target,
                            ((self.batch * 16 * ((pixels + 3) / 4)) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &mut params,
                        )?;
                    }
                }
                OpKind::Gate => {
                    let mut inc = in_t.c;
                    let mut params: [*mut c_void; 5] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut inc as *mut i32).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Add => {
                    let mut params: [*mut c_void; 4] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::Rgb => {
                    let mut gamma = if self.fp16 { w1 } else { w0 };
                    let mut params: [*mut c_void; 6] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut gamma as *mut u64).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut total as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (grid, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
                OpKind::ShuffleConcat => {
                    let mut pairs = total / 2;
                    let gx = ((pairs + THREADS - 1) / THREADS) as u32;
                    let mut oh = o.h;
                    let mut ow = o.w;
                    let mut oc2 = o.c / 2;
                    let mut params: [*mut c_void; 7] = [
                        (&mut y as *mut u64).cast(),
                        (&mut a as *mut u64).cast(),
                        (&mut b as *mut u64).cast(),
                        (&mut oh as *mut i32).cast(),
                        (&mut ow as *mut i32).cast(),
                        (&mut oc2 as *mut i32).cast(),
                        (&mut pairs as *mut i32).cast(),
                    ];
                    launch_kernel(
                        kernel.unwrap(),
                        target,
                        (gx, 1, 1),
                        (THREADS as u32, 1, 1),
                        0,
                        &mut params,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn ensure_device_staging(&mut self, device: i32) -> Result<()> {
        let total = self.io_bytes * (self.batch as usize);
        if self.stage_in.as_ptr() == 0 {
            self.stage_in = DeviceBuffer::alloc(self.context, device, total, "device RGB input")?;
        }
        if self.stage_out.as_ptr() == 0 {
            self.stage_out = DeviceBuffer::alloc(self.context, device, total, "device RGB output")?;
        }
        if !self.addresses.is_empty() {
            self.addresses[0] = self.stage_in.as_ptr();
            *self.addresses.last_mut().unwrap() = self.stage_out.as_ptr();
        }
        Ok(())
    }

    fn ensure_host_staging(&mut self) -> Result<()> {
        let total = self.io_bytes * (self.batch as usize);
        if self.host_input.is_empty() {
            self.host_input = PinnedBuffer::alloc(total)?;
        }
        if self.host_output.is_empty() {
            self.host_output = PinnedBuffer::alloc(total)?;
        }
        Ok(())
    }

    fn pad_host(&mut self, shape: GateShape, src_bytes: &[u8]) {
        let elem = if self.fp16 { 2usize } else { 4usize };
        let dst = self.host_input.as_mut_slice();
        let src_w = shape.w as usize;
        let src_h = shape.h as usize;
        let dst_w = self.width as usize;
        let dst_h = self.height as usize;
        let planes = (self.batch as usize) * 3;
        let mut dst_off = 0usize;
        for plane in 0..planes {
            for y in 0..dst_h {
                let row = if y < src_h {
                    y
                } else if dst_h - src_h < src_h {
                    2 * src_h - 2 - y
                } else {
                    src_h - 1
                };
                let row_start = (plane * src_h + row) * src_w * elem;
                let row_bytes = src_w * elem;
                dst[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&src_bytes[row_start..row_start + row_bytes]);
                for x in src_w..dst_w {
                    let col = if dst_w - src_w < src_w {
                        2 * src_w - 2 - x
                    } else {
                        src_w - 1
                    };
                    let s_off = row_start + col * elem;
                    let d_off = dst_off + x * elem;
                    dst[d_off..d_off + elem].copy_from_slice(&src_bytes[s_off..s_off + elem]);
                }
                dst_off += dst_w * elem;
            }
        }
    }

    fn enqueue(&self, target: CUstream) -> Result<()> {
        if let Some(exec) = &self.executable {
            exec.launch(target)?;
        } else {
            let api = CudaRuntime::cudnn()?;
            check_cudnn(
                unsafe { (api.set_stream)(self.cudnn, target) },
                "cudnnSetStream",
            )?;
            self.forward(target)?;
        }
        Ok(())
    }

    fn run_host(
        &mut self,
        device: i32,
        shape: GateShape,
        pixels: &[u8],
        restored: &mut [u8],
    ) -> Result<()> {
        self.ensure_host_staging()?;
        self.ensure_device_staging(device)?;
        let total = (self.batch as usize) * self.io_bytes;
        if shape.h == self.height && shape.w == self.width {
            self.host_input.as_mut_slice()[..total].copy_from_slice(&pixels[..total]);
        } else {
            self.pad_host(shape, pixels);
        }
        let stream_raw = self.stream.raw();
        let api = CudaRuntime::driver()?;
        let dev_in = *self.addresses.first().unwrap();
        let dev_out = *self.addresses.last().unwrap();
        umzi_cuda::check_cuda(
            unsafe {
                (api.cu_memcpy_h_to_d_async)(
                    dev_in,
                    self.host_input.as_slice().as_ptr().cast(),
                    total,
                    stream_raw,
                )
            },
            "cuMemcpyHtoDAsync",
        )?;
        self.enqueue(stream_raw)?;
        umzi_cuda::check_cuda(
            unsafe {
                (api.cu_memcpy_d_to_h_async)(
                    self.host_output.as_mut_slice().as_mut_ptr().cast(),
                    dev_out,
                    total,
                    stream_raw,
                )
            },
            "cuMemcpyDtoHAsync",
        )?;
        self.stream.synchronize()?;

        if shape.h == self.height && shape.w == self.width {
            restored[..total].copy_from_slice(&self.host_output.as_slice()[..total]);
        } else {
            let elem = if self.fp16 { 2usize } else { 4usize };
            let src = self.host_output.as_slice();
            let mut dst_off = 0usize;
            for plane in 0..((self.batch as usize) * 3) {
                for y in 0..(shape.h as usize) {
                    let s_off = (plane * (self.height as usize) + y) * (self.width as usize) * elem;
                    let row_bytes = (shape.w as usize) * elem;
                    restored[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&src[s_off..s_off + row_bytes]);
                    dst_off += row_bytes;
                }
            }
        }
        Ok(())
    }

    fn run_device(
        &mut self,
        device: i32,
        shape: GateShape,
        pixels: CUdeviceptr,
        restored: CUdeviceptr,
        target: CUstream,
    ) -> Result<()> {
        if shape.h == self.height && shape.w == self.width {
            if self.executable.is_some() {
                self.ensure_device_staging(device)?;
                let total = (self.batch as usize) * self.io_bytes;
                memcpy_d_to_d_async(*self.addresses.first().unwrap(), pixels, total, target)?;
                self.enqueue(target)?;
                memcpy_d_to_d_async(restored, *self.addresses.last().unwrap(), total, target)?;
            } else {
                let saved_in = self.addresses[0];
                let saved_out = *self.addresses.last().unwrap();
                self.addresses[0] = pixels;
                *self.addresses.last_mut().unwrap() = restored;
                let res = self.enqueue(target);
                self.addresses[0] = saved_in;
                *self.addresses.last_mut().unwrap() = saved_out;
                res?;
            }
            return Ok(());
        }

        self.ensure_device_staging(device)?;
        let mut dev_in = *self.addresses.first().unwrap();
        let mut dev_out = *self.addresses.last().unwrap();
        let mut px_ptr = pixels;
        let mut rs_ptr = restored;
        let mut sh = shape.h;
        let mut sw = shape.w;
        let mut ph = self.height;
        let mut pw = self.width;
        let mut padded_elements = self.batch * 3 * self.height * self.width;
        let mut cropped_elements = self.batch * 3 * shape.h * shape.w;
        let pad_k = self.lookup(if self.fp16 { "pad_rgb16" } else { "pad_rgb" })?;
        let crop_k = self.lookup(if self.fp16 { "crop_rgb16" } else { "crop_rgb" })?;
        let mut pad_params: [*mut c_void; 7] = [
            (&mut dev_in as *mut u64).cast(),
            (&mut px_ptr as *mut u64).cast(),
            (&mut sh as *mut i32).cast(),
            (&mut sw as *mut i32).cast(),
            (&mut ph as *mut i32).cast(),
            (&mut pw as *mut i32).cast(),
            (&mut padded_elements as *mut i32).cast(),
        ];
        launch_kernel(
            pad_k,
            target,
            (((padded_elements + THREADS - 1) / THREADS) as u32, 1, 1),
            (THREADS as u32, 1, 1),
            0,
            &mut pad_params,
        )?;
        self.enqueue(target)?;
        let mut crop_params: [*mut c_void; 7] = [
            (&mut rs_ptr as *mut u64).cast(),
            (&mut dev_out as *mut u64).cast(),
            (&mut sh as *mut i32).cast(),
            (&mut sw as *mut i32).cast(),
            (&mut ph as *mut i32).cast(),
            (&mut pw as *mut i32).cast(),
            (&mut cropped_elements as *mut i32).cast(),
        ];
        launch_kernel(
            crop_k,
            target,
            (((cropped_elements + THREADS - 1) / THREADS) as u32, 1, 1),
            (THREADS as u32, 1, 1),
            0,
            &mut crop_params,
        )?;
        Ok(())
    }

    fn buffer_sizes(&self) -> [u64; 4] {
        let in_ptr = self.addresses.first().copied().unwrap_or(0);
        let out_ptr = self.addresses.last().copied().unwrap_or(0);
        let io = (if in_ptr != 0 {
            (self.io_bytes as u64) * (self.batch as u64)
        } else {
            0
        }) + (if out_ptr != 0 {
            (self.io_bytes as u64) * (self.batch as u64)
        } else {
            0
        });
        [
            self.weight_bytes as u64,
            self.arena_bytes as u64,
            self.workspace_bytes as u64,
            io,
        ]
    }
}

impl Drop for ActiveRunner {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        self.executable = None;
        self.silu_bindings.clear();
        self.silu_plan = None;
        self.matmuls.clear();
        self.convolutions.clear();
    }
}

struct SharedResources {
    primary: PrimaryContext,
    module: CudaModule,
    weights: DeviceBuffer,
    cudnn_shared: CudnnHandleGuard,
    blas_shared: CublasLtHandleGuard,
    model: ModelFile,
    cache: Option<PathBuf>,
    flags: u32,
    workspace_limit: usize,
    build: Digest,
}

unsafe impl Send for SharedResources {}
unsafe impl Sync for SharedResources {}

pub struct Gaterv3Session {
    shared: Arc<SharedResources>,
    clone_cudnn: Option<CudnnHandleGuard>,
    clone_blas: Option<CublasLtHandleGuard>,
    completed: CudaEvent,
    pending: bool,
    active: Option<ActiveRunner>,
    warnings: Vec<String>,
}

impl Gaterv3Session {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if !matches!(options.precision, Precision::Mixed | Precision::Fp16) {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV3 session precision".into(),
            ));
        }
        let mut flags = (if options.enable_cuda_graph {
            GT_CREATE_GRAPH
        } else {
            0
        }) | (if options.precision == Precision::Fp16 {
            GT_CREATE_FP16
        } else {
            0
        });
        let mut workspace_limit = DEFAULT_WORKSPACE_BYTES;
        let mut seen = 0u32;
        let mut seen_workspace = false;

        for (name, &value) in &options.kernel_options {
            if name == "workspace_mib" {
                if seen_workspace || !(0..=2048).contains(&value) {
                    return Err(InferError::InvalidArgument(
                        "Duplicate or invalid GateRV3 option: workspace_mib".into(),
                    ));
                }
                seen_workspace = true;
                workspace_limit = (value as usize) << 20;
                continue;
            }
            let Some(&(_, bit)) = GATE_OPTIONS.iter().find(|&&(k, _)| k == name) else {
                return Err(InferError::InvalidArgument(format!(
                    "Unknown GateRV3 option: {name}"
                )));
            };
            if (seen & bit) != 0 || (value != 0 && value != 1) {
                return Err(InferError::InvalidArgument(format!(
                    "Duplicate or invalid GateRV3 option: {name}"
                )));
            }
            seen |= bit;
            if value != 0 {
                flags |= bit;
            }
        }

        let model = ModelFile::parse(package)?;
        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::GateRV3);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let cache = options
            .cache_dir
            .clone()
            .filter(|p| !p.as_os_str().is_empty());
        let build = if cache.is_some() {
            let mut hasher = Sha256::new();
            hasher.update(package.schema.to_le_bytes());
            hasher.update(image.data);
            hasher.finalize().into()
        } else {
            [0u8; 32]
        };
        let cudnn_shared = CudnnHandleGuard::create()?;
        let blas_shared = CublasLtHandleGuard::create()?;
        let weights = DeviceBuffer::alloc(
            primary.context,
            primary.device,
            model.weight_bytes,
            "model weights",
        )?;
        weights.upload(package.section(3))?;
        let completed = CudaEvent::new(primary.context, true)?;

        let shared = Arc::new(SharedResources {
            primary,
            module,
            weights,
            cudnn_shared,
            blas_shared,
            model,
            cache,
            flags,
            workspace_limit,
            build,
        });

        Ok(Self {
            shared,
            clone_cudnn: None,
            clone_blas: None,
            completed,
            pending: false,
            active: None,
            warnings: Vec::new(),
        })
    }

    fn fp16(&self) -> bool {
        (self.shared.flags & GT_CREATE_FP16) != 0
    }

    fn matches(&self, padded: GateShape) -> bool {
        self.active
            .as_ref()
            .is_some_and(|a| a.batch == padded.n && a.height == padded.h && a.width == padded.w)
    }

    fn wait(&mut self) -> Result<()> {
        if self.pending {
            self.completed.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }

    fn checked_shape(shape: Shape) -> Result<GateShape> {
        if shape.rank != 4 || shape.dimensions[1] != 3 {
            return Err(InferError::InvalidArgument(
                "GateRV3 input requires RGB NCHW".into(),
            ));
        }
        GateShape::checked_dims(
            shape.dimensions[0],
            shape.dimensions[2],
            shape.dimensions[3],
        )
    }

    fn bytes_for(&self, shape: GateShape) -> Result<u64> {
        let padded = self.shared.model.padded(shape);
        if !self.matches(padded) {
            self.shared.model.check_shape(padded)?;
        }
        Ok(shape.rgb_bytes(self.fp16()))
    }

    fn prepare(&mut self, shape: GateShape) -> Result<()> {
        let padded = self.shared.model.padded(shape);
        if self.matches(padded) {
            return Ok(());
        }
        self.wait()?;
        let resolved = self.shared.model.resolve(padded)?;
        self.active = None;
        let cudnn = self
            .clone_cudnn
            .as_ref()
            .unwrap_or(&self.shared.cudnn_shared)
            .raw();
        let blas = self
            .clone_blas
            .as_ref()
            .unwrap_or(&self.shared.blas_shared)
            .raw();
        let runner = ActiveRunner::initialize_shape(&self.shared, padded, cudnn, blas, resolved)?;
        self.active = Some(runner);
        Ok(())
    }
}

impl Drop for Gaterv3Session {
    fn drop(&mut self) {
        if self.shared.primary.scope().is_ok() {
            if self.pending {
                let _ = self.completed.synchronize();
            }
            self.active = None;
        }
    }
}

impl KernelSession for Gaterv3Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv3",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        let fixed_spatial = self
            .shared
            .model
            .ops
            .iter()
            .any(|op| op.kind == OpKind::Attention && op.weight[0] >= 0);
        TilingConstraints {
            alignment: self.shared.model.padded(GateShape { n: 1, h: 1, w: 1 }).h,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: if fixed_spatial { TILE } else { 0 },
        }
    }

    fn tensors(&self) -> IoDesc {
        let dtype = if self.fp16() {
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

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let bytes = self.bytes_for(Self::checked_shape(shape)?)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.output.shape = shape;
        io.input.bytes = bytes;
        io.output.bytes = bytes;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let concrete = Self::checked_shape(shape)?;
        let padded = self.shared.model.padded(concrete);
        if !self.matches(padded) {
            self.shared.model.check_shape(padded)?;
        }
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let buffer_bytes =
            if let Some(active) = self.active.as_ref().filter(|_| self.matches(padded)) {
                active.buffer_sizes()
            } else {
                [
                    self.shared.model.weight_bytes as u64,
                    self.shared.model.resolve(padded)?.arena_bytes as u64,
                    self.shared.workspace_limit as u64,
                    if (self.shared.flags & GT_CREATE_GRAPH) != 0 {
                        concrete.rgb_bytes(self.fp16()) * 2
                    } else {
                        0
                    },
                ]
            };
        Ok(MemoryInfo {
            buffer_bytes,
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let concrete = Self::checked_shape(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = Self::checked_shape(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        self.wait()?;
        let dev = self.shared.primary.device;
        self.active
            .as_mut()
            .unwrap()
            .run_host(dev, concrete, input, output)
    }

    fn enqueue_device(
        &mut self,
        shape: Shape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        let concrete = Self::checked_shape(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare(concrete)?;
        let target = stream;
        let dev = self.shared.primary.device;
        let api = CudaRuntime::driver()?;
        let res = (|| -> Result<()> {
            if self.pending {
                umzi_cuda::check_cuda(
                    unsafe { (api.cu_stream_wait_event)(target, self.completed.raw(), 0) },
                    "cuStreamWaitEvent",
                )?;
            }
            self.active
                .as_mut()
                .unwrap()
                .run_device(dev, concrete, input, output, target)?;
            self.pending = true;
            self.completed.record(target)?;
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
        let mut info = SessionInfo {
            cache_status: CacheStatus::Disabled,
            prepared_input: None,
            buffer_bytes: [self.shared.model.weight_bytes as u64, 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if let Some(active) = &self.active {
            info.cache_status = match active.plan_cache.status {
                PlanCacheStatus::Disabled => CacheStatus::Disabled,
                PlanCacheStatus::Miss => CacheStatus::Miss,
                PlanCacheStatus::Hit => CacheStatus::Hit,
                PlanCacheStatus::Rebuilt => CacheStatus::Rebuilt,
                PlanCacheStatus::Unavailable => CacheStatus::Unavailable,
            };
            info.prepared_input = Some(Shape::nchw(
                active.batch as u32,
                3,
                active.height as u32,
                active.width as u32,
            ));
            info.buffer_bytes = active.buffer_sizes();
            info.startup_device_used_bytes = active.startup_used;
            info.shape_setup_ms = active.setup_ms;
        }
        info
    }

    fn cache_message(&self) -> &str {
        self.active
            .as_ref()
            .map_or("", |a| a.plan_cache.diagnostic.as_str())
    }

    fn kernel_message(&self) -> String {
        let base = self
            .active
            .as_ref()
            .map_or("", |a| a.fusion_diagnostic.as_str());
        if self.warnings.is_empty() {
            base.to_string()
        } else if base.is_empty() {
            self.warnings.join("; ")
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        GATE_STATS
            .iter()
            .enumerate()
            .map(|(idx, &name)| {
                let value = match &self.active {
                    None => 0,
                    Some(a) if idx < STAT_COUNT => i64::from(a.optimization_stats[idx]),
                    Some(a) if idx == STAT_COUNT => i64::from(a.fused_silu_count),
                    Some(a) if idx == STAT_COUNT + 1 => i64::from(a.timed_plans),
                    Some(a) if idx == STAT_COUNT + 2 => a.workspace_bytes as i64,
                    Some(a) => a.peak_workspace_bytes as i64,
                };
                (name, value)
            })
            .collect()
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let clone_cudnn = CudnnHandleGuard::create().ok()?;
        let clone_blas = CublasLtHandleGuard::create().ok()?;
        let completed = CudaEvent::new(self.shared.primary.context, true).ok()?;
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            clone_cudnn: Some(clone_cudnn),
            clone_blas: Some(clone_blas),
            completed,
            pending: false,
            active: None,
            warnings: self.warnings.clone(),
        }))
    }
}

/// Extents, operands and tuning options of one cuBLASLt projection plan.
#[derive(Clone, Copy)]
struct MatmulSpec {
    cin: i32,
    cout: i32,
    count: i32,
    ld_in: i32,
    ld_w: i32,
    /// Bias weight offset, or negative for no bias.
    bias_offset: i32,
    cache_tag: i32,
    input_tensor: usize,
    weight_offset: usize,
    accumulate: bool,
    /// Runs this projection in FP16 inside an FP32 session.
    selective: bool,
    /// Times candidates by CUDA graph replay instead of direct launches.
    replay: bool,
}
