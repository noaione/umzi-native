use std::collections::BTreeMap;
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
use umzi_cuda::sys::cublaslt::{CUBLAS_STATUS_SUCCESS, CUDA_R_16F, CUDA_R_32F};
use umzi_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
use umzi_cuda::sys::cudnn::{
    CUDNN_CONVOLUTION_FWD_ALGO_COUNT, CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_FMA_MATH,
    CUDNN_STATUS_SUCCESS, CUDNN_TENSOR_NHWC, CUDNN_TENSOR_OP_MATH,
};
use umzi_cuda::{
    ConvChoice, ConvShape, CublasLtGemmPlan, CublasLtHandleGuard, CudaError, CudaEvent,
    CudaGraphExec, CudaModule, CudaPlanCache, CudaRuntime, CudaStream, CudnnHandleGuard,
    CudnnLegacyConv, DeviceBuffer, GemmChoice, GemmDesc, GemmIo, KernelImage, MatrixShape,
    PlanCacheStatus, PlanKeyBuilder, PlanShape, PrimaryContext, check_cudnn, cublaslt_version,
    device_used_bytes, device_vram_info, drain_failure, float_to_half, launch_kernel,
    memcpy_d_to_d_async, memset_d8_async, require_device_memory,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::kernels::ConvDims;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const THREADS: i32 = 256;
const DEFAULT_WORKSPACE_MIB: u64 = 64;
const MISSING: u64 = u64::MAX;
const ARCHITECTURE_WORDS: usize = 16;
const MAX_LEVELS: usize = 4;
const BAD_TIMING: f32 = 1e30;
const PLAN_SCHEMA: u32 = 1;

#[derive(Clone, Copy, Default)]
struct Architecture {
    input: u32,
    output: u32,
    scale: u32,
    alignment: u32,
    base: u32,
    levels: u32,
    latent: u32,
    eps: f32,
    encoder: [u32; MAX_LEVELS],
    decoder: [u32; MAX_LEVELS],
}

impl Architecture {
    const fn dim(self, level: usize) -> usize {
        (self.base as usize) << level
    }

    const fn latent_dim(self) -> usize {
        (self.base as usize) << (self.levels as usize)
    }

    const fn keys(self) -> usize {
        self.latent_dim() / 16
    }
}

fn parse_architecture(bytes: &[u8]) -> Result<Architecture> {
    if bytes.len() != ARCHITECTURE_WORDS * 4 {
        return Err(InferError::InvalidArgument(
            "Invalid GateRV2 model metadata size".into(),
        ));
    }
    let mut reader = BinaryReader::new(bytes);
    let mut arch = Architecture {
        input: reader.read_u32()?,
        output: reader.read_u32()?,
        scale: reader.read_u32()?,
        alignment: reader.read_u32()?,
        base: reader.read_u32()?,
        levels: reader.read_u32()?,
        latent: reader.read_u32()?,
        eps: f32::from_bits(reader.read_u32()?),
        encoder: [0; MAX_LEVELS],
        decoder: [0; MAX_LEVELS],
    };
    for v in &mut arch.encoder {
        *v = reader.read_u32()?;
    }
    for v in &mut arch.decoder {
        *v = reader.read_u32()?;
    }

    let mut valid = arch.input == 3
        && arch.output == 3
        && arch.scale == 1
        && (1..=(MAX_LEVELS as u32)).contains(&arch.levels)
        && arch.alignment == (1u32 << arch.levels)
        && (16..=64).contains(&arch.base)
        && arch.base.is_multiple_of(16)
        && (1..=64).contains(&arch.latent)
        && arch.eps > 0.0
        && arch.eps < 1.0
        && (arch.base << (arch.levels - 1)) <= 256
        && (arch.base << arch.levels) / 16 <= 64;
    for i in 0..MAX_LEVELS {
        let used = i < arch.levels as usize;
        valid = valid
            && if used {
                arch.encoder[i] <= 32 && arch.decoder[i] <= 32
            } else {
                arch.encoder[i] == 0 && arch.decoder[i] == 0
            };
    }
    if !valid {
        return Err(InferError::InvalidArgument(
            "Unsupported GateRV2 model architecture".into(),
        ));
    }
    Ok(arch)
}

#[derive(Clone, Copy, Default)]
struct Meta {
    dim: usize,
    norm_scale: usize,
    norm_offset: usize,
    expand_w: usize,
    expand_b: usize,
    local_w: usize,
    local_b: usize,
    sca_w: usize,
    sca_b: usize,
    gamma0: usize,
    glob_scale: usize,
    glob_offset: usize,
    fc1_w: usize,
    fc1_b: usize,
    square_w: usize,
    square_b: usize,
    row_w: usize,
    row_b: usize,
    column_w: usize,
    column_b: usize,
    fc2_w: usize,
    fc2_b: usize,
    gamma1: usize,
}

#[derive(Clone, Copy, Default)]
struct Latent {
    scale: usize,
    offset: usize,
    fc1_w: usize,
    fc1_b: usize,
    qkv_w: usize,
    qkv_b: usize,
    fc2_w: usize,
    fc2_b: usize,
}

#[derive(Clone, Default)]
struct Level {
    dim: usize,
    blocks: Vec<Meta>,
    scale_w: usize,
    shor_w: usize,
    shor_b: usize,
}

#[derive(Clone)]
struct Network {
    counts: Vec<u64>,
    in_w: usize,
    in_b: usize,
    out_w: usize,
    out_b: usize,
    encoder: Vec<Level>,
    decoder: Vec<Level>,
    latent: Vec<Latent>,
}

impl Network {
    fn add(counts: &mut Vec<u64>, count: u64) -> usize {
        counts.push(count);
        counts.len() - 1
    }

    fn meta(counts: &mut Vec<u64>, d: usize) -> Meta {
        let c = d as u64;
        let hidden = 3 * c / 2;
        let branch = c / 8;
        Meta {
            dim: d,
            norm_scale: Self::add(counts, c),
            norm_offset: Self::add(counts, c),
            expand_w: Self::add(counts, 2 * c * c),
            expand_b: Self::add(counts, 2 * c),
            local_w: Self::add(counts, 2 * c * 2 * 9),
            local_b: Self::add(counts, 2 * c),
            sca_w: Self::add(counts, c * c),
            sca_b: Self::add(counts, c),
            gamma0: Self::add(counts, c),
            glob_scale: Self::add(counts, c),
            glob_offset: Self::add(counts, c),
            fc1_w: Self::add(counts, 2 * hidden * c),
            fc1_b: Self::add(counts, 2 * hidden),
            square_w: Self::add(counts, branch * 9),
            square_b: Self::add(counts, branch),
            row_w: Self::add(counts, branch * 11),
            row_b: Self::add(counts, branch),
            column_w: Self::add(counts, branch * 11),
            column_b: Self::add(counts, branch),
            fc2_w: Self::add(counts, c * hidden),
            fc2_b: Self::add(counts, c),
            gamma1: Self::add(counts, c),
        }
    }

    fn build(arch: Architecture) -> Self {
        let mut counts = Vec::new();
        let base = u64::from(arch.base);
        let in_w = Self::add(&mut counts, base * u64::from(arch.input) * 9);
        let in_b = Self::add(&mut counts, base);

        let levels = arch.levels as usize;
        let mut encoder = Vec::with_capacity(levels);
        for level in 0..levels {
            let dim = arch.dim(level);
            let count = arch.encoder[level] as usize;
            let mut blocks = Vec::with_capacity(count);
            for _ in 0..count {
                blocks.push(Self::meta(&mut counts, dim));
            }
            let scale_w = Self::add(&mut counts, ((dim as u64) / 2) * (dim as u64) * 9);
            encoder.push(Level {
                dim,
                blocks,
                scale_w,
                shor_w: 0,
                shor_b: 0,
            });
        }

        let l = arch.latent_dim() as u64;
        let k = arch.keys() as u64;
        let mut latent = Vec::with_capacity(arch.latent as usize);
        for _ in 0..arch.latent {
            latent.push(Latent {
                scale: Self::add(&mut counts, l),
                offset: Self::add(&mut counts, l),
                fc1_w: Self::add(&mut counts, 3 * l * l),
                fc1_b: Self::add(&mut counts, 3 * l),
                qkv_w: Self::add(&mut counts, (2 * k + l) * l),
                qkv_b: Self::add(&mut counts, 2 * k + l),
                fc2_w: Self::add(&mut counts, l * 3 * l / 2),
                fc2_b: Self::add(&mut counts, l),
            });
        }

        let mut decoder = Vec::with_capacity(levels);
        for i in 0..levels {
            let d = (arch.latent_dim() as u64) >> i;
            let half = (d / 2) as usize;
            let scale_w = Self::add(&mut counts, 2 * d * d * 9);
            let shor_w = Self::add(&mut counts, (d / 2) * d);
            let shor_b = Self::add(&mut counts, d / 2);
            let count = arch.decoder[i] as usize;
            let mut blocks = Vec::with_capacity(count);
            for _ in 0..count {
                blocks.push(Self::meta(&mut counts, half));
            }
            decoder.push(Level {
                dim: half,
                blocks,
                scale_w,
                shor_w,
                shor_b,
            });
        }

        let out_w = Self::add(&mut counts, u64::from(arch.output) * base * 9);
        let out_b = Self::add(&mut counts, u64::from(arch.output));

        Self {
            counts,
            in_w,
            in_b,
            out_w,
            out_b,
            encoder,
            decoder,
            latent,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct GaterShape {
    n: i32,
    h: i32,
    w: i32,
}

#[derive(Clone, Copy, Default)]
struct NextNorm {
    scale: usize,
    offset: usize,
    present: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KernelFn {
    InputF32 = 0,
    InputF16 = 1,
    OutputF32 = 2,
    OutputF16 = 3,
    NormCopy = 5,
    NormUnshuffle = 6,
    NormMish = 7,
    NormScaled = 8,
    Mish32 = 9,
    NormMish32 = 10,
    NormScaled32 = 11,
    LocalGate = 12,
    LocalGate32 = 13,
    PoolProject = 14,
    InceptionGate = 15,
    InceptionAligned = 16,
    InceptionGate32 = 17,
    AttentionPrepare = 18,
    AttentionReduce = 19,
    AttentionGate = 20,
    ShuffleConcat = 21,
}

const KERNEL_NAMES: [&str; 22] = [
    "input_conv_f32",
    "input_conv_f16",
    "output_conv_f32",
    "output_conv_f16",
    "weights_to_half",
    "pixel_norm_0",
    "pixel_norm_1",
    "pixel_norm_2",
    "pixel_norm_3",
    "pixel_mish32_128",
    "pixel_norm_mish32_128",
    "pixel_norm_scaled32_128",
    "local_gate",
    "local_gate32_128",
    "pool_project",
    "inception_gate",
    "inception_gate_aligned",
    "inception_gate32_128",
    "attention_prepare",
    "attention_reduce",
    "attention_gate",
    "shuffle_concat",
];

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    functions: [CUfunction; 22],
    _weights32: DeviceBuffer,
    _weights16: DeviceBuffer,
    cudnn_shared: Option<CudnnHandleGuard>,
    blas_shared: Option<CublasLtHandleGuard>,
}

unsafe impl Send for SharedResources {}
unsafe impl Sync for SharedResources {}

pub struct Gaterv2Session {
    shared: Arc<SharedResources>,
    weights: CUdeviceptr,
    half_weights: CUdeviceptr,
    cudnn_owned: Option<CudnnHandleGuard>,
    blas_owned: Option<CublasLtHandleGuard>,
    stream: CudaStream,
    completed: CudaEvent,
    timing: [CudaEvent; 2],
    arch: Architecture,
    network: Network,
    offsets32: Vec<u64>,
    offsets16: Vec<u64>,
    weight32_bytes: usize,
    weight16_bytes: usize,
    tune_plans: bool,
    workspace_limit: u64,
    use_graph: bool,
    fp16: bool,
    pending: bool,
    prepared: GaterShape,
    request: GaterShape,
    convolutions: BTreeMap<PlanShape, CudnnLegacyConv>,
    gemms: BTreeMap<PlanShape, CublasLtGemmPlan>,
    arena: DeviceBuffer,
    local_part: DeviceBuffer,
    multiplier: DeviceBuffer,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    scratch: DeviceBuffer,
    norm: CUdeviceptr,
    gated: CUdeviceptr,
    skips: [CUdeviceptr; MAX_LEVELS],
    downsampled: [CUdeviceptr; MAX_LEVELS],
    upsampled: [CUdeviceptr; MAX_LEVELS],
    projected: [CUdeviceptr; MAX_LEVELS + 1],
    latent_x: CUdeviceptr,
    qkv: CUdeviceptr,
    key_sum: CUdeviceptr,
    value_sum: CUdeviceptr,
    matrix: CUdeviceptr,
    key_part: CUdeviceptr,
    value_part: CUdeviceptr,
    matrix_part: CUdeviceptr,
    executable: Option<CudaGraphExec>,
    input_rgb: CUdeviceptr,
    output_rgb: CUdeviceptr,
    activation_bytes: usize,
    workspace_bytes: usize,
    peak_workspace_bytes: usize,
    io_bytes: u64,
    setup_ms: [f64; 4],
    startup_used: [u64; 4],
    timed_plans: i32,
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    plan_key: Digest,
    cache_environment_error: String,
    plan_cache: CudaPlanCache,
    warnings: Vec<String>,
}

impl Gaterv2Session {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV2 model payload version".into(),
            ));
        }
        if !matches!(options.precision, Precision::Mixed | Precision::Fp16) {
            return Err(InferError::InvalidArgument(
                "Unsupported GateRV2 session precision".into(),
            ));
        }
        let fp16 = options.precision == Precision::Fp16;
        let (tune_plans, workspace_limit) = Self::parse_options(options)?;
        let arch = parse_architecture(package.section(1))?;
        let network = Network::build(arch);
        let table = package.section(2);
        let data = package.section(3);
        let checkpoint = package.section(4);
        if !checkpoint.is_empty() && checkpoint.len() != 32 {
            return Err(InferError::InvalidArgument(
                "Invalid GateRV2 model metadata size".into(),
            ));
        }
        if table.len() != network.counts.len() * 16
            || data.is_empty()
            || data.len() > (512usize << 20)
        {
            return Err(InferError::InvalidArgument(
                "Invalid GateRV2 parameter table or weights".into(),
            ));
        }
        let mut reader = BinaryReader::new(table);
        let mut package_offsets = Vec::with_capacity(network.counts.len());
        let mut end = 0u64;
        for (idx, &count) in network.counts.iter().enumerate() {
            let offset = reader.read_u64()?;
            let stored = reader.read_u64()?;
            if stored != count
                || offset % 256 != 0
                || offset < end
                || offset > data.len() as u64
                || count > ((data.len() as u64) - offset) / 4
            {
                return Err(InferError::InvalidArgument(format!(
                    "Invalid GateRV2 parameter {idx}"
                )));
            }
            package_offsets.push(offset);
            end = offset + count * 4;
        }
        if end as usize != data.len() {
            return Err(InferError::InvalidArgument(
                "Unexpected trailing GateRV2 weight data".into(),
            ));
        }

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::GateRV2);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 22];
        for (i, name) in KERNEL_NAMES.iter().enumerate() {
            functions[i] = module.function(name)?;
        }
        let stream = CudaStream::new_non_blocking(primary.context)?;
        let completed = CudaEvent::new(primary.context, true)?;
        let timing = [
            CudaEvent::new(primary.context, false)?,
            CudaEvent::new(primary.context, false)?,
        ];
        let cudnn_shared = CudnnHandleGuard::create()?;
        let blas_shared = CublasLtHandleGuard::create()?;

        let UploadedWeights {
            weights32,
            weights16,
            offsets32,
            offsets16,
            weight32_bytes,
            weight16_bytes,
        } = Self::upload_weights(
            primary.context,
            primary.device,
            &network,
            data,
            &package_offsets,
        )?;
        let w32_ptr = weights32.as_ptr();
        let w16_ptr = weights16.as_ptr();

        let (cache_environment, cache_environment_error) = if let Some(dir) = &options.cache_dir
            && !dir.as_os_str().is_empty()
        {
            match Self::compute_cache_env(
                &package.digest,
                image,
                primary.device,
                fp16,
                tune_plans,
                workspace_limit,
            ) {
                Ok(d) => (d, String::new()),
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
            _weights32: weights32,
            _weights16: weights16,
            cudnn_shared: Some(cudnn_shared),
            blas_shared: Some(blas_shared),
        });

        Ok(Self {
            shared,
            weights: w32_ptr,
            half_weights: w16_ptr,
            cudnn_owned: None,
            blas_owned: None,
            stream,
            completed,
            timing,
            arch,
            network,
            offsets32,
            offsets16,
            weight32_bytes,
            weight16_bytes,
            tune_plans,
            workspace_limit,
            use_graph: options.enable_cuda_graph,
            fp16,
            pending: false,
            prepared: GaterShape::default(),
            request: GaterShape::default(),
            convolutions: BTreeMap::new(),
            gemms: BTreeMap::new(),
            arena: DeviceBuffer::empty(ctx),
            local_part: DeviceBuffer::empty(ctx),
            multiplier: DeviceBuffer::empty(ctx),
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            norm: 0,
            gated: 0,
            skips: [0; MAX_LEVELS],
            downsampled: [0; MAX_LEVELS],
            upsampled: [0; MAX_LEVELS],
            projected: [0; MAX_LEVELS + 1],
            latent_x: 0,
            qkv: 0,
            key_sum: 0,
            value_sum: 0,
            matrix: 0,
            key_part: 0,
            value_part: 0,
            matrix_part: 0,
            executable: None,
            input_rgb: 0,
            output_rgb: 0,
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            io_bytes: 0,
            setup_ms: [0.0; 4],
            startup_used: [0; 4],
            timed_plans: 0,
            cache_dir: options
                .cache_dir
                .clone()
                .filter(|p| !p.as_os_str().is_empty()),
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::GateRV2.id(), PLAN_SCHEMA, false),
            warnings: Vec::new(),
        })
    }

    fn parse_options(options: &SessionOptions) -> Result<(bool, u64)> {
        let mut tune_plans = true;
        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        let mut seen_tune = false;
        let mut seen_ws = false;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "tune_plans" if !seen_tune => {
                    if value != 0 && value != 1 {
                        return Err(InferError::InvalidArgument(
                            "GateRV2 option tune_plans must be 0 or 1".into(),
                        ));
                    }
                    tune_plans = value != 0;
                    seen_tune = true;
                }
                "workspace_mib" if !seen_ws => {
                    if !(0..=1024).contains(&value) {
                        return Err(InferError::InvalidArgument(
                            "GateRV2 option workspace_mib must be between 0 and 1024".into(),
                        ));
                    }
                    workspace_limit = (value as u64) << 20;
                    seen_ws = true;
                }
                "tune_plans" | "workspace_mib" => {
                    return Err(InferError::InvalidArgument(format!(
                        "Duplicate GateRV2 option: {name}"
                    )));
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown GateRV2 option: {name} (expected tune_plans or workspace_mib)"
                    )));
                }
            }
        }
        Ok((tune_plans, workspace_limit))
    }

    fn compute_cache_env(
        digest: &Digest,
        image: &KernelImage,
        device: i32,
        fp16: bool,
        tune_plans: bool,
        workspace_limit: u64,
    ) -> Result<Digest> {
        let algo_size = std::mem::size_of::<umzi_cuda::sys::cublaslt::CublasLtMatmulAlgo>() as u64;
        let blas_ver = cublaslt_version()? as u64;
        Ok(PlanKeyBuilder::new(
            ModelFamily::GateRV2.id(),
            PLAN_SCHEMA,
            digest,
            image,
            device,
        )?
        .u64(algo_size)
        .u64(blas_ver)
        .flag(fp16)
        .flag(tune_plans)
        .u64(workspace_limit)
        .finish())
    }

    fn parameter_use(net: &Network) -> Vec<u8> {
        let mut use_mask = vec![0u8; net.counts.len()];
        let fp32 = |mask: &mut [u8], items: &[usize]| {
            for &i in items {
                mask[i] |= 1;
            }
        };
        let fp16 = |mask: &mut [u8], items: &[usize]| {
            for &i in items {
                mask[i] |= 2;
            }
        };
        fp32(&mut use_mask, &[net.in_w, net.in_b, net.out_w, net.out_b]);
        let mark_meta = |mask: &mut [u8], m: &Meta| {
            fp32(
                mask,
                &[
                    m.norm_scale,
                    m.norm_offset,
                    m.local_w,
                    m.local_b,
                    m.sca_w,
                    m.sca_b,
                    m.gamma0,
                    m.glob_scale,
                    m.glob_offset,
                    m.square_w,
                    m.square_b,
                    m.row_w,
                    m.row_b,
                    m.column_w,
                    m.column_b,
                    m.gamma1,
                ],
            );
            fp16(
                mask,
                &[m.expand_w, m.expand_b, m.fc1_w, m.fc1_b, m.fc2_w, m.fc2_b],
            );
        };
        for level in &net.encoder {
            for m in &level.blocks {
                mark_meta(&mut use_mask, m);
            }
            fp16(&mut use_mask, &[level.scale_w]);
        }
        for block in &net.latent {
            fp32(&mut use_mask, &[block.scale, block.offset, block.qkv_b]);
            fp16(
                &mut use_mask,
                &[
                    block.fc1_w,
                    block.fc1_b,
                    block.qkv_w,
                    block.fc2_w,
                    block.fc2_b,
                ],
            );
        }
        for level in &net.decoder {
            fp16(&mut use_mask, &[level.scale_w, level.shor_w, level.shor_b]);
            for m in &level.blocks {
                mark_meta(&mut use_mask, m);
            }
        }
        use_mask
    }

    fn upload_weights(
        ctx: umzi_cuda::sys::cuda::CUcontext,
        dev: i32,
        net: &Network,
        data: &[u8],
        package_offsets: &[u64],
    ) -> Result<UploadedWeights> {
        let mut values = vec![0f32; data.len() / 4];
        for (value, chunk) in values.iter_mut().zip(data.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*chunk);
        }

        let to_krsc = |values: &mut [f32],
                       index: usize,
                       outputs: usize,
                       inputs: usize,
                       row_fn: &dyn Fn(usize) -> usize| {
            let base = (package_offsets[index] as usize) / 4;
            let original = values[base..base + outputs * inputs * 9].to_vec();
            for o in 0..outputs {
                let dst_o = row_fn(o);
                for i in 0..inputs {
                    for t in 0..9 {
                        values[base + (dst_o * 9 + t) * inputs + i] =
                            original[(o * inputs + i) * 9 + t];
                    }
                }
            }
        };

        let pack_local_weights = |values: &mut [f32], level: &Level| {
            let channels = level.dim;
            for meta in &level.blocks {
                let base = (package_offsets[meta.local_w] as usize) / 4;
                let original = values[base..base + 2 * channels * 18].to_vec();
                for tap in 0..18 {
                    for pair in 0..(channels / 2) {
                        let packed = base + tap * 2 * channels + 4 * pair;
                        for side in 0..2 {
                            for output in 0..2 {
                                values[packed + 2 * side + output] =
                                    original[(side * channels + 2 * pair + output) * 18 + tap];
                            }
                        }
                    }
                }
            }
        };

        for level in &net.encoder {
            to_krsc(&mut values, level.scale_w, level.dim / 2, level.dim, &|o| o);
            pack_local_weights(&mut values, level);
        }
        for level in &net.decoder {
            let half = level.dim;
            let dim = 2 * half;
            to_krsc(&mut values, level.scale_w, 2 * dim, dim, &|o| {
                (o % 4) * half + o / 4
            });
            pack_local_weights(&mut values, level);
        }

        let use_mask = Self::parameter_use(net);
        let mut offsets32 = vec![MISSING; net.counts.len()];
        let mut offsets16 = vec![MISSING; net.counts.len()];
        let mut packed32: Vec<u8> = Vec::new();
        let mut packed16: Vec<u8> = Vec::new();
        for (i, &count) in net.counts.iter().enumerate() {
            let src_start = (package_offsets[i] as usize) / 4;
            let src_slice = &values[src_start..src_start + (count as usize)];
            if (use_mask[i] & 1) != 0 {
                let aligned_len = (packed32.len() + 255) & !255;
                packed32.resize(aligned_len, 0);
                offsets32[i] = packed32.len() as u64;
                for &v in src_slice {
                    packed32.extend_from_slice(&v.to_le_bytes());
                }
            }
            if (use_mask[i] & 2) != 0 {
                let aligned_len = (packed16.len() + 255) & !255;
                packed16.resize(aligned_len, 0);
                offsets16[i] = packed16.len() as u64;
                for &v in src_slice {
                    packed16.extend_from_slice(&float_to_half(v).to_le_bytes());
                }
            }
        }

        let w32_bytes = packed32.len();
        let w16_bytes = packed16.len();
        let dev32 = DeviceBuffer::alloc(ctx, dev, w32_bytes.max(256), "GateRV2 FP32 weights")?;
        dev32.upload(&packed32)?;
        let dev16 = DeviceBuffer::alloc(ctx, dev, w16_bytes.max(256), "GateRV2 FP16 weights")?;
        dev16.upload(&packed16)?;
        Ok(UploadedWeights {
            weights32: dev32,
            weights16: dev16,
            offsets32,
            offsets16,
            weight32_bytes: w32_bytes,
            weight16_bytes: w16_bytes,
        })
    }

    fn cudnn_raw(&self) -> umzi_cuda::sys::cudnn::CudnnHandle {
        self.cudnn_owned
            .as_ref()
            .or(self.shared.cudnn_shared.as_ref())
            .expect("cuDNN handle initialized")
            .raw()
    }

    fn blas_raw(&self) -> umzi_cuda::sys::cublaslt::CublasLtHandle {
        self.blas_owned
            .as_ref()
            .or(self.shared.blas_shared.as_ref())
            .expect("cuBLASLt handle initialized")
            .raw()
    }

    fn param(&self, index: usize) -> Result<CUdeviceptr> {
        let off = self.offsets32[index];
        if off == MISSING {
            return Err(InferError::InvalidArgument(
                "GateRV2 parameter has no FP32 copy".into(),
            ));
        }
        Ok(self.weights + off)
    }

    fn filter(&self, index: usize) -> Result<CUdeviceptr> {
        let off = self.offsets16[index];
        if off == MISSING {
            return Err(InferError::InvalidArgument(
                "GateRV2 parameter has no FP16 copy".into(),
            ));
        }
        Ok(self.half_weights + off)
    }

    const fn io_element(&self) -> u64 {
        if self.fp16 { 2 } else { 4 }
    }

    fn checked(&self, shape: Shape) -> Result<GaterShape> {
        if shape.rank != 4 || shape.dimensions[1] != 3 {
            return Err(InferError::InvalidArgument(
                "GateRV2 input requires RGB NCHW".into(),
            ));
        }
        let n = shape.dimensions[0];
        let h = shape.dimensions[2];
        let w = shape.dimensions[3];
        if n == 0 || h == 0 || w == 0 || n > 4096 || h > 65536 || w > 65536 {
            return Err(InferError::InvalidArgument(
                "Batch, height and width must be positive and fit native indexing".into(),
            ));
        }
        let align = self.arch.alignment;
        let pad_h = (align - h % align) % align;
        let pad_w = (align - w % align) % align;
        if pad_h >= h || pad_w >= w {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 reflection padding is invalid for {h}x{w}"
            )));
        }
        Ok(GaterShape {
            n: n as i32,
            h: h as i32,
            w: w as i32,
        })
    }

    const fn padded(&self, shape: GaterShape) -> GaterShape {
        let align = self.arch.alignment as i32;
        GaterShape {
            n: shape.n,
            h: (shape.h + align - 1) / align * align,
            w: (shape.w + align - 1) / align * align,
        }
    }

    fn total_elements(&self, p: GaterShape) -> Result<u64> {
        let total = (p.n as u64) * (p.h as u64) * (p.w as u64) * 3 * u64::from(self.arch.base);
        if total > (i32::MAX as u64) - 256 {
            return Err(InferError::InvalidArgument(
                "Requested shape exceeds native tensor indexing limits".into(),
            ));
        }
        Ok(total)
    }

    const fn tokens(&self) -> i32 {
        (self.prepared.h >> self.arch.levels) * (self.prepared.w >> self.arch.levels)
    }

    const fn chunks(&self) -> i32 {
        (self.tokens() + 63) / 64
    }

    const fn gate_grid(channels: i32, h: i32, w: i32, n: i32) -> (u32, u32, u32) {
        let columns = THREADS / (channels / 2);
        (
            ((w + columns - 1) / columns) as u32,
            ((h + 3) / 4) as u32,
            n as u32,
        )
    }

    fn io_bytes_for(&self, s: GaterShape) -> u64 {
        (s.n as u64) * 3 * (s.h as u64) * (s.w as u64) * self.io_element()
    }

    fn arena_bytes_for(&self, s: GaterShape) -> u64 {
        let n = s.n as u64;
        let pixels = (s.h as u64) * (s.w as u64);
        let levels = self.arch.levels as usize;
        let aligned = |b: u64| (b + 255) & !255;
        let features =
            |level: usize| n * (self.arch.dim(level) as u64) * (pixels >> (2 * level)) * 2;
        let mut prefix = 0u64;
        let mut skip_ends = [0u64; MAX_LEVELS + 1];
        for (level, slot) in skip_ends.iter_mut().enumerate().take(levels + 1) {
            prefix += aligned(features(level));
            *slot = prefix;
        }
        let l = self.arch.latent_dim() as u64;
        let k = self.arch.keys() as u64;
        let t = pixels >> (2 * levels);
        let c = t.div_ceil(64);
        prefix += aligned(n * t * (2 * k + l) * 4);
        prefix += aligned(n * k * 4);
        prefix += aligned(n * l * 4);
        prefix += aligned(n * k * l * 4);
        if c > 1 {
            prefix += aligned(n * c * k * 4);
            prefix += aligned(n * c * l * 4);
            prefix += aligned(n * c * k * l * 4);
        }
        let mut projection_end = prefix + aligned(3 * features(levels));
        for level in 0..levels {
            let size = features(level);
            let proj = aligned(3 * size).max(aligned(size) + aligned(2 * size));
            projection_end = projection_end
                .max(skip_ends[level] + proj)
                .max(skip_ends[level + 1] + aligned(size));
        }
        let share_norm = self.arch.base != 48;
        let gate_bytes = aligned(3 * features(0) / 2);
        let gate_offset = projection_end + if share_norm { 0 } else { aligned(features(0)) };
        gate_offset + gate_bytes
    }

    fn local_part_bytes_for(&self, s: GaterShape) -> u64 {
        let mut parts = 0u64;
        for level in 0..(self.arch.levels as usize) {
            let dim = self.arch.dim(level) as i32;
            let grid = Self::gate_grid(dim, s.h >> level, s.w >> level, 1);
            parts = parts.max(u64::from(grid.0) * u64::from(grid.1) * (dim as u64));
        }
        (s.n as u64) * parts * 4
    }

    const fn multiplier_bytes_for(&self, s: GaterShape) -> u64 {
        (s.n as u64) * 256 * 4
    }

    fn allocate_activations(&mut self, s: GaterShape, stream: CUstream) -> Result<()> {
        let n = s.n as u64;
        let pixels = (s.h as u64) * (s.w as u64);
        let levels = self.arch.levels as usize;
        let aligned = |b: u64| (b + 255) & !255;
        let features =
            |level: usize| n * (self.arch.dim(level) as u64) * (pixels >> (2 * level)) * 2;
        let mut prefix = 0u64;
        let mut skip_offsets = [0u64; MAX_LEVELS + 1];
        let mut skip_ends = [0u64; MAX_LEVELS + 1];
        let mut projection_sizes = [0u64; MAX_LEVELS + 1];
        for level in 0..=levels {
            let off = prefix;
            prefix += aligned(features(level));
            skip_offsets[level] = off;
            skip_ends[level] = prefix;
        }
        let mut reserve = |bytes: u64| -> u64 {
            let off = prefix;
            prefix += aligned(bytes);
            off
        };
        let l = self.arch.latent_dim() as u64;
        let k = self.arch.keys() as u64;
        let t = pixels >> (2 * levels);
        let c = t.div_ceil(64);
        let qkv_offset = reserve(n * t * (2 * k + l) * 4);
        let key_offset = reserve(n * k * 4);
        let value_offset = reserve(n * l * 4);
        let matrix_offset = reserve(n * k * l * 4);
        let key_part_offset = reserve(if c > 1 { n * c * k * 4 } else { 0 });
        let value_part_offset = reserve(if c > 1 { n * c * l * 4 } else { 0 });
        let matrix_part_offset = reserve(if c > 1 { n * c * k * l * 4 } else { 0 });
        projection_sizes[levels] = aligned(3 * features(levels));
        let mut projection_end = prefix + projection_sizes[levels];
        for level in 0..levels {
            let size = features(level);
            projection_sizes[level] = aligned(3 * size).max(aligned(size) + aligned(2 * size));
            projection_end = projection_end
                .max(skip_ends[level] + projection_sizes[level])
                .max(skip_ends[level + 1] + aligned(size));
        }
        let share_norm = self.arch.base != 48;
        let gate_bytes = aligned(3 * features(0) / 2);
        let gate_offset = projection_end + if share_norm { 0 } else { aligned(features(0)) };
        let arena_bytes = gate_offset + gate_bytes;

        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        self.arena =
            DeviceBuffer::alloc(ctx, dev, (arena_bytes as usize).max(256), "GateRV2 arena")?;
        self.activation_bytes += arena_bytes as usize;
        let arena_ptr = self.arena.as_ptr();
        memset_d8_async(arena_ptr, 0, arena_bytes as usize, stream)?;

        self.norm = arena_ptr + projection_end;
        self.gated = arena_ptr + gate_offset;
        for level in 0..levels {
            self.skips[level] = arena_ptr + skip_offsets[level];
            self.projected[level] = self.norm - projection_sizes[level];
            self.downsampled[level] = self.norm - aligned(features(level + 1));
            self.upsampled[level] = self.norm - aligned(features(level));
        }
        self.projected[levels] = self.norm - projection_sizes[levels];
        self.latent_x = arena_ptr + skip_offsets[levels];
        self.qkv = arena_ptr + qkv_offset;
        self.key_sum = arena_ptr + key_offset;
        self.value_sum = arena_ptr + value_offset;
        self.matrix = arena_ptr + matrix_offset;
        self.key_part = if c > 1 {
            arena_ptr + key_part_offset
        } else {
            0
        };
        self.value_part = if c > 1 {
            arena_ptr + value_part_offset
        } else {
            0
        };
        self.matrix_part = if c > 1 {
            arena_ptr + matrix_part_offset
        } else {
            0
        };
        Ok(())
    }

    fn wait(&mut self) -> Result<()> {
        if self.pending {
            self.completed.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }

    fn release_shape(&mut self) {
        self.executable = None;
        self.convolutions.clear();
        self.gemms.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::GateRV2.id(), PLAN_SCHEMA, false);
        let ctx = self.shared.primary.context;
        self.arena = DeviceBuffer::empty(ctx);
        self.local_part = DeviceBuffer::empty(ctx);
        self.multiplier = DeviceBuffer::empty(ctx);
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.scratch = DeviceBuffer::empty(ctx);
        self.prepared = GaterShape::default();
        self.request = GaterShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.peak_workspace_bytes = 0;
        self.io_bytes = 0;
        self.setup_ms = [0.0; 4];
        self.startup_used = [0; 4];
        self.timed_plans = 0;
    }

    fn resize_workspace(&mut self, bytes: usize) -> Result<()> {
        let ctx = self.shared.primary.context;
        if bytes == self.scratch.len() {
            return Ok(());
        }
        self.stream.synchronize()?;
        self.scratch = DeviceBuffer::empty(ctx);
        if bytes > 0 {
            self.scratch =
                DeviceBuffer::alloc(ctx, self.shared.primary.device, bytes, "GateRV2 workspace")?;
            self.peak_workspace_bytes = self.peak_workspace_bytes.max(bytes);
            self.startup_used[1] = self.startup_used[1].max(device_used_bytes()?);
        }
        Ok(())
    }

    fn ensure_workspace(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.scratch.len() {
            self.resize_workspace(bytes)?;
        }
        Ok(())
    }

    fn load_plan_cache(&mut self, p: GaterShape) {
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
        hasher.update(p.n.to_le_bytes());
        hasher.update(p.h.to_le_bytes());
        hasher.update(p.w.to_le_bytes());
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "gaterv2", &self.plan_key);
    }

    fn bind_stream(&self, target: CUstream) -> Result<()> {
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.set_stream)(self.cudnn_raw(), target) },
            "cudnnSetStream",
        )?;
        Ok(())
    }

    fn prepare(&mut self, shape: GaterShape) -> Result<()> {
        let p = self.padded(shape);
        if self.prepared == p {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();
        let res = self.prepare_inner(p);
        if res.is_err() {
            let _ = self.stream.synchronize();
            self.release_shape();
        }
        res
    }

    fn prepare_inner(&mut self, p: GaterShape) -> Result<()> {
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;

        let t0 = Instant::now();
        self.startup_used[0] = device_used_bytes()?;
        let n = p.n as u64;
        let pixels = (p.h as u64) * (p.w as u64);
        self.total_elements(p)?;
        let local_bytes = self.local_part_bytes_for(p);
        let mult_bytes = self.multiplier_bytes_for(p);
        let stage_bytes = n * 3 * pixels * self.io_element();
        let total_shape = self.arena_bytes_for(p).max(256)
            + local_bytes.max(256)
            + mult_bytes.max(256)
            + 2 * stage_bytes;
        require_device_memory(total_shape as usize, "GateRV2 shape buffers", dev)?;

        let stream_raw = self.stream.raw();
        self.allocate_activations(p, stream_raw)?;
        self.prepared = p;
        self.local_part = DeviceBuffer::alloc(
            ctx,
            dev,
            (local_bytes as usize).max(256),
            "GateRV2 local_part",
        )?;
        self.activation_bytes += local_bytes as usize;
        self.multiplier = DeviceBuffer::alloc(
            ctx,
            dev,
            (mult_bytes as usize).max(256),
            "GateRV2 multiplier",
        )?;
        self.activation_bytes += mult_bytes as usize;
        self.io_bytes = stage_bytes;
        self.stage_in =
            DeviceBuffer::alloc(ctx, dev, stage_bytes as usize, "GateRV2 staging input")?;
        self.stage_out =
            DeviceBuffer::alloc(ctx, dev, stage_bytes as usize, "GateRV2 staging output")?;
        memset_d8_async(self.stage_in.as_ptr(), 0, stage_bytes as usize, stream_raw)?;
        self.request = p;
        self.startup_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        self.load_plan_cache(p);
        self.bind_stream(stream_raw)?;
        self.input_rgb = self.stage_in.as_ptr();
        self.output_rgb = self.stage_out.as_ptr();
        self.forward(stream_raw)?;
        self.stream.synchronize()?;
        self.startup_used[2] = device_used_bytes()?;
        let plan_key = self.plan_key;
        self.plan_cache.save(&plan_key);
        let ws_bytes = self.workspace_bytes;
        self.resize_workspace(ws_bytes)?;
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        self.forward(stream_raw)?;
        self.stream.synchronize()?;
        self.setup_ms[2] = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        if self.use_graph {
            let this_ptr = self as *mut Self;
            let exec = CudaGraphExec::capture(ctx, stream_raw, || {
                unsafe { (*this_ptr).forward(stream_raw) }
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
        } else {
            self.stage_in = DeviceBuffer::empty(ctx);
            self.stage_out = DeviceBuffer::empty(ctx);
            self.input_rgb = 0;
            self.output_rgb = 0;
        }
        self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
        self.startup_used[3] = device_used_bytes()?;
        Ok(())
    }

    fn prepare_exact(&mut self, shape: GaterShape) -> Result<()> {
        self.prepare(shape)?;
        if self.request != shape && self.executable.is_some() {
            self.wait()?;
            let t3 = Instant::now();
            self.executable = None;
            self.request = shape;
            self.input_rgb = self.stage_in.as_ptr();
            self.output_rgb = self.stage_out.as_ptr();
            let stream_raw = self.stream.raw();
            self.bind_stream(stream_raw)?;
            let this_ptr = self as *mut Self;
            let exec = CudaGraphExec::capture(self.shared.primary.context, stream_raw, || {
                unsafe { (*this_ptr).forward(stream_raw) }
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
            self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
            self.startup_used[3] = device_used_bytes()?;
        }
        Ok(())
    }

    fn measure_candidate<F>(&self, stream: CUstream, mut run: F) -> Result<f32>
    where
        F: FnMut() -> Result<bool>,
    {
        if !run()? {
            return Ok(BAD_TIMING);
        }
        self.timing[0].record(stream)?;
        for _ in 0..3 {
            if !run()? {
                return Ok(BAD_TIMING);
            }
        }
        self.timing[1].record(stream)?;
        self.timing[1].synchronize()?;
        Ok(self.timing[1].elapsed_ms_since(&self.timing[0])? / 3.0)
    }

    fn launch3(
        &self,
        stream: CUstream,
        id: KernelFn,
        grid: (u32, u32, u32),
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        launch_kernel(
            self.shared.functions[id as usize],
            stream,
            grid,
            (block, 1, 1),
            0,
            params,
        )?;
        Ok(())
    }

    fn elementwise(
        &self,
        stream: CUstream,
        id: KernelFn,
        total: i32,
        prefix: &mut [*mut c_void],
    ) -> Result<()> {
        let mut tot = total;
        let mut params = Vec::with_capacity(prefix.len() + 1);
        params.extend_from_slice(prefix);
        params.push((&mut tot as *mut i32).cast());
        let grid_x = ((total + THREADS - 1) / THREADS) as u32;
        self.launch3(stream, id, (grid_x, 1, 1), THREADS as u32, &mut params)
    }

    fn gemm(&mut self, stream: CUstream, proj: &Projection) -> Result<()> {
        let Projection {
            out,
            input,
            input_stride,
            cin,
            cout,
            rows,
            weight_idx,
            bias_idx,
            fp32_output,
        } = *proj;

        let key: PlanShape = [cin, cout, rows, input_stride, i32::from(fp32_output)];
        let bias_ptr = if fp32_output {
            self.param(bias_idx)?
        } else {
            self.filter(bias_idx)?
        };
        let weight_ptr = self.filter(weight_idx)?;
        let blas = self.blas_raw();
        let io = GemmIo {
            out,
            input,
            weight: weight_ptr,
            bias: Some(bias_ptr),
            accumulate: false,
        };

        if !self.gemms.contains_key(&key) {
            let half_compute = self.fp16 && !fp32_output;
            let bias_type = if fp32_output { CUDA_R_32F } else { CUDA_R_16F };
            let out_type = if fp32_output { CUDA_R_32F } else { CUDA_R_16F };
            let mut plan = CublasLtGemmPlan::new(&GemmDesc {
                half_compute,
                with_bias: true,
                bias_type: Some(bias_type),
                weight: MatrixShape {
                    rows: cin as u64,
                    cols: cout as u64,
                    ld: i64::from(cin),
                },
                input: MatrixShape {
                    rows: cin as u64,
                    cols: rows as u64,
                    ld: i64::from(input_stride),
                },
                output_type: out_type,
                output: MatrixShape {
                    rows: cout as u64,
                    cols: rows as u64,
                    ld: i64::from(cout),
                },
            })?;

            let mut restored = false;
            if let Some(&choice) = self.plan_cache.gemms.get(&key) {
                plan.set_bias_pointer(bias_ptr)?;
                if choice.workspace <= self.workspace_limit
                    && let Some(checked) = plan.check_algo(blas, &choice.algorithm)?
                    && checked.workspace_size as u64 == choice.workspace
                {
                    plan.algorithm = choice.algorithm;
                    plan.workspace = checked.workspace_size;
                    self.ensure_workspace(plan.workspace)?;
                    if plan.matmul_status(
                        blas,
                        &plan.algorithm,
                        self.scratch.as_ptr(),
                        plan.workspace,
                        io,
                        stream,
                    )? == CUBLAS_STATUS_SUCCESS
                    {
                        self.workspace_bytes = self.workspace_bytes.max(plan.workspace);
                        restored = true;
                    }
                }
                if !restored {
                    plan.set_bias_pointer(0)?;
                }
            }

            if !restored {
                self.plan_cache.record_tuning();
                let results = plan.heuristics(blas, self.workspace_limit, 8)?;
                if results.is_empty() {
                    return Err(InferError::InvalidArgument(
                        "No cuBLASLt plan for a GateRV2 projection".into(),
                    ));
                }
                let mut best = BAD_TIMING;
                let mut chosen: Option<(umzi_cuda::sys::cublaslt::CublasLtMatmulAlgo, usize)> =
                    None;
                for cand in &results {
                    if cand.state != CUBLAS_STATUS_SUCCESS
                        || (cand.workspace_size as u64) > self.workspace_limit
                    {
                        continue;
                    }
                    if !self.tune_plans {
                        chosen = Some((cand.algo, cand.workspace_size));
                        break;
                    }
                    self.ensure_workspace(cand.workspace_size)?;
                    let scratch_ptr = self.scratch.as_ptr();
                    let ws = cand.workspace_size;
                    let algo = cand.algo;
                    let elapsed = self.measure_candidate(stream, || {
                        let st = plan.matmul_status(blas, &algo, scratch_ptr, ws, io, stream)?;
                        Ok(st == CUBLAS_STATUS_SUCCESS)
                    })?;
                    if elapsed < best {
                        best = elapsed;
                        chosen = Some((algo, ws));
                    }
                }
                let Some((algo, ws)) = chosen else {
                    return Err(InferError::InvalidArgument(
                        "No working cuBLASLt plan for a GateRV2 projection".into(),
                    ));
                };
                plan.algorithm = algo;
                plan.workspace = ws;
                self.ensure_workspace(ws)?;
                self.workspace_bytes = self.workspace_bytes.max(ws);
                self.plan_cache.gemms.insert(
                    key,
                    GemmChoice {
                        algorithm: algo,
                        workspace: ws as u64,
                    },
                );
                if self.tune_plans {
                    self.timed_plans += 1;
                }
            }
            self.gemms.insert(key, plan);
        }

        self.gemms[&key].execute(blas, io, self.scratch.as_ptr(), stream)?;
        Ok(())
    }

    fn conv3x3(
        &mut self,
        stream: CUstream,
        out: CUdeviceptr,
        input: CUdeviceptr,
        dims: ConvDims,
        weight_idx: usize,
    ) -> Result<()> {
        let ConvDims { h, w, cin, cout } = dims;
        let (cin, cout) = (cin as i32, cout as i32);

        let key: PlanShape = [cin, cout, h, w, self.prepared.n];
        let weight_ptr = self.filter(weight_idx)?;
        let cudnn = self.cudnn_raw();

        if !self.convolutions.contains_key(&key) {
            let compute_type = if self.fp16 {
                CUDNN_DATA_HALF
            } else {
                CUDNN_DATA_FLOAT
            };
            let mut conv = CudnnLegacyConv::new_unselected(
                ConvShape {
                    n: self.prepared.n,
                    h,
                    w,
                    cin,
                    cout,
                    kh: 3,
                    kw: 3,
                },
                CUDNN_DATA_HALF,
                compute_type,
                CUDNN_TENSOR_NHWC,
            )?;

            let mut restored = false;
            if let Some(&choice) = self.plan_cache.convolutions.get(&key)
                && (choice.algorithm as usize) < CUDNN_CONVOLUTION_FWD_ALGO_COUNT
                && (choice.math as i32) <= CUDNN_FMA_MATH
                && choice.workspace <= self.workspace_limit
                && let Some(required) =
                    conv.try_configure_algo(cudnn, choice.algorithm as i32, choice.math as i32)
                && (required as u64) == choice.workspace
            {
                self.ensure_workspace(required)?;
                if conv.forward_status(
                    cudnn,
                    input,
                    weight_ptr,
                    self.scratch.as_ptr(),
                    required,
                    out,
                )? == CUDNN_STATUS_SUCCESS
                {
                    self.workspace_bytes = self.workspace_bytes.max(required);
                    restored = true;
                }
            }

            if !restored {
                self.plan_cache.record_tuning();
                conv.set_math_type(CUDNN_TENSOR_OP_MATH)?;
                let results = conv.heuristic_algorithms(cudnn)?;
                let mut best = BAD_TIMING;
                let mut chosen: Option<(i32, i32, usize)> = None;
                for cand in &results {
                    if cand.status != CUDNN_STATUS_SUCCESS
                        || (cand.memory as u64) > self.workspace_limit
                    {
                        continue;
                    }
                    if !self.tune_plans {
                        chosen = Some((cand.algo, cand.math_type, cand.memory));
                        best = 0.0;
                        break;
                    }
                    conv.set_math_type(cand.math_type)?;
                    conv.algorithm = cand.algo;
                    conv.workspace = cand.memory;
                    self.ensure_workspace(cand.memory)?;
                    let scratch_ptr = self.scratch.as_ptr();
                    let elapsed = self.measure_candidate(stream, || {
                        let st = conv.forward_status(
                            cudnn,
                            input,
                            weight_ptr,
                            scratch_ptr,
                            cand.memory,
                            out,
                        )?;
                        Ok(st == CUDNN_STATUS_SUCCESS)
                    })?;
                    if elapsed < best {
                        best = elapsed;
                        chosen = Some((cand.algo, cand.math_type, cand.memory));
                    }
                }
                let Some((algo, math, ws)) = chosen else {
                    return Err(InferError::InvalidArgument(
                        "No cuDNN convolution algorithm for GateRV2".into(),
                    ));
                };
                if best >= BAD_TIMING {
                    return Err(InferError::InvalidArgument(
                        "No cuDNN convolution algorithm for GateRV2".into(),
                    ));
                }
                conv.set_math_type(math)?;
                conv.algorithm = algo;
                conv.workspace = ws;
                self.ensure_workspace(ws)?;
                self.workspace_bytes = self.workspace_bytes.max(ws);
                self.plan_cache.convolutions.insert(
                    key,
                    ConvChoice {
                        algorithm: algo as u32,
                        math: math as u32,
                        workspace: ws as u64,
                    },
                );
                if self.tune_plans {
                    self.timed_plans += 1;
                }
            }
            self.convolutions.insert(key, conv);
        }

        self.convolutions[&key].forward(
            cudnn,
            input,
            weight_ptr,
            self.scratch.as_ptr(),
            self.convolutions[&key].workspace,
            out,
        )?;
        Ok(())
    }

    fn pixel_norm(&self, stream: CUstream, args: &PixelNorm) -> Result<()> {
        let PixelNorm {
            mode,
            mut out_x,
            mut out_norm,
            mut a,
            mut b,
            mut vec,
            scale_idx,
            offset_idx,
            channels,
            pixels,
            width,
        } = *args;

        let vectors = channels / 8;
        let mut lanes = 1i32;
        while vectors > 4 * lanes {
            lanes *= 2;
        }
        if channels % 8 != 0 || vectors % lanes != 0 || lanes > 32 {
            return Err(InferError::InvalidArgument(format!(
                "GateRV2 cannot normalize {channels} channels"
            )));
        }
        let mut total = self.prepared.n * pixels;
        let mut scale_ptr = if out_norm != 0 {
            self.param(scale_idx)?
        } else {
            0
        };
        let mut offset_ptr = if out_norm != 0 {
            self.param(offset_idx)?
        } else {
            0
        };
        let mut ch = channels;
        let mut l_arg = lanes;
        let mut px = pixels;
        let mut w_arg = width;
        let mut inv_sqrt = (1.0f64 / (f64::from(channels).sqrt())) as f32;
        let grid_x =
            (u64::from(total as u32) * u64::from(lanes as u32)).div_ceil(THREADS as u64) as u32;
        self.launch3(
            stream,
            mode,
            (grid_x, 1, 1),
            THREADS as u32,
            &mut [
                (&mut out_x as *mut u64).cast(),
                (&mut out_norm as *mut u64).cast(),
                (&mut a as *mut u64).cast(),
                (&mut b as *mut u64).cast(),
                (&mut vec as *mut u64).cast(),
                (&mut scale_ptr as *mut u64).cast(),
                (&mut offset_ptr as *mut u64).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut l_arg as *mut i32).cast(),
                (&mut px as *mut i32).cast(),
                (&mut w_arg as *mut i32).cast(),
                (&mut inv_sqrt as *mut f32).cast(),
                (&mut total as *mut i32).cast(),
            ],
        )
    }

    fn first_norm(level: &Level) -> NextNorm {
        match level.blocks.first() {
            Some(m) => NextNorm {
                scale: m.norm_scale,
                offset: m.norm_offset,
                present: true,
            },
            None => NextNorm::default(),
        }
    }

    fn meta(&mut self, stream: CUstream, m: Meta, io: BlockIo, next: NextNorm) -> Result<()> {
        let BlockIo { x, expanded, h, w } = io;

        let n = self.prepared.n;
        let dim = m.dim as i32;
        let pixels = h * w;
        let rows = n * pixels;
        let hidden = 3 * dim / 2;
        let full_tile = dim == 32 && h == 128 && w == 128;

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 2 * dim,
                rows,
                weight_idx: m.expand_w,
                bias_idx: m.expand_b,
                fp32_output: false,
            },
        )?;

        let grid = Self::gate_grid(dim, h, w, n);
        let mut tiles = (grid.0 * grid.1) as i32;
        {
            let mut g_ptr = self.gated;
            let mut lp_ptr = self.local_part.as_ptr();
            let mut ex_ptr = expanded;
            let mut lw = self.param(m.local_w)?;
            let mut lb = self.param(m.local_b)?;
            let mut dim_arg = dim;
            let mut h_arg = h;
            let mut w_arg = w;
            self.launch3(
                stream,
                if full_tile {
                    KernelFn::LocalGate32
                } else {
                    KernelFn::LocalGate
                },
                grid,
                THREADS as u32,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut lp_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut lw as *mut u64).cast(),
                    (&mut lb as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }
        {
            let mut mul_ptr = self.multiplier.as_ptr();
            let mut lp_ptr = self.local_part.as_ptr();
            let mut sw = self.param(m.sca_w)?;
            let mut sb = self.param(m.sca_b)?;
            let mut g0 = self.param(m.gamma0)?;
            let mut dim_arg = dim;
            let mut px_arg = pixels;
            self.launch3(
                stream,
                KernelFn::PoolProject,
                (n as u32, ((dim + 7) / 8) as u32, 1),
                THREADS as u32,
                &mut [
                    (&mut mul_ptr as *mut u64).cast(),
                    (&mut lp_ptr as *mut u64).cast(),
                    (&mut sw as *mut u64).cast(),
                    (&mut sb as *mut u64).cast(),
                    (&mut g0 as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut tiles as *mut i32).cast(),
                    (&mut px_arg as *mut i32).cast(),
                ],
            )?;
        }
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: if full_tile {
                    KernelFn::NormScaled32
                } else {
                    KernelFn::NormScaled
                },
                out_x: x,
                out_norm: self.norm,
                a: self.gated,
                b: x,
                vec: self.multiplier.as_ptr(),
                scale_idx: m.glob_scale,
                offset_idx: m.glob_offset,
                channels: dim,
                pixels,
                width: w,
            },
        )?;

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 2 * hidden,
                rows,
                weight_idx: m.fc1_w,
                bias_idx: m.fc1_b,
                fp32_output: false,
            },
        )?;

        let gate_vectors = rows * (hidden / 8);
        let mut g_ptr = self.gated;
        let mut ex_ptr = expanded;
        let mut sq_w = self.param(m.square_w)?;
        let mut sq_b = self.param(m.square_b)?;
        let mut rw_w = self.param(m.row_w)?;
        let mut rw_b = self.param(m.row_b)?;
        let mut cl_w = self.param(m.column_w)?;
        let mut cl_b = self.param(m.column_b)?;
        if full_tile {
            self.elementwise(
                stream,
                KernelFn::InceptionGate32,
                gate_vectors,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                ],
            )?;
        } else if dim % 64 == 0 {
            let branch_vectors = u64::from(rows as u32) * u64::from((dim / 64) as u32);
            let mut direct = (9 * branch_vectors).div_ceil(THREADS as u64) as u32;
            let mut branch = branch_vectors.div_ceil(THREADS as u64) as u32;
            let mut dim_arg = dim;
            let mut h_arg = h;
            let mut w_arg = w;
            let mut rows_arg = rows;
            self.launch3(
                stream,
                KernelFn::InceptionAligned,
                (direct + 3 * branch, 1, 1),
                THREADS as u32,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                    (&mut rows_arg as *mut i32).cast(),
                    (&mut direct as *mut u32).cast(),
                    (&mut branch as *mut u32).cast(),
                ],
            )?;
        } else {
            let mut dim_arg = dim;
            let mut h_arg = h;
            let mut w_arg = w;
            self.elementwise(
                stream,
                KernelFn::InceptionGate,
                gate_vectors,
                &mut [
                    (&mut g_ptr as *mut u64).cast(),
                    (&mut ex_ptr as *mut u64).cast(),
                    (&mut sq_w as *mut u64).cast(),
                    (&mut sq_b as *mut u64).cast(),
                    (&mut rw_w as *mut u64).cast(),
                    (&mut rw_b as *mut u64).cast(),
                    (&mut cl_w as *mut u64).cast(),
                    (&mut cl_b as *mut u64).cast(),
                    (&mut dim_arg as *mut i32).cast(),
                    (&mut h_arg as *mut i32).cast(),
                    (&mut w_arg as *mut i32).cast(),
                ],
            )?;
        }

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.gated,
                input_stride: hidden,
                cin: hidden,
                cout: dim,
                rows,
                weight_idx: m.fc2_w,
                bias_idx: m.fc2_b,
                fp32_output: false,
            },
        )?;
        let finish = if full_tile {
            if next.present {
                KernelFn::NormMish32
            } else {
                KernelFn::Mish32
            }
        } else {
            KernelFn::NormMish
        };
        let gamma1 = self.param(m.gamma1)?;
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: finish,
                out_x: x,
                out_norm: if next.present { self.norm } else { 0 },
                a: expanded,
                b: x,
                vec: gamma1,
                scale_idx: next.scale,
                offset_idx: next.offset,
                channels: dim,
                pixels,
                width: w,
            },
        )
    }

    fn latent(&mut self, stream: CUstream, block: Latent, next: NextNorm) -> Result<()> {
        let expanded = self.projected[self.arch.levels as usize];
        let n = self.prepared.n;
        let dim = self.arch.latent_dim() as i32;
        let keys = self.arch.keys() as i32;
        let t = self.tokens();
        let rows = n * t;
        let hidden = 3 * dim / 2;
        let stride = 2 * keys + dim;

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.norm,
                input_stride: dim,
                cin: dim,
                cout: 2 * hidden,
                rows,
                weight_idx: block.fc1_w,
                bias_idx: block.fc1_b,
                fp32_output: false,
            },
        )?;
        self.gemm(
            stream,
            &Projection {
                out: self.qkv,
                input: expanded + ((2 * hidden - dim) as u64) * 2,
                input_stride: 2 * hidden,
                cin: dim,
                cout: stride,
                rows,
                weight_idx: block.qkv_w,
                bias_idx: block.qkv_b,
                fp32_output: true,
            },
        )?;

        let parts = self.chunks();
        let slices = ((dim + 63) / 64) as u32;
        if parts == 1 {
            let mut qkv = self.qkv;
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut t_arg = t;
            let mut eps = self.arch.eps;
            let mut final_sums = 1i32;
            self.launch3(
                stream,
                KernelFn::AttentionPrepare,
                (1, n as u32, slices),
                THREADS as u32,
                &mut [
                    (&mut qkv as *mut u64).cast(),
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut t_arg as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut final_sums as *mut i32).cast(),
                ],
            )?;
        } else {
            {
                let mut qkv = self.qkv;
                let mut kp = self.key_part;
                let mut vp = self.value_part;
                let mut mp = self.matrix_part;
                let mut k_arg = keys;
                let mut v_arg = dim;
                let mut t_arg = t;
                let mut eps = self.arch.eps;
                let mut final_sums = 0i32;
                self.launch3(
                    stream,
                    KernelFn::AttentionPrepare,
                    (parts as u32, n as u32, slices),
                    THREADS as u32,
                    &mut [
                        (&mut qkv as *mut u64).cast(),
                        (&mut kp as *mut u64).cast(),
                        (&mut vp as *mut u64).cast(),
                        (&mut mp as *mut u64).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut v_arg as *mut i32).cast(),
                        (&mut t_arg as *mut i32).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut final_sums as *mut i32).cast(),
                    ],
                )?;
            }
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut kp = self.key_part;
            let mut vp = self.value_part;
            let mut mp = self.matrix_part;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut c_arg = parts;
            let mut eps = self.arch.eps;
            self.launch3(
                stream,
                KernelFn::AttentionReduce,
                (n as u32, 1, 1),
                THREADS as u32,
                &mut [
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut kp as *mut u64).cast(),
                    (&mut vp as *mut u64).cast(),
                    (&mut mp as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut c_arg as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                ],
            )?;
        }

        {
            let mut g = self.gated;
            let mut ex = expanded;
            let mut qkv = self.qkv;
            let mut ks = self.key_sum;
            let mut vs = self.value_sum;
            let mut mat = self.matrix;
            let mut k_arg = keys;
            let mut v_arg = dim;
            let mut t_arg = t;
            self.elementwise(
                stream,
                KernelFn::AttentionGate,
                rows * (hidden / 8),
                &mut [
                    (&mut g as *mut u64).cast(),
                    (&mut ex as *mut u64).cast(),
                    (&mut qkv as *mut u64).cast(),
                    (&mut ks as *mut u64).cast(),
                    (&mut vs as *mut u64).cast(),
                    (&mut mat as *mut u64).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut v_arg as *mut i32).cast(),
                    (&mut t_arg as *mut i32).cast(),
                ],
            )?;
        }

        self.gemm(
            stream,
            &Projection {
                out: expanded,
                input: self.gated,
                input_stride: hidden,
                cin: hidden,
                cout: dim,
                rows,
                weight_idx: block.fc2_w,
                bias_idx: block.fc2_b,
                fp32_output: false,
            },
        )?;
        self.pixel_norm(
            stream,
            &PixelNorm {
                mode: KernelFn::NormMish,
                out_x: self.latent_x,
                out_norm: if next.present { self.norm } else { 0 },
                a: expanded,
                b: 0,
                vec: 0,
                scale_idx: next.scale,
                offset_idx: next.offset,
                channels: dim,
                pixels: t,
                width: 1,
            },
        )
    }

    fn run_blocks(
        &mut self,
        stream: CUstream,
        blocks: &[Meta],
        io: BlockIo,
        after: NextNorm,
    ) -> Result<()> {
        let BlockIo { x, expanded, h, w } = io;

        for i in 0..blocks.len() {
            let next = if i + 1 < blocks.len() {
                NextNorm {
                    scale: blocks[i + 1].norm_scale,
                    offset: blocks[i + 1].norm_offset,
                    present: true,
                }
            } else {
                after
            };
            self.meta(stream, blocks[i], BlockIo { x, expanded, h, w }, next)?;
        }
        Ok(())
    }

    fn forward(&mut self, stream: CUstream) -> Result<()> {
        let n = self.prepared.n;
        let height = self.prepared.h;
        let width = self.prepared.w;
        let mut h0 = self.request.h;
        let mut w0 = self.request.w;
        let mut ph = height;
        let mut pw = width;
        let mut base = self.arch.base as i32;
        let level0 = Self::first_norm(&self.network.encoder[0]);

        {
            let mut s0 = self.skips[0];
            let mut n_ptr = if level0.present { self.norm } else { 0 };
            let mut in_ptr = self.input_rgb;
            let mut iw = self.param(self.network.in_w)?;
            let mut ib = self.param(self.network.in_b)?;
            let mut l0s = if level0.present {
                self.param(level0.scale)?
            } else {
                0
            };
            let mut l0o = if level0.present {
                self.param(level0.offset)?
            } else {
                0
            };
            let mut inv_sqrt = (1.0f64 / f64::from(base).sqrt()) as f32;
            self.elementwise(
                stream,
                if self.fp16 {
                    KernelFn::InputF16
                } else {
                    KernelFn::InputF32
                },
                n * height * width,
                &mut [
                    (&mut s0 as *mut u64).cast(),
                    (&mut n_ptr as *mut u64).cast(),
                    (&mut in_ptr as *mut u64).cast(),
                    (&mut iw as *mut u64).cast(),
                    (&mut ib as *mut u64).cast(),
                    (&mut l0s as *mut u64).cast(),
                    (&mut l0o as *mut u64).cast(),
                    (&mut base as *mut i32).cast(),
                    (&mut h0 as *mut i32).cast(),
                    (&mut w0 as *mut i32).cast(),
                    (&mut ph as *mut i32).cast(),
                    (&mut pw as *mut i32).cast(),
                    (&mut inv_sqrt as *mut f32).cast(),
                ],
            )?;
        }

        let levels = self.arch.levels as usize;
        for level in 0..levels {
            let item = self.network.encoder[level].clone();
            let h = height >> level;
            let w = width >> level;
            let dim = item.dim as i32;
            self.run_blocks(
                stream,
                &item.blocks,
                BlockIo {
                    x: self.skips[level],
                    expanded: self.projected[level],
                    h,
                    w,
                },
                NextNorm::default(),
            )?;
            self.conv3x3(
                stream,
                self.downsampled[level],
                self.skips[level],
                ConvDims {
                    h,
                    w,
                    cin: dim as usize,
                    cout: (dim / 2) as usize,
                },
                item.scale_w,
            )?;
            let deepest = level + 1 == levels;
            let next = if deepest {
                NextNorm {
                    scale: self.network.latent[0].scale,
                    offset: self.network.latent[0].offset,
                    present: true,
                }
            } else {
                Self::first_norm(&self.network.encoder[level + 1])
            };
            self.pixel_norm(
                stream,
                &PixelNorm {
                    mode: KernelFn::NormUnshuffle,
                    out_x: if deepest {
                        self.latent_x
                    } else {
                        self.skips[level + 1]
                    },
                    out_norm: if next.present { self.norm } else { 0 },
                    a: self.downsampled[level],
                    b: 0,
                    vec: 0,
                    scale_idx: next.scale,
                    offset_idx: next.offset,
                    channels: 2 * dim,
                    pixels: (h / 2) * (w / 2),
                    width: w / 2,
                },
            )?;
        }

        let num_latent = self.network.latent.len();
        for i in 0..num_latent {
            let block = self.network.latent[i];
            let next = if i + 1 < num_latent {
                NextNorm {
                    scale: self.network.latent[i + 1].scale,
                    offset: self.network.latent[i + 1].offset,
                    present: true,
                }
            } else {
                NextNorm::default()
            };
            self.latent(stream, block, next)?;
        }

        let low_h = height >> levels;
        let low_w = width >> levels;
        for i in 0..levels {
            let level = levels - 1 - i;
            let item = self.network.decoder[i].clone();
            let half = item.dim as i32;
            let dim = 2 * half;
            let h = low_h << i;
            let w = low_w << i;
            let source = if i > 0 {
                self.skips[level + 1]
            } else {
                self.latent_x
            };
            let skip = self.skips[level];
            let up = self.upsampled[level];
            let concat = self.projected[level];
            self.conv3x3(
                stream,
                up,
                source,
                ConvDims {
                    h,
                    w,
                    cin: dim as usize,
                    cout: (2 * dim) as usize,
                },
                item.scale_w,
            )?;
            let pixels = 4 * h * w;
            {
                let mut c_ptr = concat;
                let mut u_ptr = up;
                let mut s_ptr = skip;
                let mut half_arg = half;
                let mut h2 = 2 * h;
                let mut w2 = 2 * w;
                self.elementwise(
                    stream,
                    KernelFn::ShuffleConcat,
                    n * pixels * (dim / 8),
                    &mut [
                        (&mut c_ptr as *mut u64).cast(),
                        (&mut u_ptr as *mut u64).cast(),
                        (&mut s_ptr as *mut u64).cast(),
                        (&mut half_arg as *mut i32).cast(),
                        (&mut h2 as *mut i32).cast(),
                        (&mut w2 as *mut i32).cast(),
                    ],
                )?;
            }
            self.gemm(
                stream,
                &Projection {
                    out: skip,
                    input: concat,
                    input_stride: dim,
                    cin: dim,
                    cout: half,
                    rows: n * pixels,
                    weight_idx: item.shor_w,
                    bias_idx: item.shor_b,
                    fp32_output: false,
                },
            )?;
            let first = Self::first_norm(&item);
            if first.present {
                self.pixel_norm(
                    stream,
                    &PixelNorm {
                        mode: KernelFn::NormCopy,
                        out_x: 0,
                        out_norm: self.norm,
                        a: skip,
                        b: 0,
                        vec: 0,
                        scale_idx: first.scale,
                        offset_idx: first.offset,
                        channels: half,
                        pixels,
                        width: 2 * w,
                    },
                )?;
            }
            self.run_blocks(
                stream,
                &item.blocks,
                BlockIo {
                    x: skip,
                    expanded: concat,
                    h: 2 * h,
                    w: 2 * w,
                },
                NextNorm::default(),
            )?;
        }

        let mut out_ptr = self.output_rgb;
        let mut s0 = self.skips[0];
        let mut ow = self.param(self.network.out_w)?;
        let mut ob = self.param(self.network.out_b)?;
        let mut in_ptr = self.input_rgb;
        self.elementwise(
            stream,
            if self.fp16 {
                KernelFn::OutputF16
            } else {
                KernelFn::OutputF32
            },
            n * h0 * w0,
            &mut [
                (&mut out_ptr as *mut u64).cast(),
                (&mut s0 as *mut u64).cast(),
                (&mut ow as *mut u64).cast(),
                (&mut ob as *mut u64).cast(),
                (&mut in_ptr as *mut u64).cast(),
                (&mut base as *mut i32).cast(),
                (&mut h0 as *mut i32).cast(),
                (&mut w0 as *mut i32).cast(),
                (&mut ph as *mut i32).cast(),
                (&mut pw as *mut i32).cast(),
            ],
        )
    }

    fn enqueue_shape(
        &mut self,
        shape: GaterShape,
        input: CUdeviceptr,
        output: CUdeviceptr,
        stream: CUstream,
    ) -> Result<()> {
        if let Some(exec) = &self.executable
            && shape == self.request
        {
            if input == self.stage_in.as_ptr() && output == self.stage_out.as_ptr() {
                exec.launch(stream)?;
                return Ok(());
            }
            let bytes = self.io_bytes_for(shape) as usize;
            memcpy_d_to_d_async(self.stage_in.as_ptr(), input, bytes, stream)?;
            exec.launch(stream)?;
            memcpy_d_to_d_async(output, self.stage_out.as_ptr(), bytes, stream)?;
            return Ok(());
        }
        self.request = shape;
        self.input_rgb = input;
        self.output_rgb = output;
        self.bind_stream(stream)?;
        self.forward(stream)
    }

    fn ensure_staging(&mut self) -> Result<()> {
        if self.stage_in.as_ptr() != 0 && self.stage_out.as_ptr() != 0 {
            return Ok(());
        }
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        let bytes = self.io_bytes as usize;
        let needed = (if self.stage_out.as_ptr() == 0 {
            bytes
        } else {
            0
        }) + (if self.stage_in.as_ptr() == 0 {
            bytes
        } else {
            0
        });
        require_device_memory(needed, "GateRV2 staging buffers", dev)?;
        if self.stage_out.as_ptr() == 0 {
            self.stage_out = DeviceBuffer::alloc(ctx, dev, bytes, "GateRV2 staging output")?;
        }
        if self.stage_in.as_ptr() == 0 {
            self.stage_in = DeviceBuffer::alloc(ctx, dev, bytes, "GateRV2 staging input")?;
        }
        Ok(())
    }
}

impl Drop for Gaterv2Session {
    fn drop(&mut self) {
        if self.shared.primary.scope().is_ok() {
            if self.pending {
                let _ = self.completed.synchronize();
            }
            let _ = self.stream.synchronize();
            self.release_shape();
        }
    }
}

impl KernelSession for Gaterv2Session {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "gaterv2",
            scale: 1,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: self.arch.alignment as i32,
            minimum: (self.arch.alignment / 2 + 1) as i32,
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

    fn describe(&self, shape: Shape) -> Result<IoDesc> {
        let concrete = self.checked(shape)?;
        let p = self.padded(concrete);
        self.total_elements(p)?;
        let mut io = self.tensors();
        io.input.shape = shape;
        io.output.shape = shape;
        let bytes = self.io_bytes_for(concrete);
        io.input.bytes = bytes;
        io.output.bytes = bytes;
        Ok(io)
    }

    fn estimate_memory(&self, shape: Shape) -> Result<MemoryInfo> {
        let concrete = self.checked(shape)?;
        let p = self.padded(concrete);
        self.total_elements(p)?;
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        Ok(MemoryInfo {
            buffer_bytes: [
                (self.weight32_bytes + self.weight16_bytes) as u64,
                self.arena_bytes_for(p).max(256)
                    + self.local_part_bytes_for(p).max(256)
                    + self.multiplier_bytes_for(p).max(256),
                if self.prepared == p {
                    self.workspace_bytes as u64
                } else {
                    self.workspace_limit
                },
                self.io_bytes_for(concrete) * 2,
            ],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, shape: Shape) -> Result<()> {
        let concrete = self.checked(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_exact(concrete)
    }

    fn run_host(&mut self, shape: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let concrete = self.checked(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_exact(concrete)?;
        self.wait()?;
        self.ensure_staging()?;
        let bytes = self.io_bytes_for(concrete) as usize;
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
            self.enqueue_shape(concrete, st_in, st_out, stream)?;
            umzi_cuda::check_cuda(
                unsafe {
                    (api.cu_memcpy_d_to_h_async)(output.as_mut_ptr().cast(), st_out, bytes, stream)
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
        shape: Shape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        let concrete = self.checked(shape)?;
        let _scope = self.shared.primary.scope()?;
        self.prepare_exact(concrete)?;
        let target = stream;
        let api = CudaRuntime::driver()?;
        let res = (|| -> Result<()> {
            if self.pending {
                umzi_cuda::check_cuda(
                    unsafe { (api.cu_stream_wait_event)(target, self.completed.raw(), 0) },
                    "cuStreamWaitEvent",
                )?;
            }
            self.enqueue_shape(concrete, input, output, target)?;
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
            buffer_bytes: [(self.weight32_bytes + self.weight16_bytes) as u64, 0, 0, 0],
            startup_device_used_bytes: [0; 4],
            model_load_ms: 0.0,
            shape_setup_ms: [0.0; 4],
        };
        if self.prepared.n > 0 {
            info.prepared_input = Some(Shape::nchw(
                self.prepared.n as u32,
                3,
                self.prepared.h as u32,
                self.prepared.w as u32,
            ));
            info.buffer_bytes[1] = self.activation_bytes as u64;
            info.buffer_bytes[2] = self.workspace_bytes as u64;
            info.buffer_bytes[3] = if self.stage_in.as_ptr() != 0 {
                2 * self.io_bytes
            } else {
                0
            };
            info.startup_device_used_bytes = self.startup_used;
            info.shape_setup_ms = self.setup_ms;
        }
        info
    }

    fn cache_message(&self) -> &str {
        &self.plan_cache.diagnostic
    }

    fn kernel_message(&self) -> String {
        let base = if self.fp16 {
            "GateRV2 FP16 with FP32 attention"
        } else {
            "GateRV2 mixed precision with FP32 attention"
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
            ("fp32_weight_bytes", self.weight32_bytes as i64),
            ("fp16_weight_bytes", self.weight16_bytes as i64),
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
        let blas_owned = CublasLtHandleGuard::create().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let completed = CudaEvent::new(ctx, true).ok()?;
        let timing = [
            CudaEvent::new(ctx, false).ok()?,
            CudaEvent::new(ctx, false).ok()?,
        ];
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            weights: self.weights,
            half_weights: self.half_weights,
            cudnn_owned: Some(cudnn_owned),
            blas_owned: Some(blas_owned),
            stream,
            completed,
            timing,
            arch: self.arch,
            network: self.network.clone(),
            offsets32: self.offsets32.clone(),
            offsets16: self.offsets16.clone(),
            weight32_bytes: self.weight32_bytes,
            weight16_bytes: self.weight16_bytes,
            tune_plans: self.tune_plans,
            workspace_limit: self.workspace_limit,
            use_graph: self.use_graph,
            fp16: self.fp16,
            pending: false,
            prepared: GaterShape::default(),
            request: GaterShape::default(),
            convolutions: BTreeMap::new(),
            gemms: BTreeMap::new(),
            arena: DeviceBuffer::empty(ctx),
            local_part: DeviceBuffer::empty(ctx),
            multiplier: DeviceBuffer::empty(ctx),
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            scratch: DeviceBuffer::empty(ctx),
            norm: 0,
            gated: 0,
            skips: [0; MAX_LEVELS],
            downsampled: [0; MAX_LEVELS],
            upsampled: [0; MAX_LEVELS],
            projected: [0; MAX_LEVELS + 1],
            latent_x: 0,
            qkv: 0,
            key_sum: 0,
            value_sum: 0,
            matrix: 0,
            key_part: 0,
            value_part: 0,
            matrix_part: 0,
            executable: None,
            input_rgb: 0,
            output_rgb: 0,
            activation_bytes: 0,
            workspace_bytes: 0,
            peak_workspace_bytes: 0,
            io_bytes: 0,
            setup_ms: [0.0; 4],
            startup_used: [0; 4],
            timed_plans: 0,
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::GateRV2.id(), PLAN_SCHEMA, false),
            warnings: self.warnings.clone(),
        }))
    }
}

/// One cuBLASLt projection: operands, extents, and parameter-table indices.
#[derive(Clone, Copy)]
struct Projection {
    out: CUdeviceptr,
    input: CUdeviceptr,
    input_stride: i32,
    cin: i32,
    cout: i32,
    rows: i32,
    weight_idx: usize,
    bias_idx: usize,
    /// Writes FP32 output with an FP32 bias instead of FP16.
    fp32_output: bool,
}

/// Operands and extents of one fused per-pixel normalization launch.
#[derive(Clone, Copy)]
struct PixelNorm {
    mode: KernelFn,
    out_x: CUdeviceptr,
    out_norm: CUdeviceptr,
    a: CUdeviceptr,
    b: CUdeviceptr,
    vec: CUdeviceptr,
    scale_idx: usize,
    offset_idx: usize,
    channels: i32,
    pixels: i32,
    width: i32,
}

/// Activation buffers and plane size that a run of MetaFormer blocks updates.
#[derive(Clone, Copy)]
struct BlockIo {
    x: CUdeviceptr,
    expanded: CUdeviceptr,
    h: i32,
    w: i32,
}

/// FP32 and FP16 parameter buffers with each parameter's byte offset in them.
struct UploadedWeights {
    weights32: DeviceBuffer,
    weights16: DeviceBuffer,
    offsets32: Vec<u64>,
    offsets16: Vec<u64>,
    weight32_bytes: usize,
    weight16_bytes: usize,
}
