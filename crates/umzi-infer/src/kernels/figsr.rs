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
use umzi_cuda::sys::cufft::{CUFFT_C2R, CUFFT_R2C};
use umzi_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaEvent, CudaGraphExec, CudaModule, CudaPlanCache,
    CudaRuntime, CudaStream, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, CudnnDescriptor,
    CudnnHandleGuard, CufftPlan, DeviceBuffer, JsonPlanChoice, PlanCacheStatus, PlanShape,
    PrimaryContext, bind_conv_variant, check_cudnn, device_used_bytes, device_vram_info,
    drain_failure, estimate_many_2d, finalize_cudnn_plan_json, float_to_half,
    hash_plan_environment, launch_kernel, memcpy_d_to_d_async, memset_d8_async,
    require_device_memory, run_cudnn_backend_plan, time_cudnn_backend_plan,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const SCALE: i32 = 2;
const BORDER: i32 = 4;
const FEATURES: i32 = 32;
const HIDDEN: i32 = 80;
const FOURIER: i32 = 8;
const GROUP_BLOCKS: usize = 12;
const COMPACT_EXPANSION: usize = 7 * (FOURIER as usize);
const PLAN_SCHEMA: u32 = 1;
const SAVED_PLAN_MARKER: u32 = 0x4647;
const CONFIGURATION: [u32; 11] = [
    3,
    3,
    SCALE as u32,
    BORDER as u32,
    2,
    FEATURES as u32,
    GROUP_BLOCKS as u32,
    HIDDEN as u32,
    FOURIER as u32,
    13,
    17,
];

#[derive(Clone, Copy)]
enum Buffer {
    State = 0,
    Normalized = 1,
    Stem = 2,
    Middle = 3,
    Expanded = 4,
    Values = 5,
    Fourier = 6,
    Complex = 7,
    Spectral = 8,
    SpectralWork = 9,
}

#[derive(Clone, Copy)]
enum KernelFn {
    Pack = 0,
    Bias = 1,
    Rms = 2,
    ResidualNorm = 3,
    Copy = 4,
    Extract = 5,
    SplitSpatial = 6,
    GateSpatial = 7,
    Spectrum = 8,
    Gelu = 9,
    Inverse = 10,
    GateIdentity = 11,
    Shuffle = 12,
    RmsNchw = 13,
    ResidualNormNchw = 14,
    ExtractNchw = 15,
    SplitSpatialNchw = 16,
    GateSpatialNchw = 17,
    InverseNchw = 18,
    GateIdentityNchw = 19,
    ExtractHalf = 20,
    RowConvGate = 21,
    ExpandGateHalf = 22,
}

const KERNEL_NAMES: [&str; 23] = [
    "pack_rgb",
    "bias_residual",
    "rms_norm",
    "residual_norm",
    "copy_channels",
    "extract_fourier",
    "split_spatial",
    "gate_spatial",
    "spectrum_norm",
    "spectrum_gelu",
    "inverse_norm",
    "gate_identity",
    "shuffle_rgb",
    "rms_norm_nchw",
    "residual_norm_nchw",
    "extract_fourier_nchw",
    "split_spatial_nchw",
    "gate_spatial_nchw",
    "inverse_norm_nchw",
    "gate_identity_nchw",
    "extract_fourier_half",
    "row_conv_gate",
    "expand_gate_half",
];

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct FigsrShape {
    n: i32,
    h: i32,
    w: i32,
}

impl FigsrShape {
    const fn area(self) -> i32 {
        self.h * self.w
    }

    const fn pixels(self) -> usize {
        (self.n as usize) * (self.area() as usize)
    }

    const fn nchw(self) -> Shape {
        Shape::nchw(self.n as u32, 3, self.h as u32, self.w as u32)
    }

    const fn padded(self) -> Self {
        Self {
            n: self.n,
            h: self.h + 2 * BORDER + (self.h % 2),
            w: self.w + 2 * BORDER + (self.w % 2),
        }
    }
}

fn checked_shape(shape: Shape) -> Result<FigsrShape> {
    let d = shape.dimensions;
    let n = u64::from(d[0]);
    let h = u64::from(d[2]);
    let w = u64::from(d[3]);
    let max_pixels = (i32::MAX / (2 * HIDDEN)) as u64;
    if shape.rank != 4
        || n == 0
        || d[1] != 3
        || h < 6
        || w < 6
        || h > (i32::MAX - 9) as u64
        || w > (i32::MAX - 9) as u64
        || (h + 8 + (h % 2)) * (w + 8 + (w % 2)) > max_pixels / n
    {
        return Err(InferError::InvalidArgument(
            "FiGSR expects a supported NCHW RGB shape with height and width at least 6".into(),
        ));
    }
    Ok(FigsrShape {
        n: n as i32,
        h: h as i32,
        w: w as i32,
    })
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Filter {
    cin: i32,
    cout: i32,
    kh: i32,
    kw: i32,
    groups: i32,
    weight: usize,
    bias: usize,
}

impl Filter {
    const fn new(cin: i32, cout: i32, kh: i32, kw: i32, groups: i32) -> Self {
        Self {
            cin,
            cout,
            kh,
            kw,
            groups,
            weight: 0,
            bias: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Block {
    norm: usize,
    spectral_norm: usize,
    inverse_norm: usize,
    expand: Filter,
    fpe: Filter,
    fdc: Filter,
    square: Filter,
    row: Filter,
    column: Filter,
    project: Filter,
}

impl Default for Block {
    fn default() -> Self {
        Self {
            norm: 0,
            spectral_norm: 0,
            inverse_norm: 0,
            expand: Filter::new(FEATURES, 2 * HIDDEN, 3, 3, 1),
            fpe: Filter::new(2 * FOURIER, 2 * FOURIER, 3, 3, 2 * FOURIER),
            fdc: Filter::new(2 * FOURIER, 2 * FOURIER, 1, 1, 1),
            square: Filter::new(FOURIER, FOURIER, 13, 13, 1),
            row: Filter::new(FOURIER, FOURIER, 1, 17, 1),
            column: Filter::new(FOURIER, FOURIER, 17, 1, 1),
            project: Filter::new(HIDDEN, FEATURES, 3, 3, 1),
        }
    }
}

#[derive(Clone, Copy)]
struct Parameter {
    offset: usize,
    count: usize,
    is_filter: bool,
}

#[derive(Clone)]
struct Network {
    parameters: Vec<Parameter>,
    bytes: usize,
    rgb: usize,
    head: Filter,
    end: Filter,
    combine: Filter,
    tail: Filter,
    blocks: Vec<Block>,
}

impl Network {
    fn pack_count(
        bytes: &mut usize,
        parameters: &mut Vec<Parameter>,
        filter_bytes: usize,
        count: usize,
        is_filter: bool,
    ) -> usize {
        let offset = (*bytes + 255) & !255;
        *bytes = offset + count * if is_filter { filter_bytes } else { 4 };
        parameters.push(Parameter {
            offset,
            count,
            is_filter,
        });
        offset
    }

    fn pack_filter(
        bytes: &mut usize,
        parameters: &mut Vec<Parameter>,
        filter_bytes: usize,
        f: &mut Filter,
    ) {
        let elems =
            (f.cout as usize) * ((f.cin / f.groups) as usize) * (f.kh as usize) * (f.kw as usize);
        f.weight = Self::pack_count(bytes, parameters, filter_bytes, elems, true);
        f.bias = Self::pack_count(bytes, parameters, filter_bytes, f.cout as usize, false);
    }

    fn new(filter_bytes: usize) -> Self {
        let mut bytes = 0usize;
        let mut parameters = Vec::new();
        let rgb = Self::pack_count(&mut bytes, &mut parameters, filter_bytes, 6, false);
        let mut head = Filter::new(8, FEATURES, 3, 3, 1);
        Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut head);
        let mut blocks = vec![Block::default(); 2 * GROUP_BLOCKS];
        for b in &mut blocks {
            b.norm = Self::pack_count(
                &mut bytes,
                &mut parameters,
                filter_bytes,
                (2 * FEATURES + 2) as usize,
                false,
            );
            b.spectral_norm = Self::pack_count(
                &mut bytes,
                &mut parameters,
                filter_bytes,
                (2 * 2 * FOURIER + 2) as usize,
                false,
            );
            b.inverse_norm = Self::pack_count(
                &mut bytes,
                &mut parameters,
                filter_bytes,
                (2 * FOURIER + 2) as usize,
                false,
            );
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.expand);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.fpe);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.fdc);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.square);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.row);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.column);
            Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut b.project);
        }
        let mut end = Filter::new(FEATURES, FEATURES, 3, 3, 1);
        let mut combine = Filter::new(3 * FEATURES, FEATURES, 1, 1, 1);
        let mut tail = Filter::new(FEATURES, 16, 3, 3, 1);
        Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut end);
        Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut combine);
        Self::pack_filter(&mut bytes, &mut parameters, filter_bytes, &mut tail);

        Self {
            parameters,
            bytes,
            rgb,
            head,
            end,
            combine,
            tail,
            blocks,
        }
    }

    fn half_weights(&self, source: &Network, weights: &[u8]) -> Result<Vec<u8>> {
        let mut packed = vec![0u8; self.bytes];
        for (i, param) in self.parameters.iter().enumerate() {
            let src_off = source.parameters[i].offset;
            let dst_off = param.offset;
            if !param.is_filter {
                let len = param.count * 4;
                packed[dst_off..dst_off + len].copy_from_slice(&weights[src_off..src_off + len]);
                continue;
            }
            for j in 0..param.count {
                let val = f32::from_le_bytes(
                    weights[src_off + j * 4..src_off + j * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                let half = float_to_half(val);
                if (half & 0x7fff) >= 0x7c00 {
                    return Err(InferError::InvalidArgument(
                        "FiGSR filter exceeds the finite FP16 range".into(),
                    ));
                }
                packed[dst_off + j * 2..dst_off + j * 2 + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
        Ok(packed)
    }

    fn nchw_body_weights(&self, source: &[u8]) -> Vec<u8> {
        let mut packed = source.to_vec();
        for b in &self.blocks {
            for filter in [b.expand, b.project] {
                let taps = (filter.kh * filter.kw) as usize;
                let cout = filter.cout as usize;
                let cin = filter.cin as usize;
                for out in 0..cout {
                    for in_c in 0..cin {
                        for tap in 0..taps {
                            let ohwi = (out * taps + tap) * cin + in_c;
                            let oihw = (out * cin + in_c) * taps + tap;
                            let src = filter.weight + ohwi * 4;
                            let dst = filter.weight + oihw * 4;
                            packed[dst..dst + 4].copy_from_slice(&source[src..src + 4]);
                        }
                    }
                }
            }
        }
        packed
    }
}

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    _cudnn: CudnnHandleGuard,
    weights: DeviceBuffer,
    functions: [CUfunction; 23],
}

unsafe impl Send for SharedResources {}
unsafe impl Sync for SharedResources {}

pub struct FigsrSession {
    shared: Arc<SharedResources>,
    cudnn: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    tuning_events: Option<[CudaEvent; 2]>,
    fft_plans: Option<[CufftPlan; 2]>,
    net: Network,
    fp16: bool,
    fp32: bool,
    graph: bool,
    pending: bool,
    tune_convolutions: bool,
    fp32_nchw: bool,
    fp16_expand_accumulation: bool,
    fuse_row_gate: bool,
    fuse_expand_gate: bool,
    executable: Option<CudaGraphExec>,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    conv_workspace: DeviceBuffer,
    fft_workspace: DeviceBuffer,
    buffers: Vec<DeviceBuffer>,
    buffer_ptrs: [CUdeviceptr; 10],
    shape: FigsrShape,
    activation_bytes: usize,
    conv_bytes: usize,
    fft_bytes: usize,
    fp32_fallbacks: i32,
    timed_candidates: i32,
    changed_plans: i32,
    setup_ms: [f64; 4],
    device_used: [u64; 4],
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    plan_key: Digest,
    cache_environment_error: String,
    plan_cache: CudaPlanCache,
    warnings: Vec<String>,
    plans: BTreeMap<[i32; 7], CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 3], CudnnDescriptor>,
}

unsafe impl Send for FigsrSession {}

impl FigsrSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 {
            return Err(InferError::InvalidArgument(
                "Unsupported FiGSR model payload version".into(),
            ));
        }
        let source_net = Network::new(4);
        let mut arch = BinaryReader::new(package.section(1));
        for expected in CONFIGURATION {
            if arch.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported FiGSR architecture".into(),
                ));
            }
        }
        let data = package.section(3);
        if !arch.is_empty()
            || !package.section(2).is_empty()
            || package.section(4).len() != 32
            || data.len() != source_net.bytes
        {
            return Err(InferError::InvalidArgument(
                "Invalid FiGSR metadata or weights".into(),
            ));
        }

        let fp16 = options.precision == Precision::Fp16;
        let fp32 = options.precision == Precision::Fp32;

        let mut tune_convolutions = false;
        let mut fp32_nchw = false;
        let mut fp16_expand_accumulation = false;
        let mut fuse_row_gate = false;
        let mut fuse_expand_gate = false;
        let (mut tune_seen, mut layout_seen, mut expand_seen, mut row_seen, mut fusion_seen) =
            (false, false, false, false, false);

        for (name, &value) in &options.kernel_options {
            if value != 0 && value != 1 {
                return Err(InferError::InvalidArgument(
                    "FiGSR kernel options require a value of 0 or 1".into(),
                ));
            }
            match name.as_str() {
                "tune_convolutions" if !tune_seen => {
                    tune_seen = true;
                    tune_convolutions = value != 0;
                }
                "fp32_nchw" if !layout_seen => {
                    layout_seen = true;
                    fp32_nchw = value != 0;
                }
                "fp16_expand_accumulation" if !expand_seen => {
                    expand_seen = true;
                    fp16_expand_accumulation = value != 0;
                }
                "fuse_row_gate" if !row_seen => {
                    row_seen = true;
                    fuse_row_gate = value != 0;
                }
                "fuse_expand_gate" if !fusion_seen => {
                    fusion_seen = true;
                    fuse_expand_gate = value != 0;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Invalid or duplicate FiGSR kernel option: {name}"
                    )));
                }
            }
        }

        let mut warnings = Vec::new();
        if !fp32 && fp32_nchw {
            warnings.push("Disabled FiGSR fp32_nchw: requires FP32 precision".into());
            fp32_nchw = false;
        }
        if (fp16 || fp32) && fp16_expand_accumulation {
            warnings
                .push("Disabled FiGSR fp16_expand_accumulation: requires mixed precision".into());
            fp16_expand_accumulation = false;
        }
        if (fp16 || fp32) && fuse_row_gate {
            warnings.push("Disabled FiGSR fuse_row_gate: requires mixed precision".into());
            fuse_row_gate = false;
        }
        if fp32 && fuse_expand_gate {
            warnings
                .push("Disabled FiGSR fuse_expand_gate: requires mixed or FP16 precision".into());
            fuse_expand_gate = false;
        }

        let net = if fp32 {
            source_net.clone()
        } else {
            Network::new(2)
        };

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        // Verify cuFFT 12 is loadable upfront (matches CufftApi constructor in C++).
        let _ = CudaRuntime::cufft()?;
        let (cubins, ptx) = kernel_images(ModelFamily::FiGSR);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 23];
        for (idx, name) in KERNEL_NAMES.iter().enumerate() {
            functions[idx] = module.function(name)?;
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let tuning_events = if tune_convolutions {
            Some([
                CudaEvent::new(primary.context, false)?,
                CudaEvent::new(primary.context, false)?,
            ])
        } else {
            None
        };
        let cudnn_guard = CudnnHandleGuard::create()?;
        let weights = DeviceBuffer::alloc_unchecked(primary.context, net.bytes, "FiGSR weights")?;
        if fp32_nchw {
            let packed = net.nchw_body_weights(data);
            weights.upload(&packed)?;
        } else if fp32 {
            weights.upload(data)?;
        } else {
            let packed = net.half_weights(&source_net, data)?;
            weights.upload(&packed)?;
        }

        let mut cache_dir = None;
        let mut cache_environment = [0u8; 32];
        let mut cache_environment_error = String::new();
        if tune_convolutions && let Some(dir) = &options.cache_dir {
            match hash_plan_environment(
                ModelFamily::FiGSR.id(),
                PLAN_SCHEMA,
                &package.digest,
                image,
                primary.device,
            ) {
                Ok(env_hash) => {
                    let mut hasher = Sha256::new();
                    hasher.update(env_hash);
                    for flag in [
                        fp32,
                        fp16,
                        fp32_nchw,
                        fp16_expand_accumulation,
                        fuse_row_gate,
                        fuse_expand_gate,
                    ] {
                        hasher.update(i32::from(flag).to_le_bytes());
                    }
                    cache_dir = Some(dir.clone());
                    cache_environment = hasher.finalize().into();
                }
                Err(e) => cache_environment_error = e.to_string(),
            }
        }

        let context = primary.context;
        let shared = Arc::new(SharedResources {
            primary,
            _module: module,
            _cudnn: cudnn_guard,
            weights,
            functions,
        });

        Ok(Self {
            shared,
            cudnn: None,
            stream,
            complete,
            tuning_events,
            fft_plans: None,
            net,
            fp16,
            fp32,
            graph: options.enable_cuda_graph,
            pending: false,
            tune_convolutions,
            fp32_nchw,
            fp16_expand_accumulation,
            fuse_row_gate,
            fuse_expand_gate,
            executable: None,
            stage_in: DeviceBuffer::empty(context),
            stage_out: DeviceBuffer::empty(context),
            conv_workspace: DeviceBuffer::empty(context),
            fft_workspace: DeviceBuffer::empty(context),
            buffers: Vec::new(),
            buffer_ptrs: [0; 10],
            shape: FigsrShape::default(),
            activation_bytes: 0,
            conv_bytes: 0,
            fft_bytes: 0,
            fp32_fallbacks: 0,
            timed_candidates: 0,
            changed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir,
            cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error,
            plan_cache: CudaPlanCache::new(ModelFamily::FiGSR.id(), PLAN_SCHEMA, true),
            warnings,
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    fn cudnn_raw(&self) -> umzi_cuda::sys::cudnn::CudnnHandle {
        self.cudnn.as_ref().unwrap_or(&self.shared._cudnn).raw()
    }

    const fn rgb_bytes(&self, shape: FigsrShape) -> usize {
        shape.pixels() * 3 * if self.fp16 { 2 } else { 4 }
    }

    const fn element_bytes(&self) -> usize {
        if self.fp32 { 4 } else { 2 }
    }

    fn activation_sizes(&self, padded: FigsrShape) -> [usize; 10] {
        let freq = FigsrShape {
            n: padded.n,
            h: padded.h,
            w: padded.w / 2 + 1,
        };
        let image = padded.pixels() * self.element_bytes();
        let spectrum = freq.pixels() * self.element_bytes();
        let fft_input = padded.pixels() * (FOURIER as usize) * 4;
        let fft_output = freq.pixels() * (FOURIER as usize) * 8;
        [
            (FEATURES as usize) * image,
            (FEATURES as usize) * image,
            (FEATURES as usize) * image,
            (FEATURES as usize) * image,
            if self.fuse_expand_gate {
                (COMPACT_EXPANSION + HIDDEN as usize) * image
            } else {
                2 * (HIDDEN as usize) * image
            },
            if self.fuse_expand_gate {
                0
            } else {
                (HIDDEN as usize) * image
            },
            fft_input,
            fft_output,
            2 * (FOURIER as usize) * spectrum,
            2 * (FOURIER as usize) * spectrum,
        ]
    }

    fn ensure_staging(&mut self) -> Result<()> {
        if !self.stage_in.is_empty() && !self.stage_out.is_empty() {
            return Ok(());
        }
        let bytes = self.rgb_bytes(self.shape);
        let out_bytes = bytes * (SCALE as usize) * (SCALE as usize);
        let needed = (if self.stage_out.is_empty() {
            out_bytes
        } else {
            0
        }) + (if self.stage_in.is_empty() { bytes } else { 0 });
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        require_device_memory(needed, "FiGSR staging buffers", dev)?;
        if self.stage_out.is_empty() {
            self.stage_out = DeviceBuffer::alloc(ctx, dev, out_bytes, "FiGSR staging output")?;
        }
        if self.stage_in.is_empty() {
            self.stage_in = DeviceBuffer::alloc(ctx, dev, bytes, "FiGSR staging input")?;
        }
        Ok(())
    }

    fn wait(&mut self) -> Result<()> {
        if !self.pending {
            return Ok(());
        }
        self.complete.synchronize()?;
        self.pending = false;
        Ok(())
    }

    fn release_shape(&mut self) {
        self.executable = None;
        self.variants.clear();
        self.plans.clear();
        self.plan_cache = CudaPlanCache::new(ModelFamily::FiGSR.id(), PLAN_SCHEMA, true);
        self.fft_plans = None;
        let ctx = self.shared.primary.context;
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.conv_workspace = DeviceBuffer::empty(ctx);
        self.fft_workspace = DeviceBuffer::empty(ctx);
        self.buffers.clear();
        self.buffer_ptrs = [0; 10];
        self.shape = FigsrShape::default();
        self.activation_bytes = 0;
        self.conv_bytes = 0;
        self.fft_bytes = 0;
        self.fp32_fallbacks = 0;
        self.timed_candidates = 0;
        self.changed_plans = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
    }

    fn prepare_fft(&mut self, padded: FigsrShape) -> Result<()> {
        let dims = [padded.h, padded.w];
        let batch = padded.n * FOURIER;
        let (r2c_plan, r2c_bytes) = CufftPlan::make_2d(dims, CUFFT_R2C, batch)?;
        let (c2r_plan, c2r_bytes) = CufftPlan::make_2d(dims, CUFFT_C2R, batch)?;
        self.fft_bytes = r2c_bytes.max(c2r_bytes);
        if self.fft_bytes > 0 {
            self.fft_workspace = DeviceBuffer::alloc(
                self.shared.primary.context,
                self.shared.primary.device,
                self.fft_bytes,
                "FiGSR cuFFT workspace",
            )?;
            r2c_plan.set_work_area(self.fft_workspace.as_ptr())?;
            c2r_plan.set_work_area(self.fft_workspace.as_ptr())?;
        }
        self.fft_plans = Some([r2c_plan, c2r_plan]);
        Ok(())
    }

    const fn plan_key(shape: FigsrShape, filter: Filter) -> [i32; 7] {
        [
            shape.h,
            shape.w,
            filter.cin,
            filter.cout,
            filter.kh,
            filter.kw,
            filter.groups,
        ]
    }

    const fn cache_shape_key(shape: FigsrShape, filter: Filter) -> PlanShape {
        [
            shape.h,
            shape.w,
            filter.cin,
            filter.cout,
            filter.kh * 256 + filter.kw,
        ]
    }

    fn prepare_conv(
        &mut self,
        shape: FigsrShape,
        filter: Filter,
        limit: usize,
        allow_cache: bool,
    ) -> Result<()> {
        let index = Self::plan_key(shape, filter);
        if self.plans.contains_key(&index) {
            return Ok(());
        }
        if allow_cache
            && self.tune_convolutions
            && let Some(choice) = self
                .plan_cache
                .json_plans
                .get(&Self::cache_shape_key(shape, filter))
            && choice.math == SAVED_PLAN_MARKER
            && (choice.workspace as usize) <= limit
            && let Some((plan, workspace)) =
                finalize_cudnn_plan_json(self.cudnn_raw(), &choice.json, limit)
            && workspace == choice.workspace as usize
        {
            self.conv_bytes = self.conv_bytes.max(workspace);
            self.plans.insert(
                index,
                CudnnBackendPlan {
                    graph: None,
                    plan,
                    workspace,
                },
            );
            return Ok(());
        }

        let body = self.net.blocks[0];
        let is_body_expand = filter.cin == body.expand.cin
            && filter.cout == body.expand.cout
            && filter.kh == body.expand.kh
            && filter.kw == body.expand.kw
            && filter.groups == body.expand.groups;
        let is_body_project = filter.cin == body.project.cin
            && filter.cout == body.project.cout
            && filter.kh == body.project.kh
            && filter.kw == body.project.kw
            && filter.groups == body.project.groups;
        let layout = if self.fp32_nchw && (is_body_expand || is_body_project) {
            CUDNN_TENSOR_NCHW
        } else {
            CUDNN_TENSOR_NHWC
        };
        let prefer_half = self.fp16 || (self.fp16_expand_accumulation && is_body_expand);

        for half_compute in [true, false] {
            if half_compute && !prefer_half {
                continue;
            }
            let graph = CudnnConvGraph::new(
                self.cudnn_raw(),
                &ConvGraphSpec {
                    shape: ConvShape {
                        n: shape.n,
                        h: shape.h,
                        w: shape.w,
                        cin: filter.cin,
                        cout: filter.cout,
                        kh: filter.kh,
                        kw: filter.kw,
                    },
                    groups: filter.groups,
                    io_type: if self.fp32 {
                        CUDNN_DATA_FLOAT
                    } else {
                        CUDNN_DATA_HALF
                    },
                    fp16_compute: half_compute,
                    layout,
                    fused_silu: false,
                    float_silu_bias: false,
                },
            )?;
            let mut candidates = graph.candidates(self.cudnn_raw(), limit, true, false)?;
            if candidates.is_empty() {
                continue;
            }
            let chosen = candidates.swap_remove(0);
            self.conv_bytes = self.conv_bytes.max(chosen.workspace);
            if prefer_half && !half_compute {
                self.fp32_fallbacks += 1;
            }
            self.plans.insert(
                index,
                CudnnBackendPlan {
                    graph: Some(graph),
                    plan: chosen.plan,
                    workspace: chosen.workspace,
                },
            );
            return Ok(());
        }

        Err(InferError::InvalidArgument(format!(
            "No cuDNN FiGSR plan for {} to {} channels, {}x{} kernel",
            filter.cin, filter.cout, filter.kh, filter.kw
        )))
    }

    fn conv(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        filter: Filter,
        grid: FigsrShape,
    ) -> Result<()> {
        let weight_ptr = self.shared.weights.as_ptr() + filter.weight as u64;
        let binding = [input, weight_ptr, out];
        if !self.variants.contains_key(&binding) {
            let variant =
                bind_conv_variant(input, weight_ptr, out, self.conv_workspace.as_ptr(), 0)?;
            self.variants.insert(binding, variant);
        }
        let plan_raw = self.plans[&Self::plan_key(grid, filter)].plan.raw();
        let variant_raw = self.variants[&binding].raw();
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.backend_execute)(self.cudnn_raw(), plan_raw, variant_raw) },
            "cudnnBackendExecute",
        )?;
        Ok(())
    }

    fn tune_conv(
        &mut self,
        padded: FigsrShape,
        filter: Filter,
        input: Buffer,
        output: Buffer,
        cap: usize,
    ) -> Result<()> {
        let key = Self::plan_key(padded, filter);
        let in_ptr = self.buffer_ptrs[input as usize];
        let out_ptr = self.buffer_ptrs[output as usize];
        let weight_ptr = self.shared.weights.as_ptr() + filter.weight as u64;
        let zero_bytes = padded.pixels() * (filter.cin as usize) * self.element_bytes();
        memset_d8_async(in_ptr, 0, zero_bytes, self.stream.raw())?;

        if self.plans[&key].graph.is_none() {
            let plan_ref = &self.plans[&key];
            let ok = run_cudnn_backend_plan(
                &CudnnConvRun {
                    cudnn: self.cudnn_raw(),
                    stream: self.stream.raw(),
                    input: in_ptr,
                    weight: weight_ptr,
                    output: out_ptr,
                    bias: 0,
                },
                &plan_ref.plan,
                plan_ref.workspace,
                &mut self.conv_workspace,
            )?;
            self.conv_bytes = self.conv_bytes.max(self.conv_workspace.len());
            if ok {
                return Ok(());
            }
            self.plans.remove(&key);
            self.prepare_conv(padded, filter, cap, false)?;
            if self.conv_bytes > self.conv_workspace.len()
                && !self
                    .conv_workspace
                    .ensure_scratch(self.stream.raw(), self.conv_bytes)?
            {
                return Err(InferError::OutOfMemory(
                    "FiGSR cuDNN workspace: CUDA out of memory".into(),
                ));
            }
        }

        self.plan_cache.record_tuning();
        let cudnn_raw = self.cudnn_raw();
        let stream_raw = self.stream.raw();
        let mut candidates = self.plans[&key]
            .graph
            .as_ref()
            .unwrap()
            .candidates_matching(cudnn_raw, self.conv_bytes, 0, |_, _| true, true)?;

        if candidates.len() >= 2 {
            let timing = self
                .tuning_events
                .as_ref()
                .ok_or_else(|| InferError::InvalidArgument("Missing FiGSR timing events".into()))?;
            let control = {
                let active = &self.plans[&key];
                self.timed_candidates += 1;
                time_cudnn_backend_plan(
                    &CudnnConvRun {
                        cudnn: cudnn_raw,
                        stream: stream_raw,
                        input: in_ptr,
                        weight: weight_ptr,
                        output: out_ptr,
                        bias: 0,
                    },
                    timing,
                    &active.plan,
                    active.workspace,
                    &mut self.conv_workspace,
                    f32::INFINITY,
                )?
            };
            let mut fastest = control;
            let mut best_idx = None;
            for (i, cand) in candidates.iter().enumerate() {
                self.timed_candidates += 1;
                let elapsed_ms = time_cudnn_backend_plan(
                    &CudnnConvRun {
                        cudnn: cudnn_raw,
                        stream: stream_raw,
                        input: in_ptr,
                        weight: weight_ptr,
                        output: out_ptr,
                        bias: 0,
                    },
                    timing,
                    &cand.plan,
                    cand.workspace,
                    &mut self.conv_workspace,
                    fastest,
                )?;
                if elapsed_ms < fastest {
                    fastest = elapsed_ms;
                    best_idx = Some(i);
                }
            }
            self.conv_bytes = self.conv_bytes.max(self.conv_workspace.len());
            if let Some(idx) = best_idx
                && fastest < 0.97 * control
            {
                let winner = candidates.swap_remove(idx);
                let active = self.plans.get_mut(&key).unwrap();
                active.plan = winner.plan;
                active.workspace = winner.workspace;
                self.changed_plans += 1;
            }
        }

        if let Some(json) = CudnnConvGraph::plan_json(&self.plans[&key].plan)
            && !json.is_empty()
        {
            let ws = self.plans[&key].workspace as u64;
            self.plan_cache.json_plans.insert(
                Self::cache_shape_key(padded, filter),
                JsonPlanChoice {
                    math: SAVED_PLAN_MARKER,
                    workspace: ws,
                    json,
                },
            );
        }
        Ok(())
    }

    fn launch(
        &self,
        target: CUstream,
        kernel: KernelFn,
        count: i32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let threads = 256u32;
        let blocks = (count as u32).div_ceil(threads);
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

    fn bind_stream(&self, target: CUstream) -> Result<()> {
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.set_stream)(self.cudnn_raw(), target) },
            "cudnnSetStream",
        )?;
        if let Some(plans) = &self.fft_plans {
            for p in plans {
                p.set_stream(target)?;
            }
        }
        Ok(())
    }

    fn forward(&mut self, input: CUdeviceptr, output: CUdeviceptr, target: CUstream) -> Result<()> {
        let spatial = self.shape.padded();
        let freq = FigsrShape {
            n: spatial.n,
            h: spatial.h,
            w: spatial.w / 2 + 1,
        };
        let mut area = spatial.area();
        let mut pixels = spatial.pixels() as i32;
        let mut bins = freq.area();
        let mut freq_pixels = freq.pixels() as i32;
        let mut ortho = 1.0f32 / (area as f32).sqrt();
        let mut fp16_flag = i32::from(self.fp16);
        let mut fp32_flag = i32::from(self.fp32);
        let mut fuse_exp_flag = i32::from(self.fuse_expand_gate);
        let w_base = self.shared.weights.as_ptr();
        let b = self.buffer_ptrs;

        // Pack RGB
        let mut b_spec = b[Buffer::Spectral as usize];
        let mut in_ptr = input;
        let mut rgb_ptr = w_base + self.net.rgb as u64;
        let mut h_in = self.shape.h;
        let mut w_in = self.shape.w;
        let mut pad_h = spatial.h;
        let mut pad_w = spatial.w;
        let mut pack_count = pixels * 8;
        self.launch(
            target,
            KernelFn::Pack,
            pack_count,
            &mut [
                (&mut b_spec as *mut CUdeviceptr).cast(),
                (&mut in_ptr as *mut CUdeviceptr).cast(),
                (&mut rgb_ptr as *mut CUdeviceptr).cast(),
                (&mut h_in as *mut i32).cast(),
                (&mut w_in as *mut i32).cast(),
                (&mut pad_h as *mut i32).cast(),
                (&mut pad_w as *mut i32).cast(),
                (&mut pack_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;

        // Head conv + bias
        self.conv(
            b[Buffer::State as usize],
            b[Buffer::Spectral as usize],
            self.net.head,
            spatial,
        )?;
        let mut head_count = pixels * self.net.head.cout;
        let mut b_state = b[Buffer::State as usize];
        let mut head_bias = w_base + self.net.head.bias as u64;
        let mut zero_ptr: CUdeviceptr = 0;
        let mut head_cout = self.net.head.cout;
        self.launch(
            target,
            KernelFn::Bias,
            head_count,
            &mut [
                (&mut b_state as *mut CUdeviceptr).cast(),
                (&mut b_state as *mut CUdeviceptr).cast(),
                (&mut head_bias as *mut CUdeviceptr).cast(),
                (&mut zero_ptr as *mut CUdeviceptr).cast(),
                (&mut head_cout as *mut i32).cast(),
                (&mut head_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;

        let saved_bytes = (pixels as usize) * (FEATURES as usize) * self.element_bytes();
        memcpy_d_to_d_async(
            b[Buffer::Stem as usize],
            b[Buffer::State as usize],
            saved_bytes,
            target,
        )?;

        // Initial RMS norm
        let mut b_norm = b[Buffer::Normalized as usize];
        let mut norm0 = w_base + self.net.blocks[0].norm as u64;
        let rms_count = FEATURES * pixels;
        if self.fp32_nchw {
            self.launch(
                target,
                KernelFn::RmsNchw,
                rms_count,
                &mut [
                    (&mut b_norm as *mut CUdeviceptr).cast(),
                    (&mut b_state as *mut CUdeviceptr).cast(),
                    (&mut norm0 as *mut CUdeviceptr).cast(),
                    (&mut pixels as *mut i32).cast(),
                    (&mut area as *mut i32).cast(),
                ],
            )?;
        } else {
            self.launch(
                target,
                KernelFn::Rms,
                rms_count,
                &mut [
                    (&mut b_norm as *mut CUdeviceptr).cast(),
                    (&mut b_state as *mut CUdeviceptr).cast(),
                    (&mut norm0 as *mut CUdeviceptr).cast(),
                    (&mut pixels as *mut i32).cast(),
                    (&mut fp16_flag as *mut i32).cast(),
                    (&mut fp32_flag as *mut i32).cast(),
                ],
            )?;
        }

        let block_count = self.net.blocks.len();
        for i in 0..block_count {
            let block = self.net.blocks[i];
            let mut expand_bias = w_base + block.expand.bias as u64;
            let mut b_exp = b[Buffer::Expanded as usize];
            let mut b_vals = b[Buffer::Values as usize];
            let mut b_fourier = b[Buffer::Fourier as usize];
            let mut b_complex = b[Buffer::Complex as usize];
            let mut b_spec_work = b[Buffer::SpectralWork as usize];

            if self.fuse_expand_gate {
                let mut tiles_x = (spatial.w + 15) / 16;
                let mut tiles_y = (spatial.h + 3) / 4;
                let mut exp_w = w_base + block.expand.weight as u64;
                let mut acc_flag = i32::from(self.fp16 || self.fp16_expand_accumulation);
                let grid_threads = spatial.n * tiles_x * tiles_y * 256;
                self.launch(
                    target,
                    KernelFn::ExpandGateHalf,
                    grid_threads,
                    &mut [
                        (&mut b_exp as *mut CUdeviceptr).cast(),
                        (&mut b_vals as *mut CUdeviceptr).cast(),
                        (&mut b_fourier as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut exp_w as *mut CUdeviceptr).cast(),
                        (&mut expand_bias as *mut CUdeviceptr).cast(),
                        (&mut pad_h as *mut i32).cast(),
                        (&mut pad_w as *mut i32).cast(),
                        (&mut tiles_x as *mut i32).cast(),
                        (&mut tiles_y as *mut i32).cast(),
                        (&mut acc_flag as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                    ],
                )?;
            } else {
                self.conv(b_exp, b_norm, block.expand, spatial)?;
                let mut plain = pixels * (HIDDEN - 4 * FOURIER);
                if self.fp32_nchw {
                    self.launch(
                        target,
                        KernelFn::GateIdentityNchw,
                        plain,
                        &mut [
                            (&mut b_vals as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut plain as *mut i32).cast(),
                            (&mut area as *mut i32).cast(),
                        ],
                    )?;
                } else {
                    self.launch(
                        target,
                        KernelFn::GateIdentity,
                        plain,
                        &mut [
                            (&mut b_vals as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut plain as *mut i32).cast(),
                            (&mut fp16_flag as *mut i32).cast(),
                            (&mut fp32_flag as *mut i32).cast(),
                        ],
                    )?;
                }
            }

            let mut fourier_count = pixels * FOURIER;
            if !self.fuse_expand_gate {
                if self.fp32_nchw {
                    self.launch(
                        target,
                        KernelFn::ExtractNchw,
                        fourier_count,
                        &mut [
                            (&mut b_fourier as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut area as *mut i32).cast(),
                            (&mut fourier_count as *mut i32).cast(),
                        ],
                    )?;
                } else if !self.fp32 {
                    self.launch(
                        target,
                        KernelFn::ExtractHalf,
                        pixels,
                        &mut [
                            (&mut b_fourier as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut area as *mut i32).cast(),
                            (&mut pixels as *mut i32).cast(),
                            (&mut fp16_flag as *mut i32).cast(),
                        ],
                    )?;
                } else {
                    self.launch(
                        target,
                        KernelFn::Extract,
                        fourier_count,
                        &mut [
                            (&mut b_fourier as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut area as *mut i32).cast(),
                            (&mut fourier_count as *mut i32).cast(),
                            (&mut fp16_flag as *mut i32).cast(),
                            (&mut fp32_flag as *mut i32).cast(),
                        ],
                    )?;
                }
            }

            self.fft_plans.as_ref().unwrap()[0].exec_r2c(b_fourier, b_complex)?;

            let mut spec_norm = w_base + block.spectral_norm as u64;
            let spec_count = 2 * FOURIER * freq_pixels;
            self.launch(
                target,
                KernelFn::Spectrum,
                spec_count,
                &mut [
                    (&mut b_spec as *mut CUdeviceptr).cast(),
                    (&mut b_complex as *mut CUdeviceptr).cast(),
                    (&mut spec_norm as *mut CUdeviceptr).cast(),
                    (&mut bins as *mut i32).cast(),
                    (&mut freq_pixels as *mut i32).cast(),
                    (&mut ortho as *mut f32).cast(),
                    (&mut fp16_flag as *mut i32).cast(),
                    (&mut fp32_flag as *mut i32).cast(),
                ],
            )?;

            self.conv(b_spec_work, b_spec, block.fpe, freq)?;
            let mut spec_elems = freq_pixels * 2 * FOURIER;
            let mut fpe_bias = w_base + block.fpe.bias as u64;
            let mut f2 = 2 * FOURIER;
            self.launch(
                target,
                KernelFn::Bias,
                spec_elems,
                &mut [
                    (&mut b_spec_work as *mut CUdeviceptr).cast(),
                    (&mut b_spec_work as *mut CUdeviceptr).cast(),
                    (&mut fpe_bias as *mut CUdeviceptr).cast(),
                    (&mut b_spec as *mut CUdeviceptr).cast(),
                    (&mut f2 as *mut i32).cast(),
                    (&mut spec_elems as *mut i32).cast(),
                    (&mut fp16_flag as *mut i32).cast(),
                    (&mut fp32_flag as *mut i32).cast(),
                ],
            )?;

            self.conv(b_spec, b_spec_work, block.fdc, freq)?;
            let mut gelu_count = freq_pixels * FOURIER;
            let mut fdc_bias = w_base + block.fdc.bias as u64;
            self.launch(
                target,
                KernelFn::Gelu,
                gelu_count,
                &mut [
                    (&mut b_complex as *mut CUdeviceptr).cast(),
                    (&mut b_spec as *mut CUdeviceptr).cast(),
                    (&mut fdc_bias as *mut CUdeviceptr).cast(),
                    (&mut bins as *mut i32).cast(),
                    (&mut gelu_count as *mut i32).cast(),
                    (&mut fp16_flag as *mut i32).cast(),
                    (&mut fp32_flag as *mut i32).cast(),
                ],
            )?;

            self.fft_plans.as_ref().unwrap()[1].exec_c2r(b_complex, b_fourier)?;

            let mut inv_norm = w_base + block.inverse_norm as u64;
            if self.fp32_nchw {
                self.launch(
                    target,
                    KernelFn::InverseNchw,
                    fourier_count,
                    &mut [
                        (&mut b_vals as *mut CUdeviceptr).cast(),
                        (&mut b_fourier as *mut CUdeviceptr).cast(),
                        (&mut inv_norm as *mut CUdeviceptr).cast(),
                        (&mut b_exp as *mut CUdeviceptr).cast(),
                        (&mut expand_bias as *mut CUdeviceptr).cast(),
                        (&mut area as *mut i32).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut ortho as *mut f32).cast(),
                    ],
                )?;
            } else {
                self.launch(
                    target,
                    KernelFn::Inverse,
                    fourier_count,
                    &mut [
                        (&mut b_vals as *mut CUdeviceptr).cast(),
                        (&mut b_fourier as *mut CUdeviceptr).cast(),
                        (&mut inv_norm as *mut CUdeviceptr).cast(),
                        (&mut b_exp as *mut CUdeviceptr).cast(),
                        (&mut expand_bias as *mut CUdeviceptr).cast(),
                        (&mut area as *mut i32).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut ortho as *mut f32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                        (&mut fuse_exp_flag as *mut i32).cast(),
                    ],
                )?;
            }

            let mut offset = HIDDEN - 3 * FOURIER;
            for (kind_idx, filter) in [block.square, block.row, block.column]
                .into_iter()
                .enumerate()
            {
                let mut count = pixels * FOURIER;
                if self.fp32_nchw {
                    self.launch(
                        target,
                        KernelFn::SplitSpatialNchw,
                        count,
                        &mut [
                            (&mut b_spec as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut offset as *mut i32).cast(),
                            (&mut count as *mut i32).cast(),
                            (&mut area as *mut i32).cast(),
                        ],
                    )?;
                } else {
                    self.launch(
                        target,
                        KernelFn::SplitSpatial,
                        count,
                        &mut [
                            (&mut b_spec as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut offset as *mut i32).cast(),
                            (&mut count as *mut i32).cast(),
                            (&mut fp16_flag as *mut i32).cast(),
                            (&mut fp32_flag as *mut i32).cast(),
                            (&mut fuse_exp_flag as *mut i32).cast(),
                        ],
                    )?;
                }

                let mut f_weight = w_base + filter.weight as u64;
                let mut f_bias = w_base + filter.bias as u64;
                if self.fuse_row_gate && kind_idx == 1 {
                    let threads = 32 * ((spatial.w + 15) / 16) * spatial.h * spatial.n;
                    let mut rows_total = spatial.h * spatial.n;
                    self.launch(
                        target,
                        KernelFn::RowConvGate,
                        threads,
                        &mut [
                            (&mut b_vals as *mut CUdeviceptr).cast(),
                            (&mut b_spec as *mut CUdeviceptr).cast(),
                            (&mut f_weight as *mut CUdeviceptr).cast(),
                            (&mut f_bias as *mut CUdeviceptr).cast(),
                            (&mut b_exp as *mut CUdeviceptr).cast(),
                            (&mut expand_bias as *mut CUdeviceptr).cast(),
                            (&mut pad_w as *mut i32).cast(),
                            (&mut rows_total as *mut i32).cast(),
                            (&mut offset as *mut i32).cast(),
                            (&mut fuse_exp_flag as *mut i32).cast(),
                        ],
                    )?;
                } else {
                    self.conv(b_fourier, b_spec, filter, spatial)?;
                    if self.fp32_nchw {
                        self.launch(
                            target,
                            KernelFn::GateSpatialNchw,
                            count,
                            &mut [
                                (&mut b_vals as *mut CUdeviceptr).cast(),
                                (&mut b_fourier as *mut CUdeviceptr).cast(),
                                (&mut f_bias as *mut CUdeviceptr).cast(),
                                (&mut b_exp as *mut CUdeviceptr).cast(),
                                (&mut expand_bias as *mut CUdeviceptr).cast(),
                                (&mut offset as *mut i32).cast(),
                                (&mut count as *mut i32).cast(),
                                (&mut area as *mut i32).cast(),
                            ],
                        )?;
                    } else {
                        self.launch(
                            target,
                            KernelFn::GateSpatial,
                            count,
                            &mut [
                                (&mut b_vals as *mut CUdeviceptr).cast(),
                                (&mut b_fourier as *mut CUdeviceptr).cast(),
                                (&mut f_bias as *mut CUdeviceptr).cast(),
                                (&mut b_exp as *mut CUdeviceptr).cast(),
                                (&mut expand_bias as *mut CUdeviceptr).cast(),
                                (&mut offset as *mut i32).cast(),
                                (&mut count as *mut i32).cast(),
                                (&mut fp16_flag as *mut i32).cast(),
                                (&mut fp32_flag as *mut i32).cast(),
                                (&mut fuse_exp_flag as *mut i32).cast(),
                            ],
                        )?;
                    }
                }
                offset += FOURIER;
            }

            self.conv(b_norm, b_vals, block.project, spatial)?;
            let mut proj_bias = w_base + block.project.bias as u64;
            if self.fp32_nchw {
                let mut next_norm = if i + 1 < block_count {
                    w_base + self.net.blocks[i + 1].norm as u64
                } else {
                    0
                };
                self.launch(
                    target,
                    KernelFn::ResidualNormNchw,
                    pixels * 8,
                    &mut [
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut proj_bias as *mut CUdeviceptr).cast(),
                        (&mut next_norm as *mut CUdeviceptr).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut area as *mut i32).cast(),
                    ],
                )?;
            } else if i + 1 < block_count {
                let mut next_norm = w_base + self.net.blocks[i + 1].norm as u64;
                self.launch(
                    target,
                    KernelFn::ResidualNorm,
                    pixels * FEATURES,
                    &mut [
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut proj_bias as *mut CUdeviceptr).cast(),
                        (&mut next_norm as *mut CUdeviceptr).cast(),
                        (&mut pixels as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                    ],
                )?;
            } else {
                let mut res_count = pixels * FEATURES;
                let mut feat_c = FEATURES;
                self.launch(
                    target,
                    KernelFn::Bias,
                    res_count,
                    &mut [
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut b_norm as *mut CUdeviceptr).cast(),
                        (&mut proj_bias as *mut CUdeviceptr).cast(),
                        (&mut b_state as *mut CUdeviceptr).cast(),
                        (&mut feat_c as *mut i32).cast(),
                        (&mut res_count as *mut i32).cast(),
                        (&mut fp16_flag as *mut i32).cast(),
                        (&mut fp32_flag as *mut i32).cast(),
                    ],
                )?;
            }

            if i + 1 == GROUP_BLOCKS {
                memcpy_d_to_d_async(
                    b[Buffer::Middle as usize],
                    b[Buffer::State as usize],
                    saved_bytes,
                    target,
                )?;
            }
        }

        // Tail
        self.conv(
            b[Buffer::Normalized as usize],
            b[Buffer::State as usize],
            self.net.end,
            spatial,
        )?;
        let mut end_count = pixels * self.net.end.cout;
        let mut end_bias = w_base + self.net.end.bias as u64;
        let mut end_cout = self.net.end.cout;
        let mut b_norm = b[Buffer::Normalized as usize];
        self.launch(
            target,
            KernelFn::Bias,
            end_count,
            &mut [
                (&mut b_norm as *mut CUdeviceptr).cast(),
                (&mut b_norm as *mut CUdeviceptr).cast(),
                (&mut end_bias as *mut CUdeviceptr).cast(),
                (&mut zero_ptr as *mut CUdeviceptr).cast(),
                (&mut end_cout as *mut i32).cast(),
                (&mut end_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;

        let mut b_exp = b[Buffer::Expanded as usize];
        let mut copy_count = pixels * FEATURES;
        let mut s3 = 3 * FEATURES;
        let mut s1 = FEATURES;
        let mut w_feat = FEATURES;
        for (out_off, src_buf) in [
            (0i32, Buffer::Normalized),
            (FEATURES, Buffer::Stem),
            (2 * FEATURES, Buffer::Middle),
        ] {
            let mut src_ptr = b[src_buf as usize];
            let mut oo = out_off;
            let mut io = 0i32;
            self.launch(
                target,
                KernelFn::Copy,
                copy_count,
                &mut [
                    (&mut b_exp as *mut CUdeviceptr).cast(),
                    (&mut src_ptr as *mut CUdeviceptr).cast(),
                    (&mut s3 as *mut i32).cast(),
                    (&mut s1 as *mut i32).cast(),
                    (&mut oo as *mut i32).cast(),
                    (&mut io as *mut i32).cast(),
                    (&mut w_feat as *mut i32).cast(),
                    (&mut copy_count as *mut i32).cast(),
                    (&mut fp32_flag as *mut i32).cast(),
                ],
            )?;
        }

        self.conv(
            b[Buffer::State as usize],
            b[Buffer::Expanded as usize],
            self.net.combine,
            spatial,
        )?;
        let mut comb_count = pixels * self.net.combine.cout;
        let mut comb_bias = w_base + self.net.combine.bias as u64;
        let mut comb_cout = self.net.combine.cout;
        let mut b_state = b[Buffer::State as usize];
        self.launch(
            target,
            KernelFn::Bias,
            comb_count,
            &mut [
                (&mut b_state as *mut CUdeviceptr).cast(),
                (&mut b_state as *mut CUdeviceptr).cast(),
                (&mut comb_bias as *mut CUdeviceptr).cast(),
                (&mut zero_ptr as *mut CUdeviceptr).cast(),
                (&mut comb_cout as *mut i32).cast(),
                (&mut comb_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;

        self.conv(b_norm, b_state, self.net.tail, spatial)?;
        let mut out_ptr = output;
        let mut tail_bias = w_base + self.net.tail.bias as u64;
        let mut shuffle_count =
            (self.shape.pixels() * 3 * (SCALE as usize) * (SCALE as usize)) as i32;
        self.launch(
            target,
            KernelFn::Shuffle,
            shuffle_count,
            &mut [
                (&mut out_ptr as *mut CUdeviceptr).cast(),
                (&mut b_norm as *mut CUdeviceptr).cast(),
                (&mut tail_bias as *mut CUdeviceptr).cast(),
                (&mut rgb_ptr as *mut CUdeviceptr).cast(),
                (&mut h_in as *mut i32).cast(),
                (&mut w_in as *mut i32).cast(),
                (&mut pad_h as *mut i32).cast(),
                (&mut pad_w as *mut i32).cast(),
                (&mut shuffle_count as *mut i32).cast(),
                (&mut fp16_flag as *mut i32).cast(),
                (&mut fp32_flag as *mut i32).cast(),
            ],
        )?;
        Ok(())
    }

    fn load_plan_cache(&mut self, requested: FigsrShape) {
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
        for v in [requested.n, requested.h, requested.w] {
            hasher.update(v.to_le_bytes());
        }
        self.plan_key = hasher.finalize().into();
        self.plan_cache.open(dir, "figsr", &self.plan_key);
    }

    fn prepare_inner(&mut self, requested: FigsrShape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();

        let padded = requested.padded();
        let freq = FigsrShape {
            n: padded.n,
            h: padded.h,
            w: padded.w / 2 + 1,
        };
        let image = padded.pixels() * self.element_bytes();
        let sizes = self.activation_sizes(padded);
        let total_act: usize = sizes.iter().sum();
        let stage_bytes = if self.graph {
            self.rgb_bytes(requested) * (1 + (SCALE as usize) * (SCALE as usize))
        } else {
            0
        };

        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        require_device_memory(total_act + stage_bytes, "FiGSR shape buffers", dev)?;
        for (i, &sz) in sizes.iter().enumerate() {
            if sz == 0 {
                continue;
            }
            let buf = DeviceBuffer::alloc_unchecked(ctx, sz, "FiGSR activation")?;
            self.buffer_ptrs[i] = buf.as_ptr();
            self.activation_bytes += sz;
            self.buffers.push(buf);
        }
        if self.fuse_expand_gate {
            self.buffer_ptrs[Buffer::Values as usize] =
                self.buffer_ptrs[Buffer::Expanded as usize] + (COMPACT_EXPANSION * image) as u64;
        }
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        if self.tune_convolutions {
            self.load_plan_cache(requested);
        }
        self.prepare_fft(padded)?;
        self.bind_stream(self.stream.raw())?;

        let available = device_vram_info(dev)?.free_bytes;
        let cap = (available / 2).min(256usize << 20);
        for filter in [self.net.head, self.net.end, self.net.combine, self.net.tail] {
            self.prepare_conv(padded, filter, cap, true)?;
        }
        let body = self.net.blocks[0];
        for (is_row, is_exp, filter) in [
            (false, true, body.expand),
            (false, false, body.square),
            (true, false, body.row),
            (false, false, body.column),
            (false, false, body.project),
        ] {
            if (!self.fuse_row_gate || !is_row) && (!self.fuse_expand_gate || !is_exp) {
                self.prepare_conv(padded, filter, cap, true)?;
            }
        }
        self.prepare_conv(freq, body.fpe, cap, true)?;
        self.prepare_conv(freq, body.fdc, cap, true)?;

        if self.conv_bytes > 0 {
            self.conv_workspace =
                DeviceBuffer::alloc(ctx, dev, self.conv_bytes, "FiGSR cuDNN workspace")?;
        }
        if self.tune_convolutions {
            if !self.fuse_expand_gate {
                self.tune_conv(
                    padded,
                    body.expand,
                    Buffer::Normalized,
                    Buffer::Expanded,
                    cap,
                )?;
            }
            self.tune_conv(
                padded,
                body.project,
                Buffer::Values,
                Buffer::Normalized,
                cap,
            )?;
            for (is_row, filter) in [(false, body.square), (true, body.row), (false, body.column)] {
                if !self.fuse_row_gate || !is_row {
                    self.tune_conv(padded, filter, Buffer::Spectral, Buffer::Fourier, cap)?;
                }
            }
            let key = self.plan_key;
            self.plan_cache.save(&key);
        }
        self.device_used[2] = device_used_bytes()?;
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        self.shape = requested;
        if self.graph {
            let t2 = Instant::now();
            self.ensure_staging()?;
            memset_d8_async(
                self.stage_in.as_ptr(),
                0,
                self.rgb_bytes(requested),
                self.stream.raw(),
            )?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            let stream_raw = self.stream.raw();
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

    fn prepare_with_fallback(&mut self, requested: FigsrShape) -> Result<()> {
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
                if !self.fuse_row_gate && !self.fuse_expand_gate {
                    return Err(err);
                }
                self.fuse_row_gate = false;
                self.fuse_expand_gate = false;
                self.warnings
                    .push(format!("Disabled FiGSR gate fusion: {err}"));
                self.prepare_inner(requested)
            }
        }
    }

    fn execute(&mut self, input: CUdeviceptr, output: CUdeviceptr, target: CUstream) -> Result<()> {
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
        self.bind_stream(target)?;
        self.forward(input, output, target)
    }
}

impl Drop for FigsrSession {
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

impl KernelSession for FigsrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "figsr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 2,
            minimum: 6,
            internal_border: 8,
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
                    dimensions: [0, 3, 0, 0],
                    rank: 4,
                },
                dtype,
                bytes: 0,
            },
            output: TensorDesc {
                name: "output",
                shape: Shape {
                    dimensions: [0, 3, 0, 0],
                    rank: 4,
                },
                dtype,
                bytes: 0,
            },
        }
    }

    fn describe(&self, request: Shape) -> Result<IoDesc> {
        let input = checked_shape(request)?;
        let mut io = self.tensors();
        io.input.shape = request;
        io.input.bytes = self.rgb_bytes(input) as u64;
        io.output.shape = FigsrShape {
            n: input.n,
            h: input.h * SCALE,
            w: input.w * SCALE,
        }
        .nchw();
        io.output.bytes = io.input.bytes * (SCALE as u64) * (SCALE as u64);
        Ok(io)
    }

    fn estimate_memory(&self, request: Shape) -> Result<MemoryInfo> {
        let input = checked_shape(request)?;
        let padded = input.padded();
        let _scope = self.shared.primary.scope()?;
        let vram = device_vram_info(self.shared.primary.device)?;
        let sizes = self.activation_sizes(padded);
        let act_bytes: u64 = sizes.iter().map(|&s| s as u64).sum();
        let workspace = if self.shape == input {
            (self.conv_bytes + self.fft_bytes) as u64
        } else {
            let dims = [padded.h, padded.w];
            let batch = padded.n * FOURIER;
            let r2c = estimate_many_2d(dims, CUFFT_R2C, batch)?;
            let c2r = estimate_many_2d(dims, CUFFT_C2R, batch)?;
            ((vram.free_bytes / 2).min(256usize << 20) + r2c.max(c2r)) as u64
        };
        let io_bytes = if self.graph {
            (self.rgb_bytes(input) * (1 + (SCALE as usize) * (SCALE as usize))) as u64
        } else {
            0
        };
        Ok(MemoryInfo {
            buffer_bytes: [self.net.bytes as u64, act_bytes, workspace, io_bytes],
            device_free: vram.free_bytes as u64,
            device_total: vram.total_bytes as u64,
        })
    }

    fn prepare_shape(&mut self, request: Shape) -> Result<()> {
        let _scope = self.shared.primary.scope()?;
        let shape = checked_shape(request)?;
        self.prepare_with_fallback(shape)
    }

    fn run_host(&mut self, request: Shape, input: &[u8], output: &mut [u8]) -> Result<()> {
        let _scope = self.shared.primary.scope()?;
        let shape = checked_shape(request)?;
        self.prepare_with_fallback(shape)?;
        self.wait()?;
        self.ensure_staging()?;
        let bytes = self.rgb_bytes(self.shape);
        let out_bytes = bytes * (SCALE as usize) * (SCALE as usize);
        let run = (|| -> Result<()> {
            self.stage_in
                .upload_async(&input[..bytes], self.stream.raw())?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            let stream_raw = self.stream.raw();
            self.execute(st_in, st_out, stream_raw)?;
            self.stage_out
                .download_async(&mut output[..out_bytes], self.stream.raw())?;
            self.stream.synchronize()?;
            Ok(())
        })();
        if run.is_err() {
            let _ = self.stream.synchronize();
        }
        run
    }

    fn enqueue_device(
        &mut self,
        request: Shape,
        input: u64,
        output: u64,
        stream: CUstream,
    ) -> Result<()> {
        let _scope = self.shared.primary.scope()?;
        let shape = checked_shape(request)?;
        self.prepare_with_fallback(shape)?;
        let api = CudaRuntime::driver()?;
        let res = (|| -> Result<()> {
            if self.pending {
                umzi_cuda::check_cuda(
                    unsafe { (api.cu_stream_wait_event)(stream, self.complete.raw(), 0) },
                    "cuStreamWaitEvent",
                )?;
            }
            self.execute(input, output, stream)?;
            self.pending = true;
            self.complete.record(stream)?;
            Ok(())
        })();
        if res.is_err()
            && let Some(failure) = drain_failure(stream)
        {
            self.pending = true;
            self.warnings.push(failure);
        }
        res
    }

    fn session_info(&self) -> SessionInfo {
        let cache_status = if !self.tune_convolutions {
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
        SessionInfo {
            cache_status,
            prepared_input: (self.shape.n != 0).then(|| self.shape.padded().nchw()),
            buffer_bytes: [
                self.net.bytes as u64,
                if self.shape.n != 0 {
                    self.activation_bytes as u64
                } else {
                    0
                },
                if self.shape.n != 0 {
                    (self.conv_bytes + self.fft_bytes) as u64
                } else {
                    0
                },
                if self.shape.n != 0 && !self.stage_in.is_empty() {
                    (self.rgb_bytes(self.shape) * (1 + (SCALE as usize) * (SCALE as usize))) as u64
                } else {
                    0
                },
            ],
            startup_device_used_bytes: if self.shape.n != 0 {
                self.device_used
            } else {
                [0; 4]
            },
            model_load_ms: 0.0,
            shape_setup_ms: if self.shape.n != 0 {
                self.setup_ms
            } else {
                [0.0; 4]
            },
        }
    }

    fn cache_message(&self) -> &str {
        &self.plan_cache.diagnostic
    }

    fn kernel_message(&self) -> String {
        let base = if self.fp32_nchw {
            "FiGSR FP32 with NCHW expansion and projection and FP32 cuFFT"
        } else if self.fp32 {
            "FiGSR NHWC FP32 with FP32 cuFFT"
        } else if self.fp16 {
            "FiGSR NHWC FP16 with FP32 cuFFT"
        } else {
            "FiGSR NHWC mixed precision with FP32 cuFFT"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        let mut out = vec![
            (
                "fp32_accumulation_fallbacks",
                i64::from(self.fp32_fallbacks),
            ),
            ("cufft_workspace_bytes", self.fft_bytes as i64),
        ];
        if self.tune_convolutions {
            out.push((
                "timed_convolution_candidates",
                i64::from(self.timed_candidates),
            ));
            out.push(("changed_convolution_plans", i64::from(self.changed_plans)));
        }
        out
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        let cudnn = CudnnHandleGuard::create().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let complete = CudaEvent::new(ctx, true).ok()?;
        let tuning_events = if self.tune_convolutions {
            Some([
                CudaEvent::new(ctx, false).ok()?,
                CudaEvent::new(ctx, false).ok()?,
            ])
        } else {
            None
        };
        Some(Box::new(Self {
            shared: Arc::clone(&self.shared),
            cudnn: Some(cudnn),
            stream,
            complete,
            tuning_events,
            fft_plans: None,
            net: self.net.clone(),
            fp16: self.fp16,
            fp32: self.fp32,
            graph: self.graph,
            pending: false,
            tune_convolutions: self.tune_convolutions,
            fp32_nchw: self.fp32_nchw,
            fp16_expand_accumulation: self.fp16_expand_accumulation,
            fuse_row_gate: self.fuse_row_gate,
            fuse_expand_gate: self.fuse_expand_gate,
            executable: None,
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            conv_workspace: DeviceBuffer::empty(ctx),
            fft_workspace: DeviceBuffer::empty(ctx),
            buffers: Vec::new(),
            buffer_ptrs: [0; 10],
            shape: FigsrShape::default(),
            activation_bytes: 0,
            conv_bytes: 0,
            fft_bytes: 0,
            fp32_fallbacks: 0,
            timed_candidates: 0,
            changed_plans: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            plan_key: [0u8; 32],
            cache_environment_error: self.cache_environment_error.clone(),
            plan_cache: CudaPlanCache::new(ModelFamily::FiGSR.id(), PLAN_SCHEMA, true),
            warnings: self.warnings.clone(),
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
    }
}
