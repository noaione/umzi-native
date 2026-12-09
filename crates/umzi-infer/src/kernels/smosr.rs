use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use sha2::{Digest as Sha2Digest, Sha256};
use umzi_common::binary::BinaryReader;
use umzi_common::model::{Dtype, IoDesc, TensorDesc};
use umzi_common::plan_cache::{PlanCacheFile, plan_path};
use umzi_common::{
    Digest, ModelFamily, ModelInfo, ModelPackage, Precision, Shape, TilingConstraints,
};
use umzi_cuda::kernels::kernel_images;
use umzi_cuda::sys::cuda::{CUdeviceptr, CUfunction, CUstream};
use umzi_cuda::sys::cudnn::{
    CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC,
};
use umzi_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaEvent, CudaGraphExec, CudaModule, CudaRuntime,
    CudaStream, CudnnBackendPlan, CudnnConvGraph, CudnnConvRun, CudnnDescriptor, CudnnHandleGuard,
    DeviceBuffer, PrimaryContext, bind_conv_variant, check_cudnn, device_used_bytes,
    device_vram_info, drain_failure, finalize_cudnn_plan_json, float_to_half,
    hash_plan_environment, launch_kernel, memcpy_d_to_d_async, memset_d8_async, memset_d16_async,
    require_device_memory, run_cudnn_backend_plan, time_cudnn_backend_plan,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;
use crate::session::{CacheStatus, MemoryInfo, SessionInfo, SessionOptions};

const SCALE: i32 = 2;
const CONTEXT_PIXELS: i32 = 2;
const FEATURES: i32 = 48;
const HALF_VALUES: usize = 1 << 16;
const TABLE_BYTES: usize = 2 * HALF_VALUES * std::mem::size_of::<u16>();
const FUSED_PLAN_SCHEMA: u32 = 1;
const FUSED_PLAN_FILE_LIMIT: usize = 256 * 1024;
const CONFIGURATION: [u32; 8] = [
    3,
    3,
    SCALE as u32,
    CONTEXT_PIXELS as u32,
    FEATURES as u32,
    2,
    3,
    1,
];

const RGB_OFFSET: usize = 0;
const SAVED_OFFSET: usize = 16;
const STATE_OFFSET: usize = SAVED_OFFSET + FEATURES as usize;
const ACTIVATED_OFFSET: usize = STATE_OFFSET + FEATURES as usize;
const PROJECTION_OFFSET: usize = ACTIVATED_OFFSET + FEATURES as usize;
const ARENA_CHANNELS: usize = PROJECTION_OFFSET + 2 * (FEATURES as usize);

const BUFFER_OFFSETS: [usize; 8] = [
    ACTIVATED_OFFSET,  // RgbInput
    RGB_OFFSET,        // RgbSkip
    SAVED_OFFSET,      // Saved
    STATE_OFFSET,      // State
    PROJECTION_OFFSET, // Hidden
    ACTIVATED_OFFSET,  // Activated
    PROJECTION_OFFSET, // Projection
    SAVED_OFFSET,      // Joined
];

#[derive(Clone, Copy)]
enum Buffer {
    RgbInput = 0,
    RgbSkip = 1,
    Saved = 2,
    State = 3,
    Hidden = 4,
    Activated = 5,
    Projection = 6,
    Joined = 7,
}

#[derive(Clone, Copy)]
enum KernelFn {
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

const KERNEL_NAMES: [&str; 13] = [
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

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct SmosrShape {
    n: i32,
    h: i32,
    w: i32,
}

impl SmosrShape {
    const fn pixels(self) -> usize {
        (self.n as usize) * (self.h as usize) * (self.w as usize)
    }

    const fn nchw(self) -> Shape {
        Shape::nchw(self.n as u32, 3, self.h as u32, self.w as u32)
    }

    const fn padded(self) -> Self {
        Self {
            n: self.n,
            h: self.h + 2 * CONTEXT_PIXELS,
            w: self.w + 2 * CONTEXT_PIXELS,
        }
    }
}

fn checked_shape(input: Shape) -> Result<SmosrShape> {
    let d = input.dimensions;
    let n = u64::from(d[0]);
    let h = u64::from(d[2]);
    let w = u64::from(d[3]);
    let max_pixels = (i32::MAX / (2 * FEATURES)) as u64;
    if input.rank != 4
        || n == 0
        || d[1] != 3
        || h <= CONTEXT_PIXELS as u64
        || w <= CONTEXT_PIXELS as u64
        || n > i32::MAX as u64
        || h > (i32::MAX / 2) as u64
        || w > (i32::MAX / 2) as u64
        || (h + 4) * (w + 4) > max_pixels / n
    {
        return Err(InferError::InvalidArgument(
            "SMoSR expects a supported NCHW RGB shape with height and width at least 3".into(),
        ));
    }
    Ok(SmosrShape {
        n: n as i32,
        h: h as i32,
        w: w as i32,
    })
}

#[derive(Clone, Copy, Default)]
struct Filter {
    cin: i32,
    cout: i32,
    k: i32,
    weight: usize,
    bias: usize,
}

impl Filter {
    const fn elements(self) -> usize {
        (self.cin as usize) * (self.cout as usize) * (self.k as usize) * (self.k as usize)
    }
}

#[derive(Clone)]
struct Network {
    rgb: Filter,
    first_skip: Filter,
    blocks: [[Filter; 3]; 6],
    end: Filter,
    tail: Filter,
    bytes: usize,
}

impl Network {
    fn new(element_bytes: usize) -> Self {
        let mut net = Self {
            rgb: Filter {
                cin: 8,
                cout: 16,
                k: 1,
                ..Default::default()
            },
            first_skip: Filter {
                cin: 8,
                cout: FEATURES,
                k: 1,
                ..Default::default()
            },
            blocks: [[Filter::default(); 3]; 6],
            end: Filter {
                cin: FEATURES,
                cout: FEATURES,
                k: 3,
                ..Default::default()
            },
            tail: Filter {
                cin: 64,
                cout: 16,
                k: 3,
                ..Default::default()
            },
            bytes: 0,
        };
        let mut pack = |f: &mut Filter| {
            f.weight = (net.bytes + 255) & !255;
            let end = f.weight + f.elements() * element_bytes;
            f.bias = (end + 255) & !255;
            net.bytes = f.bias + (f.cout as usize) * std::mem::size_of::<f32>();
        };
        pack(&mut net.rgb);
        pack(&mut net.first_skip);
        for (i, block) in net.blocks.iter_mut().enumerate() {
            let cin0 = if i != 0 { FEATURES } else { 8 };
            *block = [
                Filter {
                    cin: cin0,
                    cout: FEATURES,
                    k: 3,
                    ..Default::default()
                },
                Filter {
                    cin: FEATURES,
                    cout: FEATURES,
                    k: 3,
                    ..Default::default()
                },
                Filter {
                    cin: FEATURES,
                    cout: 2 * FEATURES,
                    k: 3,
                    ..Default::default()
                },
            ];
            for filter in block.iter_mut() {
                pack(filter);
            }
        }
        pack(&mut net.end);
        pack(&mut net.tail);
        net
    }

    fn device_weights(&self, source: &Network, data: &[u8], fp32: bool) -> Result<Vec<u8>> {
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

struct SharedResources {
    primary: PrimaryContext,
    _module: CudaModule,
    _cudnn: CudnnHandleGuard,
    weights: DeviceBuffer,
    functions: [CUfunction; 13],
}

unsafe impl Send for SharedResources {}
unsafe impl Sync for SharedResources {}

pub struct SmosrSession {
    shared: Arc<SharedResources>,
    cudnn: Option<CudnnHandleGuard>,
    stream: CudaStream,
    complete: CudaEvent,
    timing: Option<[CudaEvent; 2]>,
    net: Network,
    fp16: bool,
    fp32: bool,
    graph: bool,
    pending: bool,
    executable: Option<CudaGraphExec>,
    arena: DeviceBuffer,
    stage_in: DeviceBuffer,
    stage_out: DeviceBuffer,
    workspace: DeviceBuffer,
    buffers: [CUdeviceptr; 8],
    shape: SmosrShape,
    activation_bytes: usize,
    workspace_bytes: usize,
    tune_convolutions: bool,
    fp16_accumulation: bool,
    fuse_silu: bool,
    cache_dir: Option<PathBuf>,
    cache_environment: Digest,
    cache_status: CacheStatus,
    cache_diagnostic: String,
    warnings: Vec<String>,
    timed_candidates: i64,
    setup_ms: [f64; 4],
    device_used: [u64; 4],
    plans: BTreeMap<[i32; 4], CudnnBackendPlan>,
    variants: HashMap<[CUdeviceptr; 3], CudnnDescriptor>,
}

unsafe impl Send for SmosrSession {}

impl SmosrSession {
    pub fn open(package: &ModelPackage, options: &SessionOptions) -> Result<Self> {
        if package.schema != 1 && package.schema != 2 {
            return Err(InferError::InvalidArgument(
                "Unsupported SMoSR model payload version".into(),
            ));
        }
        let fp16 = options.precision == Precision::Fp16;
        let fp32 = options.precision == Precision::Fp32;
        if fp32 && package.schema == 1 {
            return Err(InferError::InvalidArgument(
                "SMoSR FP32 requires a schema 2 package. Export the checkpoint again.".into(),
            ));
        }
        let source = Network::new(if package.schema == 1 { 2 } else { 4 });
        let net = Network::new(if fp32 { 4 } else { 2 });

        let mut arch = BinaryReader::new(package.section(1));
        for expected in CONFIGURATION {
            if arch.read_u32()? != expected {
                return Err(InferError::InvalidArgument(
                    "Unsupported SMoSR architecture".into(),
                ));
            }
        }
        let data = package.section(3);
        if !arch.is_empty()
            || !package.section(2).is_empty()
            || package.section(4).len() != 32
            || data.len() != source.bytes
        {
            return Err(InferError::InvalidArgument(
                "Invalid SMoSR metadata or weights".into(),
            ));
        }

        let mut tune_convolutions = false;
        let mut fp16_accumulation = false;
        let mut fuse_silu = false;
        let mut tune_set = false;
        let mut acc_set = false;
        let mut fuse_set = false;
        for (name, &value) in &options.kernel_options {
            if value != 0 && value != 1 {
                return Err(InferError::InvalidArgument(
                    "SMoSR kernel options require a value of 0 or 1".into(),
                ));
            }
            match name.as_str() {
                "tune_convolutions" if !tune_set => {
                    tune_convolutions = value != 0;
                    tune_set = true;
                }
                "fp16_accumulation" if !acc_set => {
                    fp16_accumulation = value != 0;
                    acc_set = true;
                }
                "fuse_silu" if !fuse_set => {
                    fuse_silu = value != 0;
                    fuse_set = true;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Invalid or duplicate SMoSR kernel option: {name}"
                    )));
                }
            }
        }

        let mut warnings = Vec::new();
        if fp32 && tune_convolutions {
            warnings
                .push("Disabled SMoSR tune_convolutions: requires mixed or FP16 precision".into());
            tune_convolutions = false;
        }
        if (fp16 || fp32) && fp16_accumulation {
            warnings.push("Disabled SMoSR fp16_accumulation: requires mixed precision".into());
            fp16_accumulation = false;
        }
        if fuse_silu && fp32 {
            warnings.push("Disabled SMoSR fuse_silu: requires mixed or FP16 precision".into());
            fuse_silu = false;
        }

        let primary = PrimaryContext::retain(options.device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = kernel_images(ModelFamily::SMoSR);
        let (module, image) = primary.load_kernel_module(cubins, ptx)?;
        let mut functions = [CUfunction::NULL; 13];
        for (idx, name) in KERNEL_NAMES.iter().enumerate() {
            functions[idx] = module.function(name)?;
        }

        let mut cache_dir = None;
        let mut cache_environment = [0u8; 32];
        let mut cache_status = CacheStatus::Disabled;
        let mut cache_diagnostic = String::new();
        if (fuse_silu || tune_convolutions)
            && let Some(dir) = &options.cache_dir
        {
            match std::path::absolute(dir).and_then(|abs| {
                std::fs::create_dir_all(&abs)?;
                Ok(abs)
            }) {
                Ok(abs) => match hash_plan_environment(
                    ModelFamily::SMoSR.id(),
                    FUSED_PLAN_SCHEMA,
                    &package.digest,
                    image,
                    primary.device,
                ) {
                    Ok(env_hash) => {
                        cache_dir = Some(abs);
                        cache_environment = env_hash;
                        cache_status = CacheStatus::Miss;
                    }
                    Err(e) => {
                        cache_status = CacheStatus::Unavailable;
                        cache_diagnostic = e.to_string();
                    }
                },
                Err(e) => {
                    cache_status = CacheStatus::Unavailable;
                    cache_diagnostic = e.to_string();
                }
            }
        }

        let stream = CudaStream::new_non_blocking(primary.context)?;
        let complete = CudaEvent::new(primary.context, true)?;
        let timing = if tune_convolutions || fuse_silu {
            Some([
                CudaEvent::new(primary.context, false)?,
                CudaEvent::new(primary.context, false)?,
            ])
        } else {
            None
        };
        let cudnn_guard = CudnnHandleGuard::create()?;

        let persistent_bytes = net.bytes
            + if fp16 { TABLE_BYTES } else { 0 }
            + if fuse_silu && fp16 {
                net.blocks.len() * 2 * (FEATURES as usize) * 2
            } else {
                0
            };
        let weights =
            DeviceBuffer::alloc_unchecked(primary.context, persistent_bytes, "SMoSR weights")?;
        if package.schema == 2 {
            let packed = net.device_weights(&source, data, fp32)?;
            weights.upload(&packed)?;
        } else {
            weights.upload(data)?;
        }

        if fuse_silu && fp16 {
            let mut biases = Vec::with_capacity(source.blocks.len() * 2 * (FEATURES as usize) * 2);
            for block in &source.blocks {
                for conv in &block[..2] {
                    for i in 0..(FEATURES as usize) {
                        let off = conv.bias + i * 4;
                        let val = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                        biases.extend_from_slice(&float_to_half(val).to_le_bytes());
                    }
                }
            }
            let offset = net.bytes + TABLE_BYTES;
            weights.upload_at(offset, &biases)?;
        }

        if fp16 {
            let mut table_ptr = weights.as_ptr() + net.bytes as u64;
            let threads = 256u32;
            let blocks = (HALF_VALUES as u32).div_ceil(threads);
            let mut params = [(&mut table_ptr as *mut CUdeviceptr).cast()];
            launch_kernel(
                functions[KernelFn::InitActivations as usize],
                stream.raw(),
                (blocks, 1, 1),
                (threads, 1, 1),
                0,
                &mut params,
            )?;
            stream.synchronize()?;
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
            timing,
            net,
            fp16,
            fp32,
            graph: options.enable_cuda_graph,
            pending: false,
            executable: None,
            arena: DeviceBuffer::empty(context),
            stage_in: DeviceBuffer::empty(context),
            stage_out: DeviceBuffer::empty(context),
            workspace: DeviceBuffer::empty(context),
            buffers: [0; 8],
            shape: SmosrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            tune_convolutions,
            fp16_accumulation,
            fuse_silu,
            cache_dir,
            cache_environment,
            cache_status,
            cache_diagnostic,
            warnings,
            timed_candidates: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        })
    }

    fn cudnn_raw(&self) -> umzi_cuda::sys::cudnn::CudnnHandle {
        self.cudnn.as_ref().unwrap_or(&self.shared._cudnn).raw()
    }

    const fn rgb_bytes(&self, shape: SmosrShape) -> usize {
        shape.pixels() * 3 * if self.fp16 { 2 } else { 4 }
    }

    const fn persistent_bytes(&self) -> usize {
        self.net.bytes
            + if self.fp16 { TABLE_BYTES } else { 0 }
            + if self.fuse_silu && self.fp16 {
                self.net.blocks.len() * 2 * (FEATURES as usize) * 2
            } else {
                0
            }
    }

    fn fused_bias(&self, block: usize, convolution: usize) -> CUdeviceptr {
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
        let ctx = self.shared.primary.context;
        self.arena = DeviceBuffer::empty(ctx);
        self.stage_in = DeviceBuffer::empty(ctx);
        self.stage_out = DeviceBuffer::empty(ctx);
        self.workspace = DeviceBuffer::empty(ctx);
        self.buffers = [0; 8];
        self.shape = SmosrShape::default();
        self.activation_bytes = 0;
        self.workspace_bytes = 0;
        self.timed_candidates = 0;
        self.setup_ms = [0.0; 4];
        self.device_used = [0; 4];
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
        require_device_memory(needed, "SMoSR staging buffers", self.shared.primary.device)?;
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        if self.stage_out.is_empty() {
            self.stage_out = DeviceBuffer::alloc(ctx, dev, out_bytes, "SMoSR staging output")?;
        }
        if self.stage_in.is_empty() {
            self.stage_in = DeviceBuffer::alloc(ctx, dev, bytes, "SMoSR staging input")?;
        }
        Ok(())
    }

    fn load_cached_plan(
        &mut self,
        path: &std::path::Path,
        digest: &Digest,
        filter: Filter,
        limit: usize,
        bias: CUdeviceptr,
    ) -> Option<(CudnnDescriptor, usize)> {
        if !path.exists() {
            if self.cache_status == CacheStatus::Hit {
                self.cache_status = CacheStatus::Miss;
            }
            return None;
        }
        let payload = match PlanCacheFile::read(
            path,
            ModelFamily::SMoSR.id(),
            FUSED_PLAN_SCHEMA,
            digest,
            FUSED_PLAN_FILE_LIMIT,
        ) {
            Ok(p) => p,
            Err(umzi_common::CommonError::Io(e)) => {
                self.cache_status = CacheStatus::Unavailable;
                self.cache_diagnostic = e.to_string();
                return None;
            }
            Err(e) => {
                self.cache_status = CacheStatus::Rebuilt;
                self.cache_diagnostic = e.to_string();
                return None;
            }
        };
        let Ok(json) = std::str::from_utf8(&payload) else {
            self.cache_status = CacheStatus::Rebuilt;
            self.cache_diagnostic = "Invalid cached SMoSR plan JSON".into();
            return None;
        };
        let Some((plan, workspace)) = finalize_cudnn_plan_json(self.cudnn_raw(), json, limit)
        else {
            self.cache_status = CacheStatus::Rebuilt;
            self.cache_diagnostic =
                "Cached SMoSR plan could not be finalized within workspace limit".into();
            return None;
        };
        let mut scratch = DeviceBuffer::empty(self.shared.primary.context);
        let ok = run_cudnn_backend_plan(
            &CudnnConvRun {
                cudnn: self.cudnn_raw(),
                stream: self.stream.raw(),
                input: self.buffers[Buffer::Activated as usize],
                weight: self.shared.weights.as_ptr() + filter.weight as u64,
                output: self.buffers[Buffer::Projection as usize],
                bias,
            },
            &plan,
            workspace,
            &mut scratch,
        )
        .unwrap_or(false);
        if !ok {
            self.cache_status = CacheStatus::Rebuilt;
            self.cache_diagnostic = "Cached SMoSR plan did not execute".into();
            return None;
        }
        Some((plan, workspace))
    }

    fn prepare_plan(
        &mut self,
        filter: Filter,
        padded: SmosrShape,
        limit: usize,
        bias: CUdeviceptr,
    ) -> Result<()> {
        let key = [filter.cin, filter.cout, filter.k, i32::from(bias != 0)];
        if self.plans.contains_key(&key) {
            return Ok(());
        }
        let tuned_unfused =
            bias == 0 && self.tune_convolutions && filter.cin == FEATURES && filter.k == 3;
        let plan_limit = if bias != 0 { 0 } else { limit };
        let mut cache_path = None;
        let mut cache_key = [0u8; 32];

        if (bias != 0 || tuned_unfused)
            && self.cache_status != CacheStatus::Unavailable
            && let Some(dir) = self.cache_dir.clone()
        {
            let mut hasher = Sha256::new();
            hasher.update(self.cache_environment);
            for v in [
                padded.n,
                padded.h,
                padded.w,
                filter.cin,
                filter.cout,
                filter.k,
            ] {
                hasher.update(v.to_le_bytes());
            }
            if !self.fp16 {
                hasher.update(i32::from(self.fp16_accumulation).to_le_bytes());
            }
            cache_key = hasher.finalize().into();
            let path = plan_path(
                dir,
                if bias != 0 {
                    "smosr-silu"
                } else {
                    "smosr-conv"
                },
                &cache_key,
            );
            if let Some((plan, workspace)) =
                self.load_cached_plan(&path, &cache_key, filter, plan_limit, bias)
            {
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
            cache_path = Some(path);
        }

        let body_accumulates_in_fp16 =
            self.fp16_accumulation && filter.cin == FEATURES && filter.k == 3;
        let graph = CudnnConvGraph::new(
            self.cudnn_raw(),
            &ConvGraphSpec {
                shape: ConvShape {
                    n: padded.n,
                    h: padded.h,
                    w: padded.w,
                    cin: filter.cin,
                    cout: filter.cout,
                    kh: filter.k,
                    kw: filter.k,
                },
                groups: 1,
                io_type: if self.fp32 {
                    CUDNN_DATA_FLOAT
                } else {
                    CUDNN_DATA_HALF
                },
                fp16_compute: self.fp16 || body_accumulates_in_fp16,
                layout: if self.fp32 {
                    CUDNN_TENSOR_NCHW
                } else {
                    CUDNN_TENSOR_NHWC
                },
                fused_silu: bias != 0,
                float_silu_bias: !self.fp16,
            },
        )?;

        let mut tune = bias != 0 || tuned_unfused;
        let mut candidates = if tune {
            let max_candidates = if bias == 0 && filter.cout == 2 * FEATURES {
                4
            } else {
                0
            };
            let found = graph.candidates_matching(
                self.cudnn_raw(),
                0,
                max_candidates,
                |_, _| true,
                true,
            )?;
            if found.is_empty() && bias == 0 {
                tune = false;
                graph.candidates(self.cudnn_raw(), limit, true, false)?
            } else {
                found
            }
        } else {
            graph.candidates(self.cudnn_raw(), limit, true, false)?
        };

        let selected = if tune {
            let timing = self
                .timing
                .as_ref()
                .ok_or_else(|| InferError::InvalidArgument("Missing SMoSR timing events".into()))?;
            let mut scratch = DeviceBuffer::empty(self.shared.primary.context);
            let mut fastest = f32::INFINITY;
            let mut best_idx = candidates.len();
            for (i, cand) in candidates.iter().enumerate() {
                let elapsed = time_cudnn_backend_plan(
                    &CudnnConvRun {
                        cudnn: self.cudnn_raw(),
                        stream: self.stream.raw(),
                        input: self.buffers[Buffer::Activated as usize],
                        weight: self.shared.weights.as_ptr() + filter.weight as u64,
                        output: self.buffers[Buffer::Projection as usize],
                        bias,
                    },
                    timing,
                    &cand.plan,
                    cand.workspace,
                    &mut scratch,
                    fastest,
                )?;
                self.timed_candidates += 1;
                if elapsed < fastest {
                    fastest = elapsed;
                    best_idx = i;
                }
            }
            best_idx
        } else {
            0
        };

        if selected >= candidates.len() {
            if bias != 0 {
                return Ok(());
            }
            return Err(InferError::InvalidArgument(format!(
                "No cuDNN SMoSR plan for {} to {} channels, kernel {}",
                filter.cin, filter.cout, filter.k
            )));
        }

        let chosen = candidates.swap_remove(selected);
        if self.cache_status != CacheStatus::Unavailable
            && let Some(path) = cache_path
        {
            match CudnnConvGraph::plan_json(&chosen.plan) {
                Some(json) if !json.is_empty() => {
                    if let Err(e) = PlanCacheFile::write(
                        &path,
                        ModelFamily::SMoSR.id(),
                        FUSED_PLAN_SCHEMA,
                        &cache_key,
                        json.as_bytes(),
                        FUSED_PLAN_FILE_LIMIT,
                    ) {
                        self.cache_status = CacheStatus::Unavailable;
                        self.cache_diagnostic = e.to_string();
                    }
                }
                _ => {
                    self.cache_status = CacheStatus::Unavailable;
                    self.cache_diagnostic = "Could not serialize SMoSR fused plan".into();
                }
            }
        }

        self.workspace_bytes = self.workspace_bytes.max(chosen.workspace);
        self.plans.insert(
            key,
            CudnnBackendPlan {
                graph: Some(graph),
                plan: chosen.plan,
                workspace: chosen.workspace,
            },
        );
        Ok(())
    }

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

    fn conv(
        &mut self,
        out: CUdeviceptr,
        input: CUdeviceptr,
        filter: Filter,
        bias: CUdeviceptr,
    ) -> Result<bool> {
        let fused_key = [filter.cin, filter.cout, filter.k, 1];
        let unfused_key = [filter.cin, filter.cout, filter.k, 0];
        let (activated, plan_raw) = if bias != 0
            && let Some(p) = self.plans.get(&fused_key)
        {
            (true, p.plan.raw())
        } else {
            let p = self.plans.get(&unfused_key).ok_or_else(|| {
                InferError::InvalidArgument("Missing prepared SMoSR convolution plan".into())
            })?;
            (false, p.plan.raw())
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
        let variant_raw = self.variants[&key].raw();
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.backend_execute)(self.cudnn_raw(), plan_raw, variant_raw) },
            "cudnnBackendExecute",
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

    fn forward(&mut self, input: CUdeviceptr, output: CUdeviceptr, target: CUstream) -> Result<()> {
        let padded = self.shape.padded();
        let mut area = padded.h * padded.w;
        let pixels = padded.pixels();
        let elements = pixels * (FEATURES as usize);
        let mut elements_i32 = elements as i32;
        let mut pairs = elements_i32 / 2;
        let mut table = if self.fp16 {
            self.shared.weights.as_ptr() + self.net.bytes as u64
        } else {
            0
        };
        let w_base = self.shared.weights.as_ptr();

        let mut h_in = self.shape.h;
        let mut w_in = self.shape.w;
        let mut pack_count = (pixels * 8) as i32;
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
            let mut concat_count = (pixels * 64) as i32;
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
            let mut concat_count = (pixels * 32) as i32;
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
        let mut shuffle_count =
            (self.shape.pixels() * 3 * (SCALE as usize) * (SCALE as usize)) as i32;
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

    fn prepare_inner(&mut self, requested: SmosrShape) -> Result<()> {
        if self.shape == requested {
            return Ok(());
        }
        self.wait()?;
        self.release_shape();

        let padded = requested.padded();
        let t0 = Instant::now();
        self.device_used[0] = device_used_bytes()?;
        let lane_bytes = padded.pixels() * if self.fp32 { 4 } else { 2 };
        self.activation_bytes = lane_bytes * ARENA_CHANNELS;
        let stage_bytes = if self.graph {
            self.rgb_bytes(requested) * (1 + (SCALE as usize) * (SCALE as usize))
        } else {
            0
        };
        let ctx = self.shared.primary.context;
        let dev = self.shared.primary.device;
        require_device_memory(
            self.activation_bytes + stage_bytes,
            "SMoSR shape buffers",
            dev,
        )?;
        self.arena = DeviceBuffer::alloc_unchecked(ctx, self.activation_bytes, "SMoSR arena")?;
        for (i, &off) in BUFFER_OFFSETS.iter().enumerate() {
            self.buffers[i] = self.arena.as_ptr() + (lane_bytes * off) as u64;
        }
        self.device_used[1] = device_used_bytes()?;
        self.setup_ms[0] = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let available = device_vram_info(dev)?.free_bytes;
        let limit = (available / 2).min(256usize << 20);
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.set_stream)(self.cudnn_raw(), self.stream.raw()) },
            "cudnnSetStream",
        )?;
        if self.cache_dir.is_some() && self.cache_status != CacheStatus::Unavailable {
            self.cache_status = CacheStatus::Hit;
            self.cache_diagnostic.clear();
        }
        if self.tune_convolutions || self.fuse_silu {
            memset_d16_async(
                self.buffers[Buffer::Activated as usize],
                0x3400,
                padded.pixels() * (FEATURES as usize),
                self.stream.raw(),
            )?;
        }
        self.prepare_plan(self.net.rgb, padded, limit, 0)?;
        self.prepare_plan(self.net.first_skip, padded, limit, 0)?;
        let blocks = self.net.blocks;
        for block in &blocks {
            for &filter in block {
                self.prepare_plan(filter, padded, limit, 0)?;
            }
        }
        if self.fuse_silu {
            self.prepare_plan(self.net.blocks[0][0], padded, 0, self.fused_bias(0, 0))?;
            self.prepare_plan(self.net.blocks[0][1], padded, 0, self.fused_bias(0, 1))?;
        }
        self.prepare_plan(self.net.end, padded, limit, 0)?;
        self.prepare_plan(self.net.tail, padded, limit, 0)?;
        if self.workspace_bytes > 0 {
            self.workspace =
                DeviceBuffer::alloc(ctx, dev, self.workspace_bytes, "SMoSR workspace")?;
        }
        self.device_used[2] = device_used_bytes()?;
        self.setup_ms[1] = t1.elapsed().as_secs_f64() * 1000.0;

        self.shape = requested;
        if self.graph {
            let t2 = Instant::now();
            self.ensure_staging()?;
            let in_bytes = self.rgb_bytes(requested);
            memset_d8_async(self.stage_in.as_ptr(), 0, in_bytes, self.stream.raw())?;
            let st_in = self.stage_in.as_ptr();
            let st_out = self.stage_out.as_ptr();
            let stream_raw = self.stream.raw();
            self.forward(st_in, st_out, stream_raw)?;
            self.stream.synchronize()?;
            self.setup_ms[2] = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            // Capture graph into `executable`.
            let stream_raw = self.stream.raw();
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

    fn prepare_with_fallback(&mut self, requested: SmosrShape) -> Result<()> {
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
                if !self.fuse_silu {
                    return Err(err);
                }
                self.fuse_silu = false;
                self.warnings
                    .push(format!("Disabled SMoSR fuse_silu: {err}"));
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
        let api = CudaRuntime::cudnn()?;
        check_cudnn(
            unsafe { (api.set_stream)(self.cudnn_raw(), target) },
            "cudnnSetStream",
        )?;
        self.forward(input, output, target)
    }

    fn fusing(&self) -> bool {
        self.fuse_silu && (self.plans.is_empty() || self.plans.keys().any(|k| k[3] != 0))
    }
}

impl Drop for SmosrSession {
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

impl KernelSession for SmosrSession {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            kernel: "smosr",
            scale: SCALE as u32,
            context: 0,
        }
    }

    fn tiling_constraints(&self) -> TilingConstraints {
        TilingConstraints {
            alignment: 1,
            minimum: 3,
            internal_border: 4,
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
        io.output.shape = SmosrShape {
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
        let lane_bytes = (padded.pixels() as u64) * if self.fp32 { 4 } else { 2 };
        let workspace = if self.shape == input {
            self.workspace_bytes as u64
        } else {
            ((vram.free_bytes / 2).min(256usize << 20)) as u64
        };
        let io_bytes = if self.graph {
            (self.rgb_bytes(input) * (1 + (SCALE as usize) * (SCALE as usize))) as u64
        } else {
            0
        };
        Ok(MemoryInfo {
            buffer_bytes: [
                self.persistent_bytes() as u64,
                lane_bytes * (ARENA_CHANNELS as u64),
                workspace,
                io_bytes,
            ],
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
        SessionInfo {
            cache_status: self.cache_status,
            prepared_input: (self.shape.n != 0).then(|| self.shape.padded().nchw()),
            buffer_bytes: [
                self.persistent_bytes() as u64,
                if self.shape.n != 0 {
                    self.activation_bytes as u64
                } else {
                    0
                },
                if self.shape.n != 0 {
                    self.workspace_bytes as u64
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
        &self.cache_diagnostic
    }

    fn kernel_message(&self) -> String {
        let base = if self.fusing() && self.fp16_accumulation {
            "SMoSR NHWC mixed precision with FP16 body accumulation and convolution and SiLU fusion"
        } else if self.fusing() && !self.fp16 {
            "SMoSR NHWC mixed precision with convolution and SiLU fusion"
        } else if self.fp16_accumulation {
            "SMoSR NHWC mixed precision with FP16 accumulation in body convolutions"
        } else if self.fusing() {
            "SMoSR NHWC FP16 with convolution and SiLU fusion"
        } else if self.fp32 {
            "SMoSR NCHW FP32"
        } else if self.fp16 {
            "SMoSR NHWC FP16"
        } else {
            "SMoSR NHWC mixed precision"
        };
        if self.warnings.is_empty() {
            base.to_string()
        } else {
            format!("{base}; {}", self.warnings.join("; "))
        }
    }

    fn diagnostics(&self) -> Vec<(&'static str, i64)> {
        let mut out = vec![("timed_candidates", self.timed_candidates)];
        if self.fuse_silu {
            let count = self.plans.keys().filter(|k| k[3] != 0).count() as i64;
            out.push(("fused_silu_shapes", count));
        }
        out
    }

    fn clone_shared(&self) -> Option<Box<dyn KernelSession>> {
        let _scope = self.shared.primary.scope().ok()?;
        let ctx = self.shared.primary.context;
        let cudnn = CudnnHandleGuard::create().ok()?;
        let stream = CudaStream::new_non_blocking(ctx).ok()?;
        let complete = CudaEvent::new(ctx, true).ok()?;
        let timing = if self.tune_convolutions || self.fuse_silu {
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
            timing,
            net: self.net.clone(),
            fp16: self.fp16,
            fp32: self.fp32,
            graph: self.graph,
            pending: false,
            executable: None,
            arena: DeviceBuffer::empty(ctx),
            stage_in: DeviceBuffer::empty(ctx),
            stage_out: DeviceBuffer::empty(ctx),
            workspace: DeviceBuffer::empty(ctx),
            buffers: [0; 8],
            shape: SmosrShape::default(),
            activation_bytes: 0,
            workspace_bytes: 0,
            tune_convolutions: self.tune_convolutions,
            fp16_accumulation: self.fp16_accumulation,
            fuse_silu: self.fuse_silu,
            cache_dir: self.cache_dir.clone(),
            cache_environment: self.cache_environment,
            cache_status: self.cache_status,
            cache_diagnostic: self.cache_diagnostic.clone(),
            warnings: self.warnings.clone(),
            timed_candidates: 0,
            setup_ms: [0.0; 4],
            device_used: [0; 4],
            plans: BTreeMap::new(),
            variants: HashMap::new(),
        }))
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
