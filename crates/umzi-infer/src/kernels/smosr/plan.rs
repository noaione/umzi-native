//! cuDNN plan building, tuning, `.umplan` cache load/store and per-shape preparation.

use std::time::Instant;

use sha2::{Digest as Sha2Digest, Sha256};
use umzi_common::plan_cache::{PlanCacheFile, plan_path};
use umzi_common::{Digest, ModelFamily};
use umzi_cuda::cudnn_set_stream;
use umzi_cuda::sys::cuda::CUdeviceptr;
use umzi_cuda::sys::cudnn::{
    CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC,
};
use umzi_cuda::{
    ConvGraphSpec, ConvShape, CudaError, CudaGraphExec, CudnnBackendPlan, CudnnConvGraph,
    CudnnConvRun, CudnnDescriptor, DeviceBuffer, SiluFusion, device_used_bytes, device_vram_info,
    finalize_cudnn_plan_json, memset_d8_async, memset_d16_async, require_device_memory,
    run_cudnn_backend_plan, time_cudnn_backend_plan,
};

use super::memory::{ARENA_CHANNELS, BUFFER_OFFSETS, Buffer, SmosrShape};
use super::network::Filter;
use super::{FEATURES, FUSED_PLAN_FILE_LIMIT, FUSED_PLAN_SCHEMA, SCALE, SmosrSession};
use crate::error::{InferError, Result};
use crate::session::CacheStatus;

impl SmosrSession {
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
                silu: if bias != 0 {
                    SiluFusion::WithBias {
                        float_bias: !self.fp16,
                    }
                } else {
                    SiluFusion::None
                },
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
        cudnn_set_stream(self.cudnn_raw(), self.stream.raw())?;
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
            let exec = CudaGraphExec::capture(ctx, stream_raw, || {
                self.forward(st_in, st_out, stream_raw)
                    .map_err(|e| CudaError::Unsupported(e.to_string()))
            })?;
            self.executable = Some(exec);
            self.setup_ms[3] = t3.elapsed().as_secs_f64() * 1000.0;
        }
        self.device_used[3] = device_used_bytes()?;
        Ok(())
    }

    pub(super) fn prepare_with_fallback(&mut self, requested: SmosrShape) -> Result<()> {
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
}
