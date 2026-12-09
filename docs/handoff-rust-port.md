# Rust Port Handoff

Branch: `crabby`
Plan: [rust-port-plan.md](rust-port-plan.md)

## Current State

The Cargo workspace is scaffolded at the repository root (`Cargo.toml`, `crates/`), keeping all CUDA `.cu`/`.cuh` sources in `native/` and keeping the Python checkpoint exporter (`src/umzi_native/exporter/`) in Python.

### What is implemented

1. **`crates/umzi-common`** (complete for current scope)
   - `package.rs`: `UMZINPKG` (`.ummodel`) reader & SHA-256 checksum verifier (`sha2`).
   - `plan_cache.rs`: `UMZIPLAN` (`.umplan`) reader/writer using `tempfile` atomic persist.
   - `model.rs`: `ModelFamily` (1–7), `Precision`, `Dtype`, `Shape`, `TensorDesc`, `IoDesc`, `ModelInfo`, `GateRV3Op`.
   - `tiling.rs`: `TilingOptions`, `TilingConstraints`, `TileGroup`, `TilePlan`, `tile_count`, `align_tile`, `even_tile_size`, `plan_tiles`.
   - `binary.rs` & `error.rs`: `BinaryReader`, `CommonError`.

2. **`crates/umzi-cuda`** (NVRTC + Driver + cuDNN 9 Backend Graph ready; cuBLASLt/cuFFT/legacy-conv safe wrappers pending)
   - `build.rs`: Discovers CUDA 13 (`UMZI_CUDA_ROOT` → `python` `nvidia.cu13` → `CUDA_PATH` / `/usr/local/cuda*`) and NVRTC (`UMZI_NVRTC_ROOT` → same roots), compiles `native/kernels/*/kernels.cu` + `native/tiling/kernels.cu` via NVRTC into `$OUT_DIR/kernels/*.cubin` + `compute_86.ptx`, and emits `$OUT_DIR/embedded_kernels.rs` using `include_bytes!()`. Supports `UMZI_CUDA_ARCHES` and `UMZI_SKIP_NVRTC=1`.
   - `sys/`: Raw FFI definitions and constants for CUDA Driver (`cuda.rs`), cuBLASLt 13 (`cublaslt.rs`), cuDNN 9 legacy + Backend Graph API (`cudnn.rs`), cuFFT 12 (`cufft.rs`), and NVML (`nvml.rs`).
   - `loader.rs`: `libloading`-based dynamic loader (`CudaRuntime`, `load_cuda_libraries`) checking already-loaded modules (`GetModuleHandleW` / `dlopen(..., RTLD_NOLOAD)`) before loading explicit directories (with `cudnn_graph*` loaded first).
   - `context.rs` & `memory.rs`: `PrimaryContext`, `ContextScope`, `CudaModule`, `CudaStream`, `CudaEvent`, `CudaGraphExec`, `launch_kernel`, `drain_failure`, `hash_driver_version`, `hash_plan_environment`, `DeviceBuffer`, `PinnedBuffer`, `device_used_bytes`, `device_vram_info`, `require_device_memory`, `float_to_half`, async `memcpy`/`memset` helpers.
   - `cudnn_graph.rs`: `CudnnHandleGuard`, `CudnnDescriptor`, `CudnnConvGraph`, `CudnnBackendPlan`, `bind_conv_variant`, `run_cudnn_backend_plan`, `time_cudnn_backend_plan`, `finalize_cudnn_plan_json`.

3. **`crates/umzi-infer`** (`InferenceSession` + `smosr` ported; `tiler.rs` and 6 kernels remaining)
   - `session.rs` & `kernel.rs`: `InferenceSession`, `SessionOptions`, `SessionInfo`, `MemoryInfo`, `CacheStatus`, `KernelSession` trait.
   - `kernels/smosr.rs`: Full 1:1 port of `native/kernels/smosr/runner.cpp` (schema 1 & 2, FP32/mixed/FP16, `tune_convolutions`, `fp16_accumulation`, `fuse_silu` + fallback, `.umplan` caching, CUDA Graph capture/replay, `clone_shared`, diagnostics).
   - `kernels/mod.rs`: Dispatches `SMoSR` to `SmosrSession`; `figsr`, `moesr`, `mosr`, `gfisrv2`, `gaterv2`, `gaterv3` return `InferError::Unimplemented`.
   - `tiler.rs`: Placeholder for `PageTiler` (`native/runtime/tiling.cpp`).

4. **`crates/umzi-cli`**
   - `main.rs`: `umzi_native` CLI with `read` and `run` subcommands.

5. **`crates/umzi-py`**
   - `lib.rs`: `PyO3` (`0.30.1`, `abi3-py312`) + `numpy` (`0.30.0` with `half`) `cdylib` exposing module `umzi_native` with `SessionOptions`, `TensorInfo`, `InferenceSession` (`__enter__`/`__exit__`, `close`, `closed`, `kernel`, `scale_factor`, `context`, `get_inputs`, `get_outputs`, `prepare`, `estimate_memory`, `get_session_info`, `run`), and `load_cuda_libraries`.
   - Not yet exposed on `umzi-py`: `run_tiled`, `estimate_tiled_memory`, `fit_tile_size`, `whole_page_tile`, `peek_model` / model info dataclasses, and `maturin` wiring in `pyproject.toml`.

---

## Verification Status

### Verified in this session
- **`cargo test -p umzi-common --target-dir target/cli`** (with `TEMP`/`TMP` set to writable `target\tmp`): **3/3 passed** (`roundtrip_valid_package`, `rejects_checksum_mismatch`, `write_and_read_plan_cache`).
- **`UMZI_SKIP_NVRTC=1 cargo check -p umzi-common -p umzi-cuda -p umzi-infer -p umzi-cli --target-dir target/cli`**: **passed** with zero warnings after upgrading dependencies (`windows-sys 0.101.0`, `thiserror 2.0.21`, `clap 4.6.10`, `pyo3 0.30.1`, `numpy 0.30.0`, `half 2.7.1`, `libloading 0.9.1`, `sha2 0.11.3`, `tempfile 3.27.0`, `libc 0.2.191`).
- **`umzi_native.exe read`** (earlier check against 6 real `.ummodel` files in `output/`): `figsr`, `gfisrv2`, `gaterv2`, `gaterv3`, `moesr`, `smosr` all parsed and passed SHA-256 verification.

### Not verified inside the agent sandbox (run in normal terminal)
1. **NVRTC in `build.rs`:** Inside this agent's Windows sandbox, newly compiled binaries fail `USER32.dll` initialization (`0xC0000142`), causing `LoadLibraryExW` on `nvrtc64_130_0.dll` to return `1114` / `1359` (while `C:\Python314\python.exe` loads `nvrtc64_130_0.dll` `13.0` cleanly). Run without `UMZI_SKIP_NVRTC` in a normal shell.
2. **`umzi-py` compilation:** `libc` and `num-traits` build scripts cannot spawn `rustc` inside the agent sandbox.
3. **Live GPU execution of `smosr`:** Not yet run on GPU.

---

## Pick Up Next

1. **Verify full workspace + live `smosr` GPU inference in a normal PowerShell terminal:**
   ```powershell
   $env:UMZI_CUDA_ROOT = "C:\Python314\Lib\site-packages\nvidia\cu13"
   $env:PYO3_PYTHON = "C:\Python314\python.exe"
   $env:UMZI_CUDA_ARCHES = "sm_86"
   $env:PATH = "C:\Python314\Lib\site-packages\nvidia\cu13\bin\x86_64;C:\Python314\Lib\site-packages\nvidia\cudnn\bin;$env:PATH"

   cargo check --workspace
   cargo test --workspace
   ```
   Then run `smosr` on `output\vram-check\models\smosr.ummodel` (via `umzi_native.exe run` or a Rust test) and compare output vs. the existing C++ `umzi_native.dll` / FP32 reference.

2. **Next implementation milestones:**
   - Port `PageTiler` (`native/runtime/tiling.cpp` → `crates/umzi-infer/src/tiler.rs`) and `umzi_session_run_tiled` / `run_tiled_variable`.
   - Port `CudaPlanCache` (`native/common/cuda_plan_cache.h`) + safe `cuBLASLt` / `cuFFT` / legacy-cuDNN wrappers in `crates/umzi-cuda`.
   - Port remaining 6 kernel runners in order of complexity: `figsr` → `moesr` → `mosr` → `gfisrv2` → `gaterv2` → `gaterv3`.
   - Expose `run_tiled`, `peek_model`, and tiling helpers in `crates/umzi-py`, then switch `pyproject.toml` to `maturin` (`abi3-py312`) while preserving `umzi_native.exporter`.
