# Rust Port Handoff

Branch: `crabby`
Plan: [rust-port-plan.md](rust-port-plan.md)

## Current State

The Cargo workspace is scaffolded at the repository root (`Cargo.toml`, `crates/`), keeping all CUDA `.cu`/`.cuh` sources in `native/` and keeping the Python checkpoint exporter (`src/umzi_native/exporter/`) in Python.

### What is implemented

1. **`crates/umzi-common`** (complete for current scope)
   - `package.rs`: `UMZINPKG` (`.ummodel`) reader & SHA-256 checksum verifier (`sha2`), retaining opened package `path` for fallback repacking.
   - `inspect.rs`: Streaming `.ummodel` validator & metadata inspector (`inspect_model`, `PackageModelInfo`, `ModelSectionInfo`, and payload validators for all 7 families).
   - `plan_cache.rs`: `UMZIPLAN` (`.umplan`) reader/writer using `tempfile` atomic persist.
   - `model.rs`: `ModelFamily` (1–7), `Precision`, `Dtype`, `Shape`, `TensorDesc`, `IoDesc`, `ModelInfo`, `GateRV3Op`.
   - `tiling.rs`: `TilingOptions`, `TilingConstraints`, `TileGroup`, `TilePlan`, `tile_count`, `align_tile`, `even_tile_size`, `plan_tiles`.
   - `binary.rs` & `error.rs`: `BinaryReader`, `CommonError`.

2. **`crates/umzi-cuda`** (NVRTC + Driver + cuBLASLt 13 + cuDNN 9 Backend Graph + legacy cuDNN + cuFFT 12 + plan cache complete)
   - `build.rs`: Discovers CUDA 13 (`UMZI_CUDA_ROOT` → `python` `nvidia.cu13` → `CUDA_PATH` / `/usr/local/cuda*`) and NVRTC (`UMZI_NVRTC_ROOT` → same roots), compiles `native/kernels/*/kernels.cu` + `native/tiling/kernels.cu` via NVRTC into `$OUT_DIR/kernels/*.cubin` + `compute_86.ptx`, and emits `$OUT_DIR/embedded_kernels.rs` using `include_bytes!()`. Supports `UMZI_CUDA_ARCHES` and `UMZI_SKIP_NVRTC=1`.
   - `sys/`: Raw FFI definitions and constants for CUDA Driver (`cuda.rs`), cuBLASLt 13 (`cublaslt.rs`), cuDNN 9 legacy + Backend Graph API (`cudnn.rs`), cuFFT 12 (`cufft.rs`), and NVML (`nvml.rs`).
   - `loader.rs`: `libloading`-based dynamic loader (`CudaRuntime`, `load_cuda_libraries`) checking already-loaded modules (`GetModuleHandleW` / `dlopen(..., RTLD_NOLOAD)`) before loading explicit directories (with `cudnn_graph*` loaded first).
   - `context.rs` & `memory.rs`: `PrimaryContext`, `ContextScope`, `CudaModule`, `CudaStream`, `CudaEvent`, `CudaGraphExec`, `launch_kernel`, `func_num_regs`, `set_func_max_dynamic_shared_size`, `set_func_max_shared_carveout`, `drain_failure`, `hash_driver_version`, `hash_plan_environment`, `DeviceBuffer`, `PinnedBuffer`, `device_used_bytes`, `device_vram_info`, `require_device_memory`, `float_to_half`, async `memcpy`/`memset` helpers.
   - `cublaslt.rs`: `CublasLtHandleGuard`, `CublasLtPreferenceGuard`, `CublasLtGemmPlan` (`matmul_status_with_accum`), `check_cublas`, `cublaslt_version` (EPILOGUE_BIAS, FP16/FP32 compute, algo check & heuristics).
   - `cudnn_graph.rs`: `CudnnHandleGuard`, `CudnnDescriptor`, `CudnnConvGraph`, `CudnnBackendPlan`, `CudnnLegacyConv`, `CudnnSiluPlan`, `bind_conv_variant`, `run_cudnn_backend_plan`, `time_cudnn_backend_plan`, `finalize_cudnn_plan_json`, `restore_cudnn_plan_json`, `select_fastest_cudnn_plan`.
   - `cufft.rs`: `CufftPlan` (RAII 2D R2C/C2R plans with external work area & stream binding), `cufft_version`, and `estimate_many_2d`.
   - `plan_cache.rs`: `CudaPlanCache` (`PlanShape`, `GemmChoice`, `ConvChoice`, `JsonPlanChoice` `.umplan` serialization).

3. **`crates/umzi-infer`** (All 7 kernel runners plus `InferenceSession` and `PageTiler` ported)
   - `session.rs` & `kernel.rs`: `InferenceSession`, `SessionOptions`, `SessionInfo`, `MemoryInfo`, `CacheStatus`, `KernelSession` trait.
   - `tiler.rs`: Full port of `PageTiler` and `run_tiled` (`native/runtime/tiling.cpp`), including fixed/variable/even/fewest-even layouts, centered & linear overlap blending, ring-strip finalization, and LRU edge runner cache (`clone_shared` + package reload fallback).
   - `kernels/smosr.rs`: Full 1:1 port of `native/kernels/smosr/runner.cpp`.
   - `kernels/figsr.rs`: Full 1:1 port of `native/kernels/figsr/runner.cpp` (schema 1, FP32/mixed/FP16, `fp32_nchw`, `fp16_expand_accumulation`, `fuse_row_gate`, `fuse_expand_gate`, cuFFT 12 R2C/C2R, `CudaPlanCache` JSON plan tuning, fallback, `clone_shared`).
   - `kernels/moesr.rs`: Full 1:1 port of `native/kernels/moesr/runner.cpp` (mixed/FP16, `fused_gate` swizzle32/swizzle16 packing + dynamic shared memory + unfused fallback, `workspace_mib`, `CudaPlanCache` JSON tuning, `clone_shared`).
   - `kernels/mosr.rs`: Full 1:1 port of `native/kernels/mosr/runner.cpp` (FP32/mixed/FP16, `fused_gate`, `dw_fp16`, `fold_gps`, PS/GPS/DySample upsamplers, carveout hints, FP16 compute fallback, `CudaPlanCache`, `clone_shared`).
   - `kernels/gfisrv2.rs`: Full 1:1 port of `native/kernels/gfisrv2/runner.cpp` (FP32 legacy cuDNN + cuFFT, mixed/FP16 backend graph + swizzle16 + compact expand/project + unfused fallback, `unexact_erf`, `fp32_accum`, `fp32_project_accum`, `CudaPlanCache`, `clone_shared`).
   - `kernels/gaterv2.rs`: Full 1:1 port of `native/kernels/gaterv2/runner.cpp` (mixed/FP16 with FP32 linear attention, cuBLASLt 1x1 BIAS GEMMs, legacy cuDNN NHWC 3x3 convs, `tune_plans`, `workspace_mib`, CUDA Graph, `clone_shared`).
   - `kernels/gaterv3.rs`: Full 1:1 port of `native/kernels/gaterv3/{model_file.h, silu_plan.h, runner.cpp}` (schedule/arena layout & tensor aliasing, `CudnnSiluPlan` fusion, cuBLASLt replay tuning & `fp16_qkv`, `gate_pool` fusion, legacy cuDNN NHWC 3x3 convs, CUDA Graph, `clone_shared`).
   - `kernels/mod.rs`: Dispatches all 7 `ModelFamily` variants (`SMoSR`, `FiGSR`, `MoESR`, `MoSR`, `GFISRv2`, `GateRV2`, `GateRV3`).

4. **`crates/umzi-cli`**
   - `main.rs`: `umzi_native` CLI with `read` and `run` subcommands.

5. **`crates/umzi-py` & Python Packaging (`maturin`)**
   - `Cargo.toml`: Currently builds standalone `umzi_native_rs` (`umzi-native-rs` distribution, `cdylib`, `PyO3` `0.30.1` `abi3-py312` + `numpy` `0.30.0` with `half`) so it can be installed and tested side-by-side against the C++ `umzi_native` build.
   - `lib.rs` & `model_info.rs`: Exposes `SessionOptions` (including backward-compatible optional `dll_path`), `TensorInfo`, `InferenceSession`, `ModelSection`, `ModelInfo`, `GateRV3Model`, `GateRV2Model`, `MoESRModel`, `GFISRv2Model`, `SMoSRModel`, `FiGSRModel`, `MoSRModel`, `peek_model`, `whole_page_tile`, and `load_cuda_libraries` (`dict[str, Path]`).
   - `src/umzi_native_rs.pyi`: Type stub for `umzi_native_rs`, while `src/umzi_native/` stays intact for side-by-side C++ testing and `umzi_native.exporter`.
   - `pyproject.toml` & `.github/workflows/build.yml`: Configured for `maturin` (`module-name = "umzi_native_rs"`) building `cp312-abi3` wheels + standalone `umzi-cli`.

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

2. **Build the `umzi_native_rs` wheel / editable install via Maturin (side-by-side with C++ `umzi_native`):**
   ```powershell
   $env:UMZI_CUDA_ROOT = "C:\Python314\Lib\site-packages\nvidia\cu13"
   $env:PYO3_PYTHON = "C:\Python314\python.exe"
   $env:UMZI_CUDA_ARCHES = "sm_86"
   maturin develop --release
   C:\Python314\python.exe -c "import umzi_native, umzi_native_rs; print(umzi_native_rs.peek_model('output/native/gaterv3.ummodel'))"
   ```
   Then run `smosr`, `gaterv3`, etc. against their `.ummodel` packages and compare outputs vs. FP32/C++ baselines.
