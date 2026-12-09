# Rust Idiomatic Cleanup & Clippy Plan

Follow-up refactoring plan for the `crabby` Rust workspace (`crates/`) after parity and benchmark validation across all 7 model families (`gaterv3`, `gaterv2`, `moesr`, `mosr`, `gfisrv2`, `smosr`, `figsr`). All phases below are strictly behavior-preserving.

Plan context: [rust-port-plan.md](rust-port-plan.md) | [handoff-rust-port.md](handoff-rust-port.md)

---

## Audit Baseline

Snapshot from `cargo clippy -p umzi-common -p umzi-cuda -p umzi-infer -p umzi-cli --all-targets`:

1. **`umzi-cuda` clippy errors (`deny(clippy::not_unsafe_ptr_arg_deref)`) & warnings:**
   - **41** `not_unsafe_ptr_arg_deref` errors because raw FFI handle aliases (`CUcontext`, `CUmodule`, `CUfunction`, `CUstream`, `CUevent`, `CudnnHandle`, `CublasLtHandle`) are `pub type ... = *mut c_void` and passed into safe functions in `context.rs`, `cublaslt.rs`, `memory.rs`, etc.
   - **15** library warnings + **1** `build.rs` warning (`collapsible_if`, `missing_safety_doc` on `CudnnDescriptor::set_raw`, `neg_cmp_op_on_partial_ord` on `!(first < 2.0 * best)` in `cudnn_graph.rs`).
2. **`umzi-common` warnings (6):**
   - `manual_is_multiple_of`, `chunks_exact_to_as_chunks`, and `unnecessary_unwrap` in `crates/umzi-common/src/inspect.rs`.
3. **`umzi-infer` warnings (29):**
   - `too_many_arguments`, `collapsible_if`, `needless_range_loop`, `manual_div_ceil`, `manual_is_multiple_of`, `map_entry` (`contains_key` followed by `insert`), and `unnecessary_cast`.
4. **39 explicit `#[allow(...)]` suppressions:**
   - **34×** `clippy::too_many_arguments` (`cublaslt.rs`: 4, `cudnn_graph.rs`: 7, `inspect.rs`: 1, `tiling.rs`: 1, `tiler.rs`: 3, `gaterv2.rs`: 3, `gaterv3.rs`: 3, `gfisrv2.rs`: 4, `mosr.rs`: 2, `moesr.rs`: 1, `umzi-py/src/lib.rs`: 3; plus un-suppressed warnings in `smosr.rs` and `gfisrv2.rs`).
   - **4×** `dead_code` (`gaterv2.rs`, `gfisrv2.rs`, `mosr.rs`).
   - **1×** `clippy::type_complexity` (`gaterv2::upload_weights` 6-tuple return).
5. **Cross-crate boilerplate (~17,200 lines across the 7 kernel files):**
   - Repeated `run_host`, `enqueue_device` + `drain_failure` error tracking, `compute_plan_key`, `kernel_options` parsing, and variant-cache lookup/insert logic across `gaterv3.rs`, `gfisrv2.rs`, `mosr.rs`, `gaterv2.rs`, `moesr.rs`, `figsr.rs`, and `smosr.rs`.
   - Duplicated `if i == 0 { submit_range(kernel, ...) } else { let runner = tiler.edge_runner(...); submit_range(runner, ...) }` across 3 dispatch loops in `crates/umzi-infer/src/tiler.rs`.
   - Repeated PyO3 getter / `to_dict()` definitions across 8 classes in `crates/umzi-py/src/model_info.rs`.

---

## Phased Refactor Plan

### Phase 1 — `umzi-cuda` Safe Handle Types & Clippy Cleanliness

- **Typed handle newtypes:** Replace bare `*mut c_void` public handle aliases in `crates/umzi-cuda/src/sys/` with `#[repr(transparent)] #[derive(Clone, Copy, PartialEq, Eq, Hash)]` newtypes (or pass borrowed RAII guards such as `&CudaStream`, `&PrimaryContext`, `&CudaModule`, `&CudnnHandleGuard`, `&CublasLtHandleGuard`), keeping raw-pointer construction/FFI boundaries explicitly `unsafe` with `# Safety` doc comments.
  - Eliminates all **41** `clippy::not_unsafe_ptr_arg_deref` errors and reduces manual `unsafe impl Send` blocks in downstream kernel modules.
- **Parameter structs in `umzi-cuda`:**
  - Group cuBLASLt arguments into `GemmDesc` / `MatmulRun` (`crates/umzi-cuda/src/cublaslt.rs`, removing 4 allows).
  - Group cuDNN arguments into `ConvGraphSpec` / `LegacyConvSpec` / `PlanTimingTarget` (`crates/umzi-cuda/src/cudnn_graph.rs`, removing 7 allows).
- **Remaining `umzi-cuda` lints:** Collapse `if` + `if let` chains (including `build.rs`), add `# Safety` docs on `CudnnDescriptor::set_raw`, and replace `!(first < 2.0 * best)` with explicit NaN-safe ordering.

### Phase 2 — Remove `#[allow(...)]` & Fix Clippy Lints in `umzi-common` / `umzi-infer`

- **Replace multi-arg internal signatures & complex tuples with structs:**
  - `gaterv2::upload_weights` -> named `UploadedWeights` struct (removes `clippy::type_complexity`).
  - `inspect.rs` (`MosrLayoutSpec`), `tiling.rs` (`PlanTilesInput`), `tiler.rs` (`SubmitRangeArgs` / `TileStep`), and kernel ops (`ConvOp`, `MetaDispatch`, `WorkspaceSpec`) -> removes all internal `too_many_arguments` allows.
  - Keep `#[allow(clippy::too_many_arguments)]` *only* on PyO3 public Python methods in `crates/umzi-py/src/lib.rs` (`run_tiled`, `estimate_tiled_memory`, `fit_tile_size`) to preserve keyword compatibility.
- **Prune `dead_code`:** Remove genuinely unused enum variants/fields under the 4 `#[allow(dead_code)]` annotations (`gaterv2.rs`, `gfisrv2.rs`, `mosr.rs`).
- **Idiomatic Rust fixes:**
  - Replace `contains_key` + `insert` with `map.entry(key)` (`mosr.rs`, `moesr.rs`, `gfisrv2.rs`).
  - Replace manual modulo/ceil math with `.is_multiple_of(...)` and `.div_ceil(...)`.
  - Replace fixed-size `chunks_exact(N)` with `as_chunks::<N>()` (`inspect.rs`, `gaterv2.rs`).
  - Replace `is_none()` + `unwrap()` with `if let` (`inspect.rs`).
  - Replace `needless_range_loop` index loops (`smosr.rs`, `gaterv3.rs`, `tiler.rs`) and `collapsible_if` chains (`drain_failure`, `executable` launch checks).

### Phase 3 — Cross-Kernel Deduplication & Workspace Lint Policy

- **Shared kernel utilities (`crates/umzi-infer/src/kernels/common.rs` or `kernel.rs`):**
  - `KernelOptions` parser helper for validated `0`/`1` flags and bounded integers (e.g., `workspace_mib`).
  - Shared `HostStaging` wrapper (`PinnedBuffer` + `DeviceBuffer` grow/H2D/D2H) and `enqueue_with_failure_drain(stream, f)` across all 7 kernels.
  - Unified `PlanKeyBuilder` for `.umplan` SHA-256 cache key generation.
- **`tiler.rs` & `model_info.rs` cleanup:**
  - Extract a `run_group_range` helper in `tiler.rs` to deduplicate the 3× `group_idx == 0` vs `tiler.edge_runner(...)` branches.
  - Add a declarative macro in `crates/umzi-py/src/model_info.rs` for the repetitive `to_dict()` / `__repr__` boilerplate across the 7 `*Model` pyclasses.
- **Workspace lint enforcement:** Add `[workspace.lints.clippy]` in root `Cargo.toml` once all crates pass `cargo clippy --all-targets -- -D warnings` with zero warnings.

---

## Verification Gate (Run After Each Phase)

```powershell
$env:UMZI_SKIP_NVRTC = "1"
cargo clippy -p umzi-common -p umzi-cuda -p umzi-infer -p umzi-cli --all-targets -- -D warnings
cargo test -p umzi-common
```

Outside the agent sandbox (with CUDA 13 + NVRTC):

```powershell
cargo clippy --workspace --all-targets -- -D warnings
maturin build --release
```

Re-run side-by-side parity (`check_nocache_parity.py`) and warm/tuned speed checks (`verify_tuning_rebuild.py`) to confirm zero speed or numeric regressions.
