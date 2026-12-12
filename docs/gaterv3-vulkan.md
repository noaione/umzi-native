# GateRV3 Vulkan backend

The Vulkan backend (`crates/umzi-vulkan`, `crates/umzi-infer/src/kernels/gaterv3/vulkan.rs`)
runs GateRV3 on any Vulkan 1.2+ GPU with FP16 storage. It targets AMD, Intel, NVIDIA and
macOS through MoltenVK/KosmicKrisp, so it only uses core Vulkan and cross-vendor KHR
extensions. On NVIDIA the CUDA backend stays the faster choice; NVIDIA-only extensions such as
`VK_NV_cooperative_matrix2` are deliberately not used.

Select it with `SessionOptions(backend="vulkan")` in Python (`vulkan_devices()` lists adapters)
or `Backend::Vulkan` in Rust. Only GateRV3 and `run` are implemented on Vulkan; `run_tiled`
and other families return `Unimplemented`.

## Building

`crates/umzi-vulkan/build.rs` compiles the GLSL shaders with `glslc` and validates them with
`spirv-val`. Both come from the LunarG Vulkan SDK; the build looks in `$VULKAN_SDK/Bin`
(`bin` on Linux) and then `PATH`. ash is pinned to a git revision that has the Vulkan 1.4
headers.

The CI workflow does not install the SDK yet, so CI builds of this branch fail until a step
provides `glslc` and `spirv-val`.

## Kernel layout

Activations are NHWC in one arena buffer. One command buffer is recorded per padded input
shape and replayed with a single submit. The portable FP16 path uses:

| Op | Kernel | Notes |
|---|---|---|
| 3×3 conv, 32→32 | `conv_winograd_reuse.comp` | Winograd F(2,3), on by default on every vendor |
| Other 3×3 conv, 1×1 conv with depth ≥ 64 | `conv_gemm.comp` | Implicit GEMM, 4×4 outputs per invocation, channel tile 8–64 |
| Shallow 1×1 conv | `projection.comp` | 32×32 tiles |
| 1×1 conv with `VK_KHR_cooperative_matrix` on NVIDIA | `projection_matrix.comp` | `matrix_projection`, vendor-gated |
| RMSNorm and fused residual + RMSNorm | `norm_quartet.comp` | Shared-memory reduction, no subgroup size assumed |
| Local gate | `local_quartet.comp` | Four channels per invocation |
| Inception gate | `inception.comp` | Identity and band-convolution work in separate workgroups |
| Span, Add, Silu, Concat, LocalSkip, GlobalSkip | `pointwise.comp` | Four channels per invocation |
| Attention | `attention.comp` | One query per lane, K/V staged in shared memory, online softmax |

Each variant can be switched with `kernel_options` (`gemm_convolution`, `winograd_convolution`,
`cooperative_matrix`, `paired_gates`, `fuse_residual_norm` and others; the session diagnostics
list them). The quartet kernels keep the scalar kernels' arithmetic order, so their output is
bit-identical. The exception is `norm_quartet.comp`, whose sum of squares is reduced in a
different order (max |diff| ≤ 1.5e-3 at FP16).

## Profiling

`scripts/profile_vulkan.py --model <package> --batch 16 --precision fp16` prints the host
median and GPU timestamps per op group. Add `--vulkan-option cooperative_matrix=0` to profile
the path used by GPUs without cooperative matrices.

GPU time per group at batch 16 on the RTX 3050 Laptop, IDC, generic path
(`cooperative_matrix=0`), before and after this round:

| Group | First port (ms) | Current (ms) |
|---|---:|---:|
| 3×3 conv | 47.7 | 30.0 |
| 1×1 conv | 23.6 | 22.6 |
| Inception gate | 19.0 | 9.6 |
| Fused residual norm | 9.5 | 5.3 |
| Local gate | 7.4 | 5.3 |
| Span | 3.5 | 1.7 |
| Host time per call | 124.4 | 83.9 |

With cooperative matrices (the default on this GPU) the current host time is 78.7 ms.

## Benchmark

Protocol: `docs/gaterv3-baseline.md` settings (128×128 tiles, batch 16, all three
`samples/input` pages) via `scripts/benchmark_vulkan.py`. The Torch CUDA FP32 model is the
reference. PSNR is raw-float against the FP32 output with peak 1, before PNG quantization.
SSIMULACRA2 compares the rendered PNGs with the FP32 renders. Batch-16 throughput and
batch-1 latency are measured separately; latency is the mean of individually synchronized
batch-1 calls, one per tile.

```powershell
$env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
C:\Python314\python.exe scripts/benchmark_vulkan.py `
  --checkpoint models/1x_umzi_idc_gaterv3.safetensors --model output/vulkan/idc.ummodel `
  --backends vulkan webgpu --vulkan-precision fp16 --webgpu-precision fp16 `
  --webgpu-backend Vulkan --ssimulacra2 C:\Tools\imaging\ssimulacra2.exe `
  --output output/vulkan/round2/idc
```

### RTX 3050 Laptop (driver 610.62)

| Checkpoint | Runner | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|
| Original | ORT WebGPU FP16 (Dawn Vulkan) | 1.098 | 30.71 | 72.43 | 91.96 |
| Original | Vulkan FP16, first port | 1.367 | 13.03 | 80.52 | 92.26 |
| Original | Vulkan FP16, current | 2.277 | 8.76 | 80.52 | 92.21 |
| Original | Torch CUDA FP32 (reference) | 0.861 | 61.30 | — | — |
| IDC | ORT WebGPU FP16 (Dawn Vulkan) | 1.273 | 16.75 | 64.48 | 91.96 |
| IDC | Vulkan FP16, first port | 1.832 | 8.74 | 69.72 | 92.12 |
| IDC | Vulkan FP16, current | 3.042 | 6.48 | 69.72 | 92.07 |
| IDC | Torch CUDA FP32 (reference) | 1.150 | 25.18 | — | — |

Per image, Vulkan FP16 current:

| Checkpoint | Image | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|
| Original | page-001.jpg | 2.200 | 9.00 | 80.12 | 94.29 |
| Original | page-005.jpg | 2.266 | 8.64 | 84.25 | 91.06 |
| Original | page-009.jpg | 2.373 | 8.65 | 78.82 | 91.28 |
| IDC | page-001.jpg | 3.034 | 6.55 | 70.31 | 94.19 |
| IDC | page-005.jpg | 3.039 | 6.16 | 70.07 | 90.89 |
| IDC | page-009.jpg | 3.054 | 6.73 | 68.91 | 91.13 |

Reports with per-tile latency samples: `output/vulkan/round2/{original,idc}/report.json`
(Vulkan) and `output/vulkan/baseline-webgpu/{original,idc}/report.json` (WebGPU).

### Intel UHD (iGPU, IDC, first port)

| Runner | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---:|---:|---:|---:|
| Vulkan FP16 | 0.115 | 140.23 | 68.83 | 92.13 |
| Vulkan mixed | 0.077 | 207.75 | 71.79 | 91.99 |

ORT WebGPU produced no Intel result: FP32 and FP16 both fail pipeline creation on Dawn's
D3D12 backend, and Dawn blocklists the Intel adapter on its Vulkan backend.

## ORT WebGPU notes

- On Windows, Dawn's D3D12 backend fails FP16 (and on Intel, FP32) GateRV3 pipelines with
  `DXC compile failed with error: E_FAIL`. `--webgpu-backend Vulkan` sets `dawnBackendType`.
- Dawn's Vulkan backend reports no adapters unless `%SystemRoot%\System32\vulkan-1.dll` is
  loaded first; `benchmark_vulkan.py` preloads it with ctypes.
