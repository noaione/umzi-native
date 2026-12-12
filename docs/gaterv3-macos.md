# GateRV3 Apple M4 benchmark (2026-12-12)

## Workload and environment

Mac mini Apple M4 (10-core GPU), 16 GB unified memory, macOS 27.2.1,
Python 3.13.3, PyTorch 2.15.0, ONNX 1.23.2, ONNX Runtime 1.31.1,
ORT WebGPU plugin 0.5.0, NumPy 2.3.2 and Pillow 12.1.1. Vulkan SDK
1.4.363.1 supplies MoltenVK 1.4.2 and KosmicKrisp vulkan-sdk-1.4.363.
The macOS `/opt/homebrew/bin/ssimulacra2` executable supplied perceptual scores
(SHA-256 `fee4539e1e3492781d1eaab09979da3b8bafd55aa816e453fccc71f3faec19a5`).

Checkpoint: `models/1x_umzi_digital_decompress_gaterv3_1.pth`, SHA-256
`3e2c315094669301fdf0860276cd15e43dce91ee5f9851534d83fd340d30fd91`.
Resselt recognizes and executes GateRV3, scale 1; the benchmark reference
loader preserves the checkpoint's spatial attention and evaluates in FP32.
All three `samples/input` JPEGs were used, 528 tiles in total. RGB tiles are
128×128, overlap 0, batch 16, with the last batch repeated to fill it and
partial image edges replicated. The GPU tiler receives a host-replicate-padded
page, then the result is cropped; the host padding is outside its timed region.
An all-tile assertion confirmed GPU and host inputs match, including edges.

This Mac has no CUDA: eager Torch MPS FP32 is the local reference, not the
historical CUDA FP32 reference. FP32 reference and all candidate comparisons
use the same 3 outputs. Raw PSNR uses unclamped float output and peak 1;
SSIMULACRA2 compares separately rendered PNGs. They are different metrics.
A single warmup call per shape precedes timing. Batch-16 timing is the sum
of synchronized CPU-input to CPU-output calls for each image; GPU-tiler timing
includes GPU tiling, while host tile assembly/stitching is excluded. The
individual tile latency is the mean of 528 independently synchronized batch-1
calls, not batch time divided by tiles. Loading, export, compilation, metrics,
and PNG encoding are excluded. The GPU runs are sequential single runs, not
statistical medians over repeated benchmark passes.

## Summary

| Runner | Batch-16 total (s) | Median image time (s) | Batch-16 MPx/s | Mean batch-1 tile (ms) | Median image tile mean (ms) | Raw PSNR (dB) | Mean SSIMULACRA2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Torch MPS FP32 reference | 15.735 | 5.239 | 0.535 | 43.77 | 43.59 | reference | — |
| TorchInductor MPS FP16 | 9.719 | 3.242 | 0.867 | 31.16 | 30.79 | 72.40 | 91.96 |
| ORT WebGPU FP16 | 11.739 | 3.902 | 0.718 | 28.55 | 28.54 | 68.54 | 91.86 |
| ORT CoreML FP32 CPUAndGPU | 15.042 | 4.893 | 0.560 | 94.26 | 98.69 | 156.82 | 96.63 |
| ORT CoreML FP16 CPUAndGPU | 10.933 | 3.561 | 0.770 | 48.57 | 47.77 | 69.47 | 91.83 |
| MoltenVK FP16 host tiler | 5.607 | 1.868 | 1.502 | 18.41 | 18.34 | 80.81 | 92.19 |
| MoltenVK FP16 GPU tiler | 5.821 | 1.922 | 1.447 | 18.68 | 18.56 | 80.81 | 92.19 |
| KosmicKrisp FP16 host tiler | 5.795 | 1.932 | 1.454 | 15.54 | 15.54 | 80.81 | 92.26 |
| KosmicKrisp FP16 GPU tiler | 5.904 | 1.970 | 1.427 | 15.72 | 15.72 | 80.81 | 92.26 |

`CPUAndGPU` is used for both CoreML precisions. It avoids the FP16 error on these pages,
but this is a workaround, not proof of a general CoreML fix. The earlier
`ALL` FP16 run scored 27.34 dB and 39.83 mean SSIMULACRA2 across the three
pages. A separate first tile probe measured 27.87 dB with `ALL`, 77.06 dB with `CPUAndGPU`, and
76.01 dB with `CPUOnly`. `ALL` permits the Neural Engine; the experiment
does not identify which CoreML operator or hardware unit caused the error.
CoreML MLProgram assignment included 1,397 CoreML and 72 CPU nodes for FP32,
and 1,697 CoreML and 72 CPU nodes for FP16; disabling runtime fallback does
not remove the deliberately allowed CPU graph partitions. WebGPU's two shapes
were verified fully assigned to WebGPU (1,591 nodes); its fallback was disabled.
The initial attempt explicitly set Dawn `Metal`, which this plugin rejects;
omitting the setting uses its macOS default. TorchInductor used `fullgraph=True`
and successfully ran both fixed shapes on MPS.

## Per-image results

| Runner | Image | Batch-16 time (ms) | Batch-16 MPx/s | Mean batch-1 tile (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|---:|
| Torch MPS FP32 reference | page-001.jpg | 5238.9 | 0.536 | 44.21 | reference | — |
| Torch MPS FP32 reference | page-005.jpg | 5225.4 | 0.537 | 43.59 | reference | — |
| Torch MPS FP32 reference | page-009.jpg | 5270.6 | 0.533 | 43.49 | reference | — |
| TorchInductor MPS FP16 | page-001.jpg | 3255.1 | 0.863 | 32.04 | 73.70 | 94.18 |
| TorchInductor MPS FP16 | page-005.jpg | 3241.7 | 0.866 | 30.79 | 71.94 | 90.62 |
| TorchInductor MPS FP16 | page-009.jpg | 3222.3 | 0.871 | 30.66 | 71.79 | 91.07 |
| ORT WebGPU FP16 | page-001.jpg | 3897.1 | 0.721 | 28.64 | 67.20 | 93.98 |
| ORT WebGPU FP16 | page-005.jpg | 3940.2 | 0.713 | 28.49 | 70.23 | 90.65 |
| ORT WebGPU FP16 | page-009.jpg | 3901.8 | 0.720 | 28.54 | 68.71 | 90.95 |
| ORT CoreML FP32 CPUAndGPU | page-001.jpg | 5374.2 | 0.522 | 84.36 | 156.79 | 96.40 |
| ORT CoreML FP32 CPUAndGPU | page-005.jpg | 4892.7 | 0.574 | 99.73 | 156.82 | 97.38 |
| ORT CoreML FP32 CPUAndGPU | page-009.jpg | 4775.0 | 0.588 | 98.69 | 156.86 | 96.13 |
| ORT CoreML FP16 CPUAndGPU | page-001.jpg | 3835.6 | 0.732 | 47.77 | 67.73 | 94.04 |
| ORT CoreML FP16 CPUAndGPU | page-005.jpg | 3536.7 | 0.794 | 47.77 | 71.13 | 90.59 |
| ORT CoreML FP16 CPUAndGPU | page-009.jpg | 3561.2 | 0.789 | 50.16 | 70.31 | 90.85 |
| MoltenVK FP16 host tiler | page-001.jpg | 1867.1 | 1.504 | 18.68 | 80.39 | 94.39 |
| MoltenVK FP16 host tiler | page-005.jpg | 1871.9 | 1.500 | 18.22 | 84.39 | 90.75 |
| MoltenVK FP16 host tiler | page-009.jpg | 1868.1 | 1.503 | 18.34 | 79.16 | 91.43 |
| MoltenVK FP16 GPU tiler | page-001.jpg | 1866.7 | 1.504 | 19.04 | 80.39 | 94.39 |
| MoltenVK FP16 GPU tiler | page-005.jpg | 1922.1 | 1.461 | 18.45 | 84.39 | 90.75 |
| MoltenVK FP16 GPU tiler | page-009.jpg | 2032.2 | 1.382 | 18.56 | 79.16 | 91.43 |
| KosmicKrisp FP16 host tiler | page-001.jpg | 1931.1 | 1.454 | 15.56 | 80.39 | 94.43 |
| KosmicKrisp FP16 host tiler | page-005.jpg | 1931.8 | 1.454 | 15.54 | 84.40 | 90.98 |
| KosmicKrisp FP16 host tiler | page-009.jpg | 1932.5 | 1.453 | 15.51 | 79.16 | 91.37 |
| KosmicKrisp FP16 GPU tiler | page-001.jpg | 1976.0 | 1.421 | 15.63 | 80.39 | 94.43 |
| KosmicKrisp FP16 GPU tiler | page-005.jpg | 1970.0 | 1.425 | 15.72 | 84.40 | 90.98 |
| KosmicKrisp FP16 GPU tiler | page-009.jpg | 1957.9 | 1.434 | 15.81 | 79.16 | 91.37 |

## Reproduction

The native extension and CLI were built without CUDA using the SDK:

```sh
export VULKAN_SDK="$HOME/VulkanSDK/1.4.363.1/macOS"
export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib"
export UMZI_SKIP_NVRTC=1
cargo rustc --release -p umzi-py -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/release/lib_native.dylib src/umzi_native/_native.abi3.so
cargo build --release -p umzi-cli
mkdir -p output/gaterv3-mac
./target/release/umzi-cli export models/1x_umzi_digital_decompress_gaterv3_1.pth -o output/gaterv3-mac/gaterv3.ummodel --kernel gaterv3
python3 scripts/benchmark_vulkan.py --devices
python3 scripts/benchmark_vulkan.py --torch-device mps --backends inductor webgpu coreml --webgpu-precision fp16 --coreml-precision fp32 --coreml-precision fp16 --output output/gaterv3-mac/reproduce --warmup 1
python3 scripts/benchmark_vulkan.py --torch-device mps --backends vulkan --model output/gaterv3-mac/gaterv3.ummodel --vulkan-device 0 --vulkan-device 1 --vulkan-precision fp16 --tiler both --reference output/gaterv3-mac/reproduce/torch_mps_fp32 --output output/gaterv3-mac/reproduce-vulkan --warmup 1
```

The recorded outputs are under ignored `output/gaterv3-mac/`: `ort/report.json`,
`webgpu/report.json`, `coreml-fp32-gpu/report.json`, `coreml-gpu/report.json`, `vulkan/report.json` (host), and
`vulkan-replicate/report.json` (GPU). Reports contain per-image scores and
all individual tile timestamps and coordinates. The first Vulkan GPU-tiler
run used white edge padding; it is deliberately excluded from these tables.
The WebGPU and CPUAndGPU reruns reused the already-exported ONNX files from the
same checkpoint. Reports and model package include SHA-256 checks. Do not use
cached reference files with a different checkpoint or workload.

## Sampled Metal allocation

Each page and batch shape ran separately in a fresh process, with allocations
sampled at roughly 5 ms intervals plus after calls. The table shows the maximum sampled
Metal `currentAllocatedSize` increase above the pre-setup baseline, in MiB;
the peak includes the prepared session. This is process-scoped Metal allocation,
not device-wide VRAM or total unified memory; a device-wide background reading
was unavailable. It may omit CPU and Neural
Engine allocations and can miss transients between samples. Baseline and
sample counts are preserved in the JSON reports. The last row for each case
is the maximum of its image measurements.

| Runner | Image | Batch-1 baseline (MiB) | Batch-1 peak delta (MiB) | Batch-16 baseline (MiB) | Batch-16 peak delta (MiB) |
|---|---|---:|---:|---:|---:|
| Torch MPS FP32 | page-001.jpg | 0.5 | 1191.5 | 0.5 | 2237.3 |
| Torch MPS FP32 | page-005.jpg | 0.5 | 1191.5 | 0.5 | 2234.3 |
| Torch MPS FP32 | page-009.jpg | 0.5 | 1191.5 | 0.5 | 2234.3 |
| Torch MPS FP32 | Peak across images | — | 1191.5 | — | 2237.3 |
| TorchInductor MPS FP16 | page-001.jpg | 0.5 | 146.5 | 0.5 | 1140.0 |
| TorchInductor MPS FP16 | page-005.jpg | 0.5 | 146.5 | 0.5 | 1140.0 |
| TorchInductor MPS FP16 | page-009.jpg | 0.5 | 146.5 | 0.5 | 1140.0 |
| TorchInductor MPS FP16 | Peak across images | — | 146.5 | — | 1140.0 |
| ORT WebGPU FP16 | page-001.jpg | 0.5 | 125.8 | 0.5 | 790.9 |
| ORT WebGPU FP16 | page-005.jpg | 0.5 | 125.8 | 0.5 | 790.9 |
| ORT WebGPU FP16 | page-009.jpg | 0.5 | 125.8 | 0.5 | 790.9 |
| ORT WebGPU FP16 | Peak across images | — | 125.8 | — | 790.9 |
| ORT CoreML FP32 CPUAndGPU | page-001.jpg | 0.5 | 243.5 | 0.5 | 5805.8 |
| ORT CoreML FP32 CPUAndGPU | page-005.jpg | 0.5 | 243.5 | 0.5 | 5787.8 |
| ORT CoreML FP32 CPUAndGPU | page-009.jpg | 0.5 | 243.5 | 0.5 | 5787.8 |
| ORT CoreML FP32 CPUAndGPU | Peak across images | — | 243.5 | — | 5805.8 |
| ORT CoreML FP16 CPUAndGPU | page-001.jpg | 0.5 | 125.4 | 0.5 | 3689.1 |
| ORT CoreML FP16 CPUAndGPU | page-005.jpg | 0.5 | 125.4 | 0.5 | 3661.2 |
| ORT CoreML FP16 CPUAndGPU | page-009.jpg | 0.5 | 125.4 | 0.5 | 3661.2 |
| ORT CoreML FP16 CPUAndGPU | Peak across images | — | 125.4 | — | 3689.1 |
| MoltenVK FP16 host | page-001.jpg | 0.5 | 79.9 | 0.5 | 211.3 |
| MoltenVK FP16 host | page-005.jpg | 0.5 | 79.9 | 0.5 | 211.3 |
| MoltenVK FP16 host | page-009.jpg | 0.5 | 79.9 | 0.5 | 211.3 |
| MoltenVK FP16 host | Peak across images | — | 79.9 | — | 211.3 |
| MoltenVK FP16 GPU | page-001.jpg | 0.5 | 80.4 | 0.5 | 285.6 |
| MoltenVK FP16 GPU | page-005.jpg | 0.5 | 80.4 | 0.5 | 285.6 |
| MoltenVK FP16 GPU | page-009.jpg | 0.5 | 80.4 | 0.5 | 285.6 |
| MoltenVK FP16 GPU | Peak across images | — | 80.4 | — | 285.6 |
| KosmicKrisp FP16 host | page-001.jpg | 0.5 | 152.0 | 0.5 | 283.4 |
| KosmicKrisp FP16 host | page-005.jpg | 0.5 | 152.0 | 0.5 | 283.4 |
| KosmicKrisp FP16 host | page-009.jpg | 0.5 | 152.0 | 0.5 | 283.4 |
| KosmicKrisp FP16 host | Peak across images | — | 152.0 | — | 283.4 |
| KosmicKrisp FP16 GPU | page-001.jpg | 0.5 | 142.4 | 0.5 | 296.4 |
| KosmicKrisp FP16 GPU | page-005.jpg | 0.5 | 142.4 | 0.5 | 296.4 |
| KosmicKrisp FP16 GPU | page-009.jpg | 0.5 | 142.4 | 0.5 | 296.4 |
| KosmicKrisp FP16 GPU | Peak across images | — | 142.4 | — | 296.4 |

## Initial optimization profile

A separate exploratory profile used the first batch of `page-001.jpg`, five
timed runs, and per-operation Vulkan timestamp instrumentation. On MoltenVK,
the batch-16 host median was 170.09 ms; timestamp group medians were 66.49 ms
for 1×1 convolutions, 45.74 ms for 3×3 convolutions, 16.34 ms for inception,
and 11.22 ms for fused residual normalization. Timestamp instrumentation can
change performance. KosmicKrisp returned no valid GPU timestamp samples, so
these group figures cannot be generalized to that driver.

With timestamps disabled and seven runs per configuration, batch-16 host
medians were 171.21 ms for default MoltenVK kernels and 193.83 ms with
Winograd disabled; KosmicKrisp measured 175.06 ms and 195.83 ms respectively.
These are short, sequential single-batch probes, without fidelity checks, and
do not establish a production speedup. Existing Winograd kernels should remain
the baseline for further Apple-specific convolution experiments.

```sh
python3 scripts/profile_vulkan.py --model output/gaterv3-mac/gaterv3.ummodel --device 0 --batch 16 --precision fp16 --runs 5
python3 scripts/profile_vulkan.py --model output/gaterv3-mac/gaterv3.ummodel --device 0 --batch 16 --precision fp16 --runs 7 --host-only --vulkan-option winograd_convolution=0
```

## Portable FP16 accumulation and convolution–Span fusion experiment

These options have since been consolidated: `full_fp16_accumulation=1` is now
`fp16_accumulation=1`, Span fusion is always on, and `winograd_convolution` can no
longer be switched (see [the Vulkan notes](gaterv3-vulkan.md)).

Two Vulkan kernel options are **off by default** on every platform:

- `full_fp16_accumulation=1` keeps the full reduction in FP16 in the portable
  implicit-GEMM convolution, and merges both 16-channel blocks in FP16 in the
  input-reuse Winograd convolution. Bias, the Winograd transforms, and other
  kernels retain their prior precision. Cooperative-matrix convolutions and the
  older Winograd implementation are unchanged. This option requires FP16
  precision and FP16 storage.
- `fuse_conv_span=1` fuses an eligible 32-channel input-reuse Winograd
  convolution and its following Span operation. It preserves the FP16
  intermediate rounding and only fuses a single-use convolution output with a
  same-shaped skip tensor. For this checkpoint it reduces 361 dispatches to
  355. Other convolution routes and models without a matching pair are unchanged.

Both SDK drivers on this M4 report no cooperative-matrix support. The FP16
experiment therefore uses portable shader arithmetic, not tensor cores. The
existing shaders and dispatch choices remain the default, including on Windows.
Windows and non-Apple Vulkan GPUs were not available for testing.

Results below use both options together and the same workload, reference,
timing boundaries, and memory procedure as above. Each is a single complete
three-page run; compare cautiously with the earlier runs.

| Driver / tiler | Batch-16 total (s) | MPx/s | Mean batch-1 tile (ms) | Raw PSNR (dB) | Mean SSIMULACRA2 | Peak batch-16 Metal delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| MoltenVK / host | 4.985 | 1.690 | 17.83 | 75.52 | 91.99 | 211.3 |
| MoltenVK / GPU | 4.939 | 1.706 | 18.41 | 75.52 | 91.99 | 285.6 |
| KosmicKrisp / host | 5.597 | 1.505 | 15.12 | 75.52 | 92.03 | 284.4 |
| KosmicKrisp / GPU | 5.524 | 1.525 | 15.26 | 75.52 | 92.03 | 296.2 |

| Driver / tiler | Image | Batch-16 time (ms) | Batch-16 MPx/s | Mean batch-1 tile (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|---:|
| MoltenVK / host | page-001.jpg | 1655 | 1.697 | 18.78 | 76.14 | 94.16 |
| MoltenVK / host | page-005.jpg | 1669 | 1.683 | 17.55 | 78.94 | 90.66 |
| MoltenVK / host | page-009.jpg | 1661 | 1.690 | 17.16 | 73.28 | 91.15 |
| MoltenVK / GPU | page-001.jpg | 1649 | 1.702 | 19.28 | 76.14 | 94.16 |
| MoltenVK / GPU | page-005.jpg | 1646 | 1.706 | 18.34 | 78.94 | 90.66 |
| MoltenVK / GPU | page-009.jpg | 1643 | 1.709 | 17.62 | 73.28 | 91.15 |
| KosmicKrisp / host | page-001.jpg | 1865 | 1.505 | 15.11 | 76.14 | 94.16 |
| KosmicKrisp / host | page-005.jpg | 1864 | 1.507 | 15.07 | 78.94 | 90.84 |
| KosmicKrisp / host | page-009.jpg | 1868 | 1.504 | 15.17 | 73.28 | 91.08 |
| KosmicKrisp / GPU | page-001.jpg | 1842 | 1.524 | 15.15 | 76.14 | 94.16 |
| KosmicKrisp / GPU | page-005.jpg | 1842 | 1.524 | 15.35 | 78.94 | 90.84 |
| KosmicKrisp / GPU | page-009.jpg | 1839 | 1.527 | 15.28 | 73.28 | 91.08 |

All individual sample-page PSNRs exceed 71.59 dB. This is not a universal
quality guarantee: on a synthetic 128×128 checkerboard, FP16 accumulation
scored 59.87 dB on both drivers, compared with 62.82 dB for the existing
FP16 path. Full-accumulation black, white and seeded random stress tiles
scored 97.04, 92.18 and about 68.92 dB respectively. All were finite. The
fused and unfused paths were bit-identical for these four batch-1 tiles and
for seeded random batch-1 and batch-16 tiles with either accumulation option,
on both drivers. Rendered outputs were identical for all three sample pages
between the unfused prototype and the combined options. With both options
omitted, all default sample-page PNGs matched the earlier native baseline on
both drivers.

For a short single-batch probe with 12 timed calls per configuration, enabling
Span fusion with full FP16 accumulation reduced the MoltenVK batch-16 median
from 152.74 to 150.58 ms, and KosmicKrisp from 170.92 to 168.70 ms. These
small differences need repeated alternating-order measurement on more devices.

```sh
python3 scripts/benchmark_vulkan.py --torch-device mps --backends vulkan \
  --model output/gaterv3-mac/gaterv3.ummodel --vulkan-device 0 --vulkan-device 1 \
  --vulkan-precision fp16 --tiler both \
  --vulkan-option fp16_accumulation=1 \
  --reference output/gaterv3-mac/ort/torch_mps_fp32 \
  --output output/gaterv3-mac/optimized --warmup 1
```

`output/gaterv3-mac/optimized/report.json` includes all per-image timing,
raw-float quality, individual batch-1 tile samples and per-image memory data.
Each memory measurement includes its pre-setup process Metal baseline and the
sampled peak; it is not device-wide unified memory. Device index assignments
should be checked with `--devices` on each machine.
