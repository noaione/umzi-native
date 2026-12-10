# Rust Exporter Plan

Goal: move `.ummodel` export from Python (`src/umzi_native/exporter`) to Rust,
with one weight-layout definition per family that the exporter, the kernels and
`inspect` all share.

## Acceptance

**The Rust exporter is correct when every checkpoint we have converts to a
`.ummodel` that is byte-identical to the Python exporter's output.** Checkpoints
the Python exporter rejects must be rejected by the Rust exporter as well. Each
family is ported and checked on its own.

| Family | Checkpoints in `models/` |
|---|---|
| SMoSR | `2x_enhancr_da_smosr_v1.safetensors` |
| MoESR | `4x_dwtp_ds_moesr_v2.pth` |
| FiGSR | `2x_enhancr_da_figsr.safetensors` |
| GFISRv2 | `4x_wtp_MangaScale_GfisrV2.pth` |
| MoSR | `4x_umzi_digital_art_mosr_v2.pth`, `4x_umzi_digital_art_mosr_l.pth`, `2x_umzi_digital_art_mosr_t.pth` |
| GateRV2 | `1x_umzi_dehalftone_gater2_v1_smooth.safetensors`, `1x_umzi_dehalftone_gater2_v1_sharp.safetensors` |
| GateRV3 | `1x_umzi_digital_decompress_gaterv3_1.pth`, `1x_umzi_idc_gaterv3.safetensors` |
| Must be rejected | The six `*_DAT2_*` / `*_FDAT_*` IllustrationJaNai checkpoints |

`scripts/export_parity.py` exports every checkpoint with both exporters and
compares the files byte for byte. For rejected checkpoints it checks that both
exporters fail. Run it after each family is ported (build the CLI with
`cargo build --release -p umzi-cli` first).

## Status

| Family | State |
|---|---|
| GateRV3 | Ported. Both checkpoints are byte-identical. |
| GateRV2 | Ported. Both checkpoints are byte-identical. Only 4-level models are snapshotted, so Rust rejects 1–3 level models and levels with no gated blocks, which Python accepts. |
| SMoSR | Ported. Byte-identical. `smosr-doconv.json` comes from a synthetic non-rep checkpoint, so non-rep models are covered too. |
| MoESR | Ported. Byte-identical. |
| FiGSR | Ported. Byte-identical. |
| GFISRv2 | Ported. Byte-identical. `InceptionDWConv2d` cannot be traced (it assigns into a slice) and is lowered by hand. |
| MoSR | Ported. All three checkpoints are byte-identical. `mosr-ps.json` comes from a synthetic checkpoint with the pixel-shuffle upsampler. |
| DAT2/FDAT | No native family matches; both exporters reject all six. |

Rust only exports a checkpoint whose top-level modules identify a native
family (`FAMILIES` in `lib.rs`); everything else is rejected before export.
Build `cargo build --release -p umzi-export --example export` and pass
`--rust target/release/examples/export.exe` to the parity script to skip the
CUDA build.

**Derived weights in float64:** the Python exporter computes some weights:
- the fused Conv3XC `eval_conv`;
- the composed GateRV3 QKV projection.

In FP32 these depended on torch/MKL summation order, which Rust can't
reproduce: 10,700 FP16 values in the decompress model and 103 in IDC differed
by 1 ulp. Both exporters now compute derived weights in float64 and round
through float32 to FP16, which makes the output independent of the CPU.
Packages exported before this change differ in those values by 1 ulp. SMoSR's
fused `ConvNXC` and `DOConv2d` weights get the same treatment, but stay FP32.

## Why

Each family's weight layout is currently written four times:

1. The Python packer's call order (`exporter/_<family>.py`).
2. Python `_model.py` (`*_CONFIG`, `*_parameter_sizes`).
3. Rust `umzi-common/src/inspect.rs` (its own `*_parameter_sizes`).
4. The kernel's offset code (`kernels/<family>/weights.rs` or `network.rs`).

The exporter only checks that the list of parameter sizes matches. A wrong order,
a missed permute, or FP16 vs FP32 at the same size would still pass.

## Design

1. **Shared layout (`umzi-common`):** each family gets a function that turns
   its config into an ordered list of slots. Each slot has a name, a shape,
   FP16 or FP32, and a transform such as OIHW→OHWI.
   - The exporter writes from this list.
   - The kernels compute their offsets from it.
   - `inspect` derives sizes from it.
   - The duplicate size tables in Python and Rust are deleted.
2. **Exporter crate (`umzi-export`):**
   - Loads `.pth` and `.safetensors` with candle: `candle_core::pickle::PthTensors`
     and the safetensors loader.
   - Detects the architecture and config from state-dict keys and shapes, as the
     Resselt loader does today.
   - Checks that the checkpoint's topology is one the kernel supports, then packs
     it with the same 256-byte alignment and section layout as `write_package`.
   - GateRV3 also needs the operation schedule that `_gaterv3.py` generates,
     so that logic moves too.
3. **Bindings:** `umzi_native_rs` exposes `export_model` with the same signature,
   and `python -m umzi_native export` calls it. Exporting no longer needs torch or
   Resselt.
4. **Model code generated from `torch.fx` (`scripts/export_codegen.py`, dev only):**
   - `snapshot` loads a reference checkpoint through Resselt. It finds the
     architecture's `nn.Module` subclasses with `inspect` and traces every
     instance with `torch.fx`, keeping child modules as leaves. Each instance's
     class, settings, parameters, children and graph go into
     `crates/umzi-export/snapshots/<family>-<name>.json`.
   - `generate` merges a family's snapshots into
     `crates/umzi-export/src/generated/<family>.rs`:
     - **Structs and enums:** one struct per class. A class becomes an enum
       when its instances differ in children, parameters or traced dataflow
       (for example GateRV3's encoder and decoder `Block`s).
     - **Containers:** each `nn.Sequential` becomes `Seq<T>`, or a typed tuple
       struct when its children differ. Each `nn.ModuleList` becomes `Vec<T>`.
     - **Settings:** a setting that is constant for a field is kept. One that
       varies, such as `groups`, is left out, and the lowering derives it from
       tensor shapes.
     - **Loaders:** they rebuild the model from a state dictionary and require
       the checkpoint's tensors to match exactly.
     - **Forwards:** every class the family doesn't lower by hand gets its
       traced forward as generated Rust.
   - Hand-written per family (`src/<family>.rs`): lowering for the classes the
     CUDA kernels fuse (`LOWERED` in the script), for torch.nn leaves and for
     the Python functions the graphs call. It works on the typed structs, with
     no string paths. It also holds the topology checks for what the kernel
     supports.
   - Generated files aren't edited. Regenerating from unchanged snapshots
     gives identical output, so a Resselt change shows up as a snapshot and
     code diff.
   - Top-level loops over `ModuleList`s are unrolled in the trace. Each traced
     depth is its own variant, so a depth not traced is rejected.
5. **Optional, later:** candle forward passes as an FP32 CPU reference for testing
   the CUDA kernels without PyTorch.

## Order

GateRV3 first (done), then SMoSR, MoESR, FiGSR, GFISRv2, MoSR, GateRV2.

For each family:
1. Add its layout.
2. Switch the kernel and `inspect` to the layout.
3. Port detection and packing.
4. Run the byte-identical check, and the GPU harness to confirm outputs are
   unchanged.
5. Commit.

The Python exporter stays the reference until the last family passes. After that
it is removed together with the `exporter` extra's torch and Resselt dependencies.

## Risks

- **FP16 rounding:** torch's `.half()` and the `half` crate should both round to
  nearest-even. The byte-identical check is the proof.
- **Pickle coverage:** the MoSR `.pth` files wrap their weights in
  `{'params': OrderedDict}`. candle's pickle reader only accepts a plain `dict`
  under a key, so it finds no tensors. This needs fixing before the MoSR port.
- **Detection parity:** the Rust code must accept and reject exactly the
  configurations Resselt plus the Python packers do. The rejected checkpoints
  and the configurable families cover this.
