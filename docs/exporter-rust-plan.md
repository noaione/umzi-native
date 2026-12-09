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

The check script exports every checkpoint with both exporters and compares the
files byte for byte. For rejected checkpoints it checks that both exporters
fail. It runs after each family is ported.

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
4. **`torch.fx` as the codegen base (dev only):**
   - A script traces each reference checkpoint's Resselt model with `torch.fx`.
   - It writes a canonical snapshot: the operations in order, each layer's
     settings (type, kernel size, padding, groups, eps, slopes), and the
     parameter names and shapes. The snapshot is committed as a fixture.
   - A generator turns the snapshot into Rust code: the family's slot list,
     topology checks, and the state-dict mapping for the candle loader.
   - The generated code is a starting point. We adjust it by hand, for example
     turning a traced constant into a config value for MoSR, GateRV2 and GateRV3,
     whose layouts vary. Then we commit it.
   - Tests check the Rust layout against the snapshot. A Resselt change shows up
     as a snapshot diff, and the generator can be rerun to see what moved.
5. **Optional, later:** candle forward passes as an FP32 CPU reference for testing
   the CUDA kernels without PyTorch.

## Order

SMoSR, MoESR, FiGSR, GFISRv2, MoSR, GateRV2, GateRV3. These go from the simplest
layout to the configurable ones, and GateRV3 goes last because of its schedule.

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
- **Pickle coverage:** checkpoints with wrapper keys (`params_ema`, `state_dict`)
  or unusual pickles may not load with candle's reader.
- **Detection parity:** the Rust code must accept and reject exactly the
  configurations Resselt plus the Python packers do. The rejected checkpoints
  and the configurable families cover this.
