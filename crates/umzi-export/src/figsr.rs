//! Pack a FiGSR model, rebuilt from its checkpoint by the generated code, into
//! the native weight layout. The output matches `_figsr.py` byte for byte.
//!
//! The generated code runs the traced forward of `FIGSR`, `UniUpsampleV3` and
//! the body `Sequential`s and calls into this module for the convolutions that
//! stay outside the fused blocks. The CUDA kernel fuses `GatedCNNBlock`, so it
//! is lowered by hand. The weights are written in forward order, each at a
//! 256-byte boundary, as float32 and without a schedule.

use candle_core::{DType, Tensor};

use crate::checkpoint::State;
use crate::generated::figsr::{FIGSR, GatedCNNBlock, RMSNorm};
use crate::nn::{self, Forward, Loader, Settings, Value};
use crate::{Result, unsupported};

pub const FAMILY: u32 = 6;
pub const SCHEMA: u32 = 1;

/// Input and output channels, scale, reflection padding, alignment, base width,
/// blocks per group, hidden width, Fourier width, and square and band kernels.
const CONFIG: [u32; 11] = [3, 3, 2, 4, 2, 32, 12, 80, 8, 13, 17];
const SCALE: usize = 2;
const BLOCKS: usize = 12;

/// Input lanes, output lanes, kernel height and width, groups.
type Filter = [usize; 5];
const HEAD: Filter = [8, 32, 3, 3, 1];
/// `fc1`, `fpe`, `fdc`, `convhw`, `convw`, `convh`, `fc2` of every block.
const BLOCK_FILTERS: [Filter; 7] = [
    [32, 160, 3, 3, 1],
    [16, 16, 3, 3, 16],
    [16, 16, 1, 1, 1],
    [8, 8, 13, 13, 1],
    [8, 8, 1, 17, 1],
    [8, 8, 17, 1, 1],
    [80, 32, 3, 3, 1],
];
/// The convolution after the last block, `cat_to_dim`, and the pixel-shuffle convolution.
const TAIL: [Filter; 3] = [[32, 32, 3, 3, 1], [96, 32, 1, 1, 1], [32, 16, 3, 3, 1]];

pub(crate) fn export(state: &State) -> Result<crate::Model> {
    let mut loader = Loader::new(state, |_| false);
    let model = FIGSR::load(&mut loader, "", &[])?;
    loader.finish()?;
    check(&model)?;

    let mut b = Lowering::default();
    let output = model.forward(&mut b, vec![Value::Tensor(0)])?;
    if !matches!(output, Value::Tensor(_)) || b.convs != 4 || b.blocks != 2 * BLOCKS {
        return Err(unsupported(
            "The FiGSR forward must run its head, 24 blocks and tail convolutions once each",
        ));
    }
    let architecture = CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(crate::Model {
        family: FAMILY,
        schema: SCHEMA,
        sections: vec![(1, architecture), (3, b.weights)],
    })
}

/// The topology the native FiGSR kernel supports.
fn check(model: &FIGSR) -> Result<()> {
    // `MetaUpsample` is `[version, upsampler, scale, in, out, mid, groups]`, and Resselt
    // builds the upscaler from it. Only the direct pixel shuffle at 2x has the kernel's layout.
    let meta = floats(&model.upscale.MetaUpsample)?;
    // Resselt indexes a list with these values, so floating-point metadata fails there.
    let float = matches!(
        model.upscale.MetaUpsample.dtype(),
        DType::F16 | DType::BF16 | DType::F32 | DType::F64
    );
    if float || meta.len() != 7 || meta[1] != 1.0 || meta[2] != SCALE as f64 || meta[4] != 3.0 {
        return Err(unsupported(format!(
            "Unsupported FiGSR upscaler {meta:?}: expected direct pixel shuffle, scale 2 and RGB output"
        )));
    }
    if model.int("pad")? != i64::from(CONFIG[4])
        || model.int("scale")? != SCALE as i64
        || model.upscale._1.int("upscale_factor")? != SCALE as i64
        || model.gfisr_body_half.len() != BLOCKS
        || model.shift.dims() != [1, 3, 1, 1]
        || model.scale_norm.dims() != [1, 3, 1, 1]
        || floats(&model.scale_norm)?.contains(&0.0)
    {
        return Err(unsupported("Unsupported FiGSR topology"));
    }
    Ok(())
}

fn floats(tensor: &Tensor) -> Result<Vec<f64>> {
    Ok(tensor
        .flatten_all()?
        .to_dtype(DType::F64)?
        .to_vec1::<f64>()?)
}

#[derive(Default)]
pub struct Lowering {
    weights: Vec<u8>,
    /// The tensors that opened the model, to match them against the closing affine.
    shift: Option<Tensor>,
    scale_norm: Option<Tensor>,
    convs: usize,
    blocks: usize,
    tensors: i32,
}

impl Lowering {
    fn fresh(&mut self) -> Value {
        self.tensors += 1;
        Value::Tensor(self.tensors)
    }

    /// Append a tensor at the next 256-byte boundary as little-endian float32.
    fn add(&mut self, tensor: &Tensor) -> Result<()> {
        let values = tensor
            .contiguous()?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(unsupported("Non-finite FiGSR parameter after conversion"));
        }
        self.weights
            .resize(self.weights.len().next_multiple_of(256), 0);
        self.weights
            .extend(values.iter().flat_map(|v| v.to_le_bytes()));
        Ok(())
    }

    /// Pack a convolution into `filter` lanes, zero-padding the missing channels.
    fn convolution(
        &mut self,
        layer: &nn::Conv2d,
        filter: Filter,
        input: Option<usize>,
        output: Option<usize>,
    ) -> Result<()> {
        let [cin, cout, kh, kw, groups] = filter;
        let (input, output) = (input.unwrap_or(cin), output.unwrap_or(cout));
        let (Some(bias), true) = (
            &layer.bias,
            layer.weight.dims() == [output, input / groups, kh, kw],
        ) else {
            return Err(unsupported(format!(
                "Unsupported FiGSR convolution for packed shape {filter:?}: {}",
                layer.path
            )));
        };
        if bias.dims() != [output] {
            return Err(unsupported(format!(
                "Unsupported FiGSR convolution bias: {}",
                layer.path
            )));
        }
        let weight = layer
            .weight
            .pad_with_zeros(1, 0, (cin - input) / groups)?
            .pad_with_zeros(0, 0, cout - output)?;
        self.add(&weight.permute((0, 2, 3, 1))?)?;
        self.add(&bias.pad_with_zeros(0, 0, cout - output)?)
    }

    fn norm(&mut self, layer: &RMSNorm, channels: usize) -> Result<()> {
        let [scale, offset, eps, rms] = [&layer.scale, &layer.offset, &layer.eps, &layer.rms];
        if scale.dims() != [channels]
            || offset.dims() != [channels]
            || eps.dims() != [1]
            || rms.dims() != [1]
            || !floats(eps)?.iter().chain(&floats(rms)?).all(|&v| v > 0.0)
        {
            return Err(unsupported(format!(
                "Unsupported FiGSR RMS normalization: {}",
                layer.path
            )));
        }
        let parts = [scale, offset, eps, rms]
            .into_iter()
            .map(|t| t.to_dtype(DType::F32))
            .collect::<candle_core::Result<Vec<_>>>()?;
        self.add(&Tensor::cat(&parts, 0)?)
    }

    fn block(&mut self, block: &GatedCNNBlock) -> Result<()> {
        let unit = &block.conv.fu;
        if unit.gelu.text("approximate")? != "none" {
            return Err(unsupported(format!(
                "Unsupported FiGSR block {}",
                block.path
            )));
        }
        self.norm(&block.norm, 32)?;
        self.norm(&unit.rn, 16)?;
        self.norm(&unit.post_norm, 8)?;
        let layers = [
            &block.fc1,
            &unit.fpe,
            &unit.fdc,
            &block.conv.convhw,
            &block.conv.convw,
            &block.conv.convh,
            &block.fc2,
        ];
        for (layer, filter) in layers.into_iter().zip(BLOCK_FILTERS) {
            self.convolution(layer, filter, None, None)?;
        }
        self.blocks += 1;
        Ok(())
    }

    /// Python functions the generated forwards call.
    pub fn call_function(
        &mut self,
        name: &str,
        args: Vec<Value>,
        kwargs: Vec<(&str, Value)>,
    ) -> Result<Value> {
        let arithmetic = |f: fn(i64, i64) -> Option<i64>, args: &[Value]| match args {
            [Value::Int(Some(a)), Value::Int(Some(b))] => Ok(Value::Int(f(*a, *b))),
            [Value::Int(_), Value::Int(_)] => Ok(Value::Int(None)),
            _ => Err(unsupported(format!(
                "Unsupported FiGSR {name} arguments: {args:?}"
            ))),
        };
        match (name, args.as_slice()) {
            // The model opens with `(x - shift) / scale_norm` and closes with the inverse.
            ("operator.sub", [Value::Tensor(_), Value::Param(shift)]) => {
                self.shift = Some(shift.clone());
                Ok(self.fresh())
            }
            ("operator.truediv", [Value::Tensor(_), Value::Param(scale_norm)]) => {
                let Some(shift) = self.shift.clone() else {
                    return Err(unsupported("FiGSR scale_norm applied before shift"));
                };
                let packed = Tensor::cat(
                    &[
                        &shift.flatten_all()?.to_dtype(DType::F32)?,
                        &scale_norm.flatten_all()?.to_dtype(DType::F32)?,
                    ],
                    0,
                )?;
                self.add(&packed)?;
                self.scale_norm = Some(scale_norm.clone());
                Ok(self.fresh())
            }
            ("operator.mul", [Value::Tensor(_), Value::Param(p)])
                if self.scale_norm.as_ref().is_some_and(|s| s.id() == p.id()) =>
            {
                Ok(self.fresh())
            }
            ("operator.add", [Value::Tensor(_), Value::Param(p)])
                if self.shift.as_ref().is_some_and(|s| s.id() == p.id()) =>
            {
                Ok(self.fresh())
            }
            // Image sizes are not fixed in a package; only their rank matters.
            ("builtins.getattr", [Value::Tensor(_), Value::Str("shape")]) => {
                Ok(Value::List(vec![Value::Int(None); 4]))
            }
            ("operator.getitem", [Value::List(items), Value::Int(Some(i))]) => usize::try_from(*i)
                .ok()
                .and_then(|i| items.get(i).cloned())
                .ok_or_else(|| unsupported(format!("Index {i} out of range"))),
            // Cropping the padded output back to the input size is the tiler's job.
            ("operator.getitem", [tensor @ Value::Tensor(_), Value::List(_)]) => Ok(tensor.clone()),
            ("operator.add", [Value::Int(_), Value::Int(_)]) => arithmetic(i64::checked_add, &args),
            ("operator.mod", [..]) => arithmetic(i64::checked_rem, &args),
            ("operator.sub", [Value::Int(_), Value::Int(_)]) => arithmetic(i64::checked_sub, &args),
            ("operator.mul", [Value::Int(_), Value::Int(_)]) => arithmetic(i64::checked_mul, &args),
            // The tiler pads input to the package alignment before inference.
            ("torch.nn.functional.pad", [tensor @ Value::Tensor(_), _])
                if kwargs
                    .iter()
                    .any(|(k, v)| *k == "mode" && matches!(v, Value::Str("reflect"))) =>
            {
                Ok(tensor.clone())
            }
            ("torch.cat", [Value::List(items)])
                if items.len() == 3
                    && items.iter().all(|v| matches!(v, Value::Tensor(_)))
                    && kwargs
                        .iter()
                        .any(|(k, v)| *k == "dim" && matches!(v, Value::Int(Some(1)))) =>
            {
                Ok(self.fresh())
            }
            _ => Err(unsupported(format!(
                "FiGSR export does not support {name}({args:?})"
            ))),
        }
    }
}

impl Forward<Lowering> for nn::Conv2d {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        if !matches!(nn::single(args)?, Value::Tensor(_)) {
            return Err(unsupported(format!(
                "Expected a FiGSR tensor for {}",
                self.path
            )));
        }
        // The convolutions outside the blocks run in this order: head, last body
        // convolution, `cat_to_dim`, and the pixel-shuffle convolution.
        let (filter, input, output) = match b.convs {
            0 => (HEAD, Some(3), None),
            1 => (TAIL[0], None, None),
            2 => (TAIL[1], None, None),
            3 => (TAIL[2], None, Some(3 * SCALE * SCALE)),
            _ => return Err(unsupported("Unexpected FiGSR convolution")),
        };
        b.convolution(self, filter, input, output)?;
        b.convs += 1;
        Ok(b.fresh())
    }
}

impl Forward<Lowering> for nn::PixelShuffle {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        // The kernel writes the shuffled output directly.
        if self.int("upscale_factor")? != SCALE as i64 {
            return Err(unsupported(format!(
                "Unsupported FiGSR pixel shuffle: {}",
                self.path
            )));
        }
        nn::single(args)
    }
}

impl Forward<Lowering> for GatedCNNBlock {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        if !matches!(nn::single(args)?, Value::Tensor(_)) {
            return Err(unsupported(format!(
                "Expected a FiGSR tensor for {}",
                self.path
            )));
        }
        b.block(self)?;
        Ok(b.fresh())
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    fn conv(out: usize, input: usize, k: usize) -> nn::Conv2d {
        let ones = |dims: &[usize]| Tensor::ones(dims, DType::F16, &Device::Cpu).unwrap();
        nn::Conv2d {
            path: "test".into(),
            attrs: &[],
            weight: ones(&[out, input, k, k]),
            bias: Some(ones(&[out])),
        }
    }

    #[test]
    fn packs_float32_at_256_byte_boundaries_with_padded_lanes() {
        let mut b = Lowering::default();
        // The head has 3 input channels in 8 lanes, so the weight grows to 32 * 3 * 3 * 8 floats.
        b.convolution(&conv(32, 3, 3), HEAD, Some(3), None).unwrap();
        let weight = 32 * 9 * 8 * 4;
        assert_eq!(b.weights.len(), weight + 128);
        let ones = b.weights[..weight]
            .chunks(4)
            .filter(|v| *v == 1f32.to_le_bytes())
            .count();
        assert_eq!(ones, 32 * 9 * 3);
        assert!(b.convolution(&conv(32, 4, 3), HEAD, Some(3), None).is_err());
        let nan = Tensor::new(&[f32::NAN], &Device::Cpu).unwrap();
        assert!(b.add(&nan).is_err());
    }
}
