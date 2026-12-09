//! Lower a MoESR model, rebuilt from its checkpoint by the generated code,
//! into the native packed weights.
//!
//! The generated code runs the traced forward of the container classes
//! (`MoESR`, `Blocks`, `MSG` and the shuffle sequences) and calls into this
//! module for the gated block the CUDA kernel fuses. Weights are packed in
//! forward order. The output matches `_moesr.py` byte for byte.

use candle_core::{DType, Tensor};
use half::f16;

use crate::checkpoint::State;
use crate::generated::moesr::{GatedCNNBlock, MoESR};
use crate::nn::{self, Forward, Loader, Settings, Value};
use crate::{Result, unsupported};

pub const FAMILY: u32 = 4;
pub const SCHEMA: u32 = 1;

/// Input and output channels, scale, alignment, width, groups, full and
/// reduced blocks per group, and their hidden widths (`MOESR_CONFIG`).
const CONFIG: [usize; 10] = [3, 3, 4, 2, 64, 9, 4, 3, 170, 96];
const SCALE: usize = CONFIG[2];
const NORM_EPS: f64 = 1e-6;
const LEAKY_SLOPE: f64 = 0.1;
/// The width of each depthwise branch in a gated block's convolution.
const BRANCH: usize = 8;

pub(crate) fn export(state: &State) -> Result<crate::Model> {
    let mut loader = Loader::new(state, |_| false);
    let model = MoESR::load(&mut loader, "", &[])?;
    loader.finish()?;
    check(&model)?;

    let mut b = Lowering::default();
    b.channels.push(CONFIG[0]);
    let output = model.forward(&mut b, vec![Value::Tensor(0)])?;
    if !matches!(output, Value::Tensor(t) if b.channels[t as usize] == CONFIG[1]) {
        return Err(unsupported("The MoESR forward must end in its RGB output"));
    }
    if b.sizes != parameter_sizes() {
        return Err(unsupported(
            "Packed MoESR parameters differ from the native schema",
        ));
    }
    let architecture = CONFIG.iter().flat_map(|v| (*v as u32).to_le_bytes());
    Ok(crate::Model {
        family: FAMILY,
        schema: SCHEMA,
        sections: vec![(1, architecture.collect()), (3, b.weights)],
    })
}

/// The topology the native MoESR kernel supports.
fn check(model: &MoESR) -> Result<()> {
    let [_, _, _, _, _, groups, full, reduced, ..] = CONFIG;
    if model.blocks.len() != groups
        || model
            .blocks
            .iter()
            .any(|group| group.blocks.len() != full || group.msg.gated.len() != reduced)
    {
        return Err(unsupported("Unsupported MoESR topology"));
    }
    // Resselt builds the upsampler from this buffer: version, method, scale,
    // input width, output channels, mid width and DySample groups. Only the
    // direct pixel shuffle (method 1) at 4x with RGB output is supported.
    let meta = model.upscale.MetaUpsample.flatten_all()?;
    let meta = meta.to_dtype(DType::F64)?.to_vec1::<f64>()?;
    if meta.len() != 7 || meta[1] != 1.0 || meta[2] != SCALE as f64 || meta[4] != CONFIG[1] as f64 {
        return Err(unsupported(
            "MoESR requires direct 4x pixel shuffle with RGB output",
        ));
    }
    Ok(())
}

/// Packed parameter sizes in bytes, in forward order (`moesr_parameter_sizes`).
fn parameter_sizes() -> Vec<usize> {
    let [
        cin,
        _,
        _,
        _,
        dim,
        groups,
        full,
        reduced,
        full_hidden,
        reduced_hidden,
    ] = CONFIG;
    let convolution = |cin: usize, cout: usize| [cin * cout * 9 * 2, cout * 4];
    let block = |hidden: usize| {
        let mut sizes = vec![dim * 4, dim * 4];
        sizes.extend(convolution(dim, 2 * hidden));
        for taps in [9, 11, 11] {
            sizes.extend([BRANCH * taps * 4, BRANCH * 4]);
        }
        sizes.extend(convolution(hidden, dim));
        sizes.push(dim * 4);
        sizes
    };
    let mut sizes = convolution(cin, dim).to_vec();
    for _ in 0..groups {
        sizes.extend(block(full_hidden).repeat(full));
        sizes.extend(convolution(dim, dim / 4));
        sizes.extend(block(reduced_hidden).repeat(reduced));
        sizes.extend(convolution(dim, 4 * dim));
    }
    sizes.extend(convolution(dim, CONFIG[1] * SCALE * SCALE));
    sizes
}

/// The packed weights, and the channel count of each scheduled tensor.
#[derive(Default)]
pub struct Lowering {
    weights: Vec<u8>,
    sizes: Vec<usize>,
    channels: Vec<usize>,
}

fn tensor(value: &Value) -> Result<i32> {
    match value {
        Value::Tensor(t) => Ok(*t),
        other => Err(unsupported(format!(
            "Expected a MoESR tensor, got {other:?}"
        ))),
    }
}

impl Lowering {
    /// Append a tensor at the next 256-byte boundary, as float16 or float32.
    /// Values round to float32 first.
    fn add(&mut self, value: &Tensor, half: bool) -> Result<()> {
        let start = self.weights.len().next_multiple_of(256);
        self.weights.resize(start, 0);
        let value = value
            .contiguous()?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if half {
            let bytes = value.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes());
            self.weights.extend(bytes);
        } else {
            let bytes = value.iter().flat_map(|v| v.to_le_bytes());
            self.weights.extend(bytes);
        }
        self.sizes.push(self.weights.len() - start);
        Ok(())
    }

    fn tensor(&mut self, channels: usize) -> Value {
        self.channels.push(channels);
        Value::Tensor(self.channels.len() as i32 - 1)
    }

    /// Check a convolution against what the kernel supports and pack it:
    /// dense weights as float16 OHWI, depthwise weights as float32.
    fn conv(
        &mut self,
        layer: &nn::Conv2d,
        cin: usize,
        cout: usize,
        kernel: [usize; 2],
        groups: usize,
    ) -> Result<()> {
        let ints = |values: [usize; 2]| values.map(|v| v as i64);
        let [padding_h, padding_w] = kernel.map(|k| k / 2);
        if layer.weight.dims() != [cout, cin / groups, kernel[0], kernel[1]]
            || layer.bias.is_none()
            || layer.int("groups")? != groups as i64
            || layer.ints("kernel_size")? != ints(kernel)
            || layer.ints("padding")? != ints([padding_h, padding_w])
            || layer.ints("stride")? != [1, 1]
            || layer.ints("dilation")? != [1, 1]
            || layer.text("padding_mode")? != "zeros"
        {
            return Err(unsupported(format!(
                "Unsupported MoESR convolution: {}",
                layer.path
            )));
        }
        if groups == 1 {
            self.add(&layer.weight.permute((0, 2, 3, 1))?, true)?;
        } else {
            self.add(&layer.weight, false)?;
        }
        if let Some(bias) = &layer.bias {
            self.add(bias, false)?;
        }
        Ok(())
    }

    fn gated(&mut self, a: i32, block: &GatedCNNBlock) -> Result<Value> {
        let dim = self.channels[a as usize];
        // Where a block sits in the model fixes its hidden width, which the
        // convolution checks below hold the weights to.
        let split = block.ints("split_indices")?;
        let hidden = split[0] as usize;
        if split != [hidden as i64, hidden as i64 - dim as i64, dim as i64]
            || block.conv.ints("split_indexes")? != [40, 8, 8, 8]
            || block.norm.float("eps")? != NORM_EPS
            || block.gamma.dims() != [1, dim, 1, 1]
        {
            return Err(unsupported(format!(
                "Unsupported MoESR gated block: {}",
                block.path
            )));
        }
        self.add(&block.norm.weight, false)?;
        self.add(&block.norm.bias, false)?;
        self.conv(&block.fc1, dim, 2 * hidden, [3, 3], 1)?;
        let conv = &block.conv;
        self.conv(&conv.dwconv_hw, BRANCH, BRANCH, [3, 3], BRANCH)?;
        self.conv(&conv.dwconv_w, BRANCH, BRANCH, [1, 11], BRANCH)?;
        self.conv(&conv.dwconv_h, BRANCH, BRANCH, [11, 1], BRANCH)?;
        self.conv(&block.fc2, hidden, dim, [3, 3], 1)?;
        self.add(&block.gamma, false)?;
        Ok(self.tensor(dim))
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
                "Unsupported MoESR {name} arguments: {args:?}"
            ))),
        };
        match (name, args.as_slice()) {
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
            ("operator.mod", [..]) => arithmetic(i64::checked_rem, &args),
            ("operator.sub", [..]) => arithmetic(i64::checked_sub, &args),
            ("operator.mul", [..]) => arithmetic(i64::checked_mul, &args),
            // The tiler pads input to the package alignment before inference.
            ("torch.nn.functional.pad", [tensor @ Value::Tensor(_), _])
                if kwargs
                    .iter()
                    .any(|(k, v)| *k == "mode" && matches!(v, Value::Str("reflect"))) =>
            {
                Ok(tensor.clone())
            }
            // Residual sums, which the kernel fuses into the layer before them.
            ("operator.add", [Value::Tensor(a), Value::Tensor(b)])
                if self.channels[*a as usize] == self.channels[*b as usize] =>
            {
                Ok(Value::Tensor(*b))
            }
            _ => Err(unsupported(format!(
                "MoESR export does not support {name}({args:?})"
            ))),
        }
    }

    pub fn call_method(
        &mut self,
        name: &str,
        args: Vec<Value>,
        _: Vec<(&str, Value)>,
    ) -> Result<Value> {
        Err(unsupported(format!(
            "MoESR export does not support method {name}({args:?})"
        )))
    }
}

impl Forward<Lowering> for nn::Conv2d {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        let kernel = self.ints("kernel_size")?.iter().map(|k| *k as usize);
        let [k0, k1] = <[usize; 2]>::try_from(kernel.collect::<Vec<_>>())
            .map_err(|_| unsupported(format!("Unsupported MoESR convolution: {}", self.path)))?;
        let cout = self.weight.dims()[0];
        b.conv(self, b.channels[a as usize], cout, [k0, k1], 1)?;
        Ok(b.tensor(cout))
    }
}

impl Forward<Lowering> for nn::PixelUnshuffle {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        if self.int("downscale_factor")? != 2 {
            return Err(unsupported(format!(
                "Unsupported MoESR pixel unshuffle: {}",
                self.path
            )));
        }
        Ok(b.tensor(b.channels[a as usize] * 4))
    }
}

impl Forward<Lowering> for nn::PixelShuffle {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        // The multiscale branch shuffles 2x; the output shuffles by the scale.
        let factor = self.int("upscale_factor")? as usize;
        let channels = b.channels[a as usize];
        if ![2, SCALE].contains(&factor) || !channels.is_multiple_of(factor * factor) {
            return Err(unsupported(format!(
                "Unsupported MoESR pixel shuffle: {}",
                self.path
            )));
        }
        Ok(b.tensor(channels / (factor * factor)))
    }
}

impl Forward<Lowering> for nn::LeakyReLU {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        if self.float("negative_slope")? != LEAKY_SLOPE {
            return Err(unsupported(format!(
                "Unsupported MoESR leaky ReLU: {}",
                self.path
            )));
        }
        nn::single(args)
    }
}

impl Forward<Lowering> for GatedCNNBlock {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        b.gated(a, self)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn weights_align_and_permute() {
        let mut b = Lowering::default();
        let weight = Tensor::arange(0f32, 8., &Device::Cpu)
            .unwrap()
            .reshape((2, 1, 2, 2))
            .unwrap();
        b.add(&weight.permute((0, 2, 3, 1)).unwrap(), true).unwrap();
        b.add(&weight, false).unwrap();
        assert_eq!(b.sizes, [16, 32]);
        assert_eq!(b.weights.len(), 256 + 32);
        assert_eq!(b.weights[2..4], f16::from_f32(1.).to_le_bytes());
        assert_eq!(b.weights[256..260], 0f32.to_le_bytes());
    }

    #[test]
    fn parameter_sizes_cover_the_model() {
        // Per group: 7 gated blocks of 13 tensors, and 2 convolutions of 2.
        assert_eq!(parameter_sizes().len(), 2 + 9 * (7 * 13 + 2 * 2) + 2);
    }
}
