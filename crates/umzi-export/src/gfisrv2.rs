//! Lower a GFISRv2 model, rebuilt from its checkpoint by the generated code,
//! into the packed FP32 weights of the native kernel.
//!
//! The generated code runs the traced forward of `GFISRV2`, its body and its
//! upsampler, and calls into this module for the convolutions and for the
//! gated blocks the CUDA kernel fuses. Weights are written in forward order,
//! which is the order of `_gfisrv2.py`, and the output matches it byte for byte.

use candle_core::{DType, Tensor};

use crate::checkpoint::State;
use crate::generated::gfisrv2::{
    FourierUnit, GFISRV2, GatedCNNBlock, InceptionDWConv2dDwconvH, InceptionDWConv2dDwconvHw,
    InceptionDWConv2dDwconvW, InceptionDWConv2dPconv, RMSNorm,
};
use crate::nn::{self, Attr, Forward, Loader, Settings, Value};
use crate::{Result, unsupported};

pub const FAMILY: u32 = 2;
pub const SCHEMA: u32 = 1;

// Input channels, output channels, scale, base width, blocks, gated hidden
// width and Fourier branch width of the one topology the kernel supports.
const CONFIG: [u32; 7] = [3, 3, 4, 48, 24, 128, 30];
const NORM_EPS: f64 = 1e-6;
/// Index of "pixelshuffledirect" in Resselt's upsampler list.
const PIXEL_SHUFFLE_DIRECT: f64 = 1.0;

const fn config(index: usize) -> usize {
    CONFIG[index] as usize
}

pub(crate) fn export(state: &State) -> Result<crate::Model> {
    let mut loader = Loader::new(state, |_| false);
    let model = GFISRV2::load(&mut loader, "", &[])?;
    loader.finish()?;
    check(&model)?;

    let mut b = Lowering {
        weights: Vec::new(),
        blocks: 0,
    };
    // A traced tensor is its channel count: the schedule is fixed by the config.
    let output = model.forward(&mut b, vec![Value::Tensor(CONFIG[0] as i32)])?;
    if !matches!(output, Value::Tensor(c) if c as usize == config(1)) || b.blocks != config(4) {
        return Err(unsupported(
            "The GFISRv2 forward must end in its RGB output after the configured blocks",
        ));
    }
    Ok(crate::Model {
        family: FAMILY,
        schema: SCHEMA,
        sections: vec![
            (1, CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect()),
            (3, b.weights),
        ],
    })
}

/// The topology the native GFISRv2 kernel supports. Resselt builds the model
/// from `MetaUpsample` and the checkpoint's shapes, so this is what it accepts.
fn check(model: &GFISRV2) -> Result<()> {
    let [cin, cout, scale, dim, ..] = [0, 1, 2, 3].map(config);
    let meta = model
        .upscale
        .MetaUpsample
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    // The first and last entries and the mid width do not shape this model.
    let [_, upsampler, meta_scale, meta_dim, meta_out, _, _] = meta[..] else {
        return Err(unsupported("GFISRv2 MetaUpsample must have 7 entries"));
    };
    #[allow(clippy::float_cmp)]
    let meta_ok = (upsampler, meta_scale, meta_dim, meta_out)
        == (PIXEL_SHUFFLE_DIRECT, scale as f64, dim as f64, cout as f64);
    let body = &model.gfisr_body;
    if model.int("scale")? != scale as i64
        || !meta_ok
        || model.in_to_dim.weight.dims() != [dim, cin, 3, 3]
        || body._24.weight.dims() != [2 * dim, dim, 3, 3]
        || body._26.weight.dims() != [dim, 2 * dim, 3, 3]
        || model.upscale._0.weight.dims() != [cout * scale * scale, dim, 3, 3]
        || model.upscale._1.int("upscale_factor")? != scale as i64
    {
        return Err(unsupported("Unsupported GFISRv2 topology"));
    }
    Ok(())
}

pub struct Lowering {
    weights: Vec<u8>,
    blocks: usize,
}

fn channels(value: &Value) -> Result<usize> {
    match value {
        Value::Tensor(c) => Ok(*c as usize),
        other => Err(unsupported(format!(
            "Expected a GFISRv2 tensor, got {other:?}"
        ))),
    }
}

/// A branch of the Inception convolution: the Fourier unit or a depthwise convolution.
#[derive(Clone, Copy)]
enum Branch<'a> {
    Unit(&'a FourierUnit),
    Conv(&'a nn::Conv2d),
}

macro_rules! branch {
    ($($ty:ident),*) => {$(
        impl<'a> From<&'a $ty> for Branch<'a> {
            fn from(branch: &'a $ty) -> Self {
                match branch {
                    $ty::FourierUnit(unit) => Branch::Unit(unit),
                    $ty::Conv2d(conv) => Branch::Conv(conv),
                }
            }
        }
    )*};
}

branch!(
    InceptionDWConv2dPconv,
    InceptionDWConv2dDwconvHw,
    InceptionDWConv2dDwconvW,
    InceptionDWConv2dDwconvH
);

/// Block `shift` stores its branches rotated by `shift`; put the Fourier unit first again.
fn canonical<T: Copy>(branches: [T; 4], shift: usize) -> [T; 4] {
    std::array::from_fn(|i| branches[(i + 4 - shift % 4) % 4])
}

/// A recorded setting, when there is one, must equal `expected`. Settings that
/// vary across the model's instances are not recorded; the weights pin those.
fn recorded(layer: &nn::Conv2d, key: &str, expected: &[i64]) -> bool {
    match layer.attr(key) {
        None => true,
        Some(Attr::Ints(found)) => found == expected,
        Some(_) => false,
    }
}

impl Lowering {
    /// Append a tensor as FP32 at the next 256-byte boundary.
    fn add(&mut self, tensor: &Tensor) -> Result<()> {
        let data = tensor
            .contiguous()?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        self.weights
            .resize(self.weights.len().next_multiple_of(256), 0);
        self.weights
            .extend(data.iter().flat_map(|v| v.to_le_bytes()));
        Ok(())
    }

    fn norm(&mut self, layer: &RMSNorm, channels: usize) -> Result<()> {
        let shape = [channels, 1, 1];
        if layer.float("eps")? != NORM_EPS
            || layer.scale.dims() != shape
            || layer.offset.dims() != shape
        {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 RMSNorm: {}",
                layer.path
            )));
        }
        self.add(&layer.scale)?;
        self.add(&layer.offset)
    }

    fn conv(
        &mut self,
        layer: &nn::Conv2d,
        cin: usize,
        cout: usize,
        kernel: [usize; 2],
        groups: usize,
    ) -> Result<()> {
        let [kh, kw] = kernel.map(|k| k as i64);
        let settings = [
            ("in_channels", [cin as i64]),
            ("out_channels", [cout as i64]),
            ("groups", [groups as i64]),
        ];
        let pairs = [
            ("kernel_size", [kh, kw]),
            ("padding", [kh / 2, kw / 2]),
            ("stride", [1, 1]),
            ("dilation", [1, 1]),
        ];
        let bias_ok = layer.bias.as_ref().is_some_and(|b| b.dims() == [cout]);
        if layer.weight.dims() != [cout, cin / groups, kernel[0], kernel[1]]
            || !bias_ok
            || layer
                .attr("padding_mode")
                .is_some_and(|mode| mode != Attr::Str("zeros"))
            || !settings
                .iter()
                .all(|(key, want)| recorded(layer, key, want))
            || !pairs.iter().all(|(key, want)| recorded(layer, key, want))
        {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 convolution: {}",
                layer.path
            )));
        }
        self.add(&layer.weight)?;
        self.add(layer.bias.as_ref().expect("checked above"))
    }

    fn block(&mut self, layer: &GatedCNNBlock) -> Result<()> {
        let [_, _, _, dim, _, hidden, fourier] = [0, 1, 2, 3, 4, 5, 6].map(config);
        let index = self.blocks;
        self.blocks += 1;
        let band = (dim - fourier) / 3;
        if layer.ints("split_indices")? != [hidden as i64, (hidden - dim) as i64, dim as i64]
            || layer.gamma.dims() != [1, dim, 1, 1]
        {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 block {index}: {}",
                layer.path
            )));
        }
        let conv = &layer.conv;
        let branches = [
            Branch::from(&conv.pconv),
            Branch::from(&conv.dwconv_hw),
            Branch::from(&conv.dwconv_w),
            Branch::from(&conv.dwconv_h),
        ];
        let [
            Branch::Unit(unit),
            Branch::Conv(square),
            Branch::Conv(row),
            Branch::Conv(column),
        ] = canonical(branches, index % 4)
        else {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 inception rotation in block {index}"
            )));
        };
        let packed = 2 * fourier;
        self.norm(&layer.norm, dim)?;
        self.conv(&layer.fc1, dim, 2 * hidden, [3, 3], 1)?;
        self.norm(&unit.rn, packed)?;
        self.conv(&unit.fpe, packed, packed, [3, 3], packed)?;
        self.conv(&unit.fdc, packed, packed, [1, 1], 1)?;
        self.norm(&unit.post_norm, fourier)?;
        self.conv(square, band, band, [3, 3], band)?;
        self.conv(row, band, band, [1, 11], band)?;
        self.conv(column, band, band, [11, 1], band)?;
        self.conv(&layer.fc2, hidden, dim, [3, 3], 1)?;
        self.add(&layer.gamma)
    }

    /// Python functions the generated forwards call.
    pub fn call_function(
        &mut self,
        name: &str,
        args: Vec<Value>,
        _: Vec<(&str, Value)>,
    ) -> Result<Value> {
        match (name, args.as_slice()) {
            // Image sizes are not fixed in a package; only their rank matters.
            ("builtins.getattr", [Value::Tensor(_), Value::Str("shape")]) => {
                Ok(Value::List(vec![Value::Int(None); 4]))
            }
            ("operator.getitem", [Value::List(items), Value::Int(Some(i))]) => usize::try_from(*i)
                .ok()
                .and_then(|i| items.get(i).cloned())
                .ok_or_else(|| unsupported(format!("Index {i} out of range"))),
            // Cropping the output back to the scaled input size is the tiler's job.
            ("operator.getitem", [tensor @ Value::Tensor(_), Value::List(crop)])
                if crop.len() == 4 =>
            {
                Ok(tensor.clone())
            }
            ("operator.mul", [Value::Int(a), Value::Int(b)]) => {
                Ok(Value::Int(a.zip(*b).and_then(|(a, b)| a.checked_mul(b))))
            }
            ("operator.add", [Value::Tensor(a), Value::Tensor(b)]) if a == b => {
                Ok(Value::Tensor(*a))
            }
            _ => Err(unsupported(format!(
                "GFISRv2 export does not support {name}({args:?})"
            ))),
        }
    }
}

impl Forward<Lowering> for nn::Conv2d {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let cin = channels(&nn::single(args)?)?;
        let [cout, ..] = self.weight.dims() else {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 convolution: {}",
                self.path
            )));
        };
        b.conv(self, cin, *cout, [3, 3], 1)?;
        Ok(Value::Tensor(*cout as i32))
    }
}

impl Forward<Lowering> for nn::SiLU {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        nn::single(args)
    }
}

impl Forward<Lowering> for nn::PixelShuffle {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let cin = channels(&nn::single(args)?)?;
        let factor = self.int("upscale_factor")? as usize;
        if factor != config(2) || cin % (factor * factor) != 0 {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 pixel shuffle: {}",
                self.path
            )));
        }
        Ok(Value::Tensor((cin / (factor * factor)) as i32))
    }
}

impl Forward<Lowering> for GatedCNNBlock {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let input = nn::single(args)?;
        if channels(&input)? != config(3) {
            return Err(unsupported(format!(
                "Unsupported GFISRv2 block input: {}",
                self.path
            )));
        }
        b.block(self)?;
        Ok(input)
    }
}

#[cfg(test)]
mod tests {
    use super::canonical;

    #[test]
    fn rotation_puts_the_first_branch_back_in_front() {
        // Block `shift` stores the canonical list [0, 1, 2, 3] rotated left by `shift`.
        for shift in 0..8 {
            let stored: [usize; 4] = std::array::from_fn(|i| (i + shift) % 4);
            assert_eq!(canonical(stored, shift), [0, 1, 2, 3], "shift {shift}");
        }
    }
}
