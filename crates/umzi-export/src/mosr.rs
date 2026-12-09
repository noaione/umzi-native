//! Lower a MoSR model, rebuilt from its checkpoint by the generated code, into
//! the native architecture record and packed weights.
//!
//! MoSR has no operation schedule: the kernel reads every parameter as float32
//! in forward order. The generated code runs the traced forward of the glue
//! classes (`mosr`, `ConvBlock`, the `gblocks` sequence), and the `Forward`
//! impls below append weights for the leaves and for the classes the kernel
//! fuses. [`check`] holds the checks of `_mosr.py`. The output matches it byte
//! for byte.

use candle_core::Tensor;

use crate::checkpoint::State;
use crate::generated::mosr::{DySample, GPS, GatedCNNBlock, Mosr, MosrUpsampler};
use crate::nn::{self, Attr, Forward, Loader, Settings, Value};
use crate::{Result, unsupported};

pub const FAMILY: u32 = 7;
pub const SCHEMA: u32 = 1;

/// The kernel hard-codes this LayerNorm epsilon.
const NORM_EPS: f64 = 1e-6;

/// Upsampler ids of the architecture record.
const PIXEL_SHUFFLE: u32 = 0;
const GPS_SHUFFLE: u32 = 1;
const DYSAMPLE: u32 = 2;

pub(crate) fn export(state: &State) -> Result<crate::Model> {
    let mut loader = Loader::new(state, |_| false);
    let model = Mosr::load(&mut loader, "", &[])?;
    loader.finish()?;
    let config = check(&model)?;

    let mut b = Lowering {
        weights: Vec::new(),
    };
    let output = model.forward(&mut b, vec![Value::Tensor(config[0] as i32)])?;
    if !matches!(output, Value::Tensor(3)) {
        return Err(unsupported("The MoSR forward must end in RGB output"));
    }
    Ok(crate::Model {
        family: FAMILY,
        schema: SCHEMA,
        sections: vec![
            (1, config.iter().flat_map(|v| v.to_le_bytes()).collect()),
            (3, b.weights),
        ],
    })
}

/// `scale` when `channels` is `out_channels * scale^2`.
fn shuffle_scale(channels: usize, out_channels: usize) -> Option<usize> {
    let scale = (channels / out_channels).isqrt();
    (scale >= 1 && channels == out_channels * scale * scale).then_some(scale)
}

/// The convolution has the given layout, as `Packer.conv` checks.
fn check_conv(
    layer: &nn::Conv2d,
    cin: usize,
    cout: usize,
    kernel: usize,
    groups: usize,
    bias: bool,
) -> Result<()> {
    let optional = |key: &str, want: &[i64]| match layer.attr(key) {
        None => true,
        Some(Attr::Ints(have)) => have == want,
        Some(_) => false,
    };
    // Settings that vary between checkpoints, such as `padding` with the kernel
    // size, are not recorded and follow from the weight shape.
    let ok = layer.weight.dims() == [cout, cin / groups, kernel, kernel]
        && cin.is_multiple_of(groups)
        && layer.bias.as_ref().map(Tensor::dims) == bias.then_some(&[cout][..])
        && layer.ints("stride")? == [1, 1]
        && layer.ints("dilation")? == [1, 1]
        && layer.text("padding_mode")? == "zeros"
        && optional("padding", &[kernel as i64 / 2; 2])
        && optional("groups", &[groups as i64]);
    if ok {
        Ok(())
    } else {
        Err(unsupported(format!(
            "Unsupported MoSR convolution: {}",
            layer.path()
        )))
    }
}

fn check_block(block: &GatedCNNBlock, dim: usize, hidden: usize, kernel: usize) -> Result<()> {
    check_conv(&block.fc1, dim, 2 * hidden, 3, 1, true)?;
    check_conv(&block.conv, dim, dim, kernel, dim, true)?;
    check_conv(&block.fc2, hidden, dim, 3, 1, true)?;
    #[allow(clippy::float_cmp)]
    if block.norm.float("eps")? != NORM_EPS
        || block.norm.weight.dims() != [dim]
        || block.norm.bias.dims() != [dim]
    {
        return Err(unsupported(format!(
            "Unsupported MoSR gated block: {}",
            block.path
        )));
    }
    Ok(())
}

/// Check the topology the kernel supports and return its architecture record.
fn check(model: &Mosr) -> Result<[u32; 10]> {
    let g = &model.gblocks;
    let (dim, in_ch, ..) = g._0.weight.dims4()?;
    if in_ch != 3 || dim % 8 != 0 || !(16..=256).contains(&dim) {
        return Err(unsupported(format!(
            "Unsupported MoSR stem shape: {in_ch} -> {dim}"
        )));
    }
    check_conv(&g._0, in_ch, dim, 3, 1, true)?;

    let first = g
        .body
        .first()
        .filter(|_| g.body.len() <= 64)
        .ok_or_else(|| unsupported("Unsupported MoSR gated block sequence"))?;
    let (fc1_out, fc1_in, ..) = first.fc1.weight.dims4()?;
    let hidden = fc1_out / 2;
    let kernel = first.conv.weight.dims4()?.2;
    // Resselt rebuilds the block width as `int(expansion_ratio * dim)` and
    // then loads the checkpoint into it.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rebuilt = ((fc1_out as f64 / fc1_in as f64) / 2.0 * dim as f64) as usize;
    if fc1_out % 2 != 0
        || !(dim..=4 * dim).contains(&hidden)
        || kernel % 2 != 1
        || !(1..=31).contains(&kernel)
        || rebuilt != hidden
    {
        return Err(unsupported(format!(
            "Unsupported MoSR block config: dim={dim}, hidden={hidden}, kernel={kernel}"
        )));
    }
    for block in &g.body {
        check_block(block, dim, hidden, kernel)?;
    }
    check_conv(&g._t0, dim, 2 * dim, 3, 1, true)?;
    check_conv(&g._t2, 2 * dim, dim, 3, 1, true)?;
    check_conv(&g._t4, dim, dim, 1, 1, true)?;

    let shortcut = &model.shortcut;
    check_conv(&shortcut.block._0, in_ch, dim, 3, 1, true)?;
    check_conv(&shortcut.block._2, dim, dim, 3, 1, true)?;
    check_conv(&shortcut.conv11, in_ch, dim, 1, 1, true)?;

    let out_ch = 3;
    let bad_scale = || unsupported("Unsupported MoSR upsampler scale");
    let (scale, kind, groups) = match &model.upsampler {
        MosrUpsampler::Sequential(up) => {
            let out = up._0.weight.dims4()?.0;
            let scale = shuffle_scale(out, out_ch).ok_or_else(bad_scale)?;
            check_conv(&up._0, dim, out, 3, 1, true)?;
            (scale, PIXEL_SHUFFLE, 0)
        }
        MosrUpsampler::GPS(up) => {
            let out = up.in_to_k.weight.dims4()?.0;
            let scale = shuffle_scale(out, out_ch * 8).ok_or_else(bad_scale)?;
            check_conv(&up.in_to_k, dim, out, 3, 1, true)?;
            (scale, GPS_SHUFFLE, 0)
        }
        MosrUpsampler::DySample(up) => {
            if !up.flag("end_convolution")? {
                return Err(unsupported("MoSR DySample requires end_convolution=True"));
            }
            let groups = usize::try_from(up.int("groups")?)
                .map_err(|_| unsupported("Unsupported MoSR DySample parameters"))?;
            let offset_ch = up.offset.weight.dims4()?.0;
            // Resselt derives the scale from the offset width for its 4 groups.
            let scale = shuffle_scale(offset_ch, 2 * groups).ok_or_else(bad_scale)?;
            if scale < 2 || dim % groups != 0 || up.init_pos.dims() != [1, offset_ch, 1, 1] {
                return Err(unsupported("Unsupported MoSR DySample parameters"));
            }
            check_conv(&up.offset, dim, offset_ch, 1, 1, true)?;
            check_conv(&up.scope, dim, offset_ch, 1, 1, false)?;
            check_conv(&up.end_conv, dim, out_ch, 1, 1, true)?;
            (scale, DYSAMPLE, groups)
        }
    };
    let (scale, groups) = (scale as u32, groups as u32);
    let [dim, hidden, kernel] = [dim, hidden, kernel].map(|v| v as u32);
    Ok([
        in_ch as u32,
        out_ch as u32,
        scale,
        g.body.len() as u32,
        dim,
        hidden,
        kernel,
        kind,
        groups,
        0,
    ])
}

pub struct Lowering {
    weights: Vec<u8>,
}

fn channels(value: &Value) -> Result<usize> {
    match value {
        Value::Tensor(c) => Ok(*c as usize),
        other => Err(unsupported(format!(
            "Expected a MoSR tensor, got {other:?}"
        ))),
    }
}

impl Lowering {
    /// Append a tensor as float32 at the next 256-byte boundary.
    fn add(&mut self, tensor: &Tensor) -> Result<()> {
        let values = tensor
            .contiguous()?
            .flatten_all()?
            .to_dtype(candle_core::DType::F32)?
            .to_vec1::<f32>()?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(unsupported("Non-finite MoSR parameter"));
        }
        self.weights
            .resize(self.weights.len().next_multiple_of(256), 0);
        self.weights
            .extend(values.iter().flat_map(|v| v.to_le_bytes()));
        Ok(())
    }

    fn conv(&mut self, layer: &nn::Conv2d) -> Result<()> {
        self.add(&layer.weight)?;
        layer.bias.as_ref().map_or(Ok(()), |bias| self.add(bias))
    }

    /// Python functions the generated forwards call.
    pub fn call_function(
        &mut self,
        name: &str,
        args: Vec<Value>,
        _: Vec<(&str, Value)>,
    ) -> Result<Value> {
        match (name, args.as_slice()) {
            ("operator.sub", [Value::Tensor(c), Value::Float(_)]) => Ok(Value::Tensor(*c)),
            ("operator.add", [Value::Tensor(a), Value::Tensor(b)]) if a == b => {
                Ok(Value::Tensor(*a))
            }
            _ => Err(unsupported(format!(
                "MoSR export does not support {name}({args:?})"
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
            "MoSR export does not support method {name}({args:?})"
        )))
    }
}

impl Forward<Lowering> for nn::Conv2d {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let [cout, cin, ..] = self.weight.dims() else {
            return Err(unsupported(format!(
                "Unsupported MoSR convolution: {}",
                self.path
            )));
        };
        if channels(&nn::single(args)?)? != *cin {
            return Err(unsupported(format!(
                "MoSR convolution {} does not match its input channels",
                self.path
            )));
        }
        b.conv(self)?;
        Ok(Value::Tensor(*cout as i32))
    }
}

impl Forward<Lowering> for nn::Mish {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        nn::single(args)
    }
}

impl Forward<Lowering> for nn::PixelShuffle {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        // The shuffle's own setting is not trusted: the scale follows from the
        // preceding convolution's width, as Resselt detects it.
        let c = channels(&nn::single(args)?)?;
        shuffle_scale(c, 3).ok_or_else(|| unsupported("Unsupported MoSR upsampler scale"))?;
        Ok(Value::Tensor(3))
    }
}

impl Forward<Lowering> for GatedCNNBlock {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let c = channels(&nn::single(args)?)?;
        if self.norm.weight.dims() != [c] {
            return Err(unsupported(format!(
                "MoSR block {} does not match its input channels",
                self.path
            )));
        }
        b.add(&self.norm.weight)?;
        b.add(&self.norm.bias)?;
        for layer in [&self.fc1, &self.conv, &self.fc2] {
            b.conv(layer)?;
        }
        Ok(Value::Tensor(c as i32))
    }
}

impl Forward<Lowering> for GPS {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let c = channels(&nn::single(args)?)?;
        if self.in_to_k.weight.dims4()?.1 != c {
            return Err(unsupported(
                "MoSR upsampler does not match its input channels",
            ));
        }
        b.conv(&self.in_to_k)?;
        Ok(Value::Tensor(3))
    }
}

impl Forward<Lowering> for DySample {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let c = channels(&nn::single(args)?)?;
        if self.offset.weight.dims4()?.1 != c {
            return Err(unsupported(
                "MoSR upsampler does not match its input channels",
            ));
        }
        for layer in [&self.offset, &self.scope, &self.end_conv] {
            b.conv(layer)?;
        }
        Ok(Value::Tensor(self.end_conv.weight.dims4()?.0 as i32))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Tensor};

    use super::*;

    #[test]
    fn shuffle_scale_needs_an_exact_square() {
        assert_eq!(shuffle_scale(48, 3), Some(4));
        assert_eq!(shuffle_scale(384, 24), Some(4));
        assert_eq!(shuffle_scale(3, 3), Some(1));
        assert_eq!(shuffle_scale(50, 3), None);
        assert_eq!(shuffle_scale(0, 3), None);
    }

    #[test]
    fn weights_align_to_256_bytes_and_reject_non_finite() {
        let mut b = Lowering {
            weights: Vec::new(),
        };
        let tensor = |values: &[f32]| Tensor::new(values, &Device::Cpu).unwrap();
        b.add(&tensor(&[1.0, 2.0, 3.0])).unwrap();
        b.add(&tensor(&[4.0])).unwrap();
        assert_eq!(b.weights.len(), 256 + 4);
        assert_eq!(b.weights[256..], 4.0f32.to_le_bytes());
        assert!(b.add(&tensor(&[f32::NAN])).is_err());
        assert!(b.add(&tensor(&[f32::INFINITY])).is_err());
    }
}
