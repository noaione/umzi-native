//! Pack a GateRV2 model, rebuilt from its checkpoint by the generated code,
//! into the native parameter table and float32 weights.
//!
//! The generated code runs the traced forward of the container classes
//! (`GateRV2`, `Block`, `Down`, `Upsample`) and calls into this module for the
//! classes the CUDA kernel fuses. Walking the forward visits the parameters in
//! the order the kernel reads them. The output matches `_gaterv2.py` byte for byte.

use candle_core::{DType, Tensor};

use crate::checkpoint::State;
use crate::generated::gaterv2::{Block, GateRV2, GatedCNNBlock, GatedCNNBlockTokenMix, MetaGated};
use crate::nn::{self, Forward, Loader, Settings, Value};
use crate::{Result, unsupported};

pub const FAMILY: u32 = 3;
pub const SCHEMA: u32 = 1;
const MAX_LEVELS: usize = 4;
const RMS_EPS: f64 = 1e-6;

/// The model's size, validated by [`check`].
struct Layout {
    base: usize,
    encoder: Vec<usize>,
    decoder: Vec<usize>,
    latent: usize,
    eps: f32,
}

pub(crate) fn export(state: &State) -> Result<crate::Model> {
    let mut loader = Loader::new(state, |_| false);
    let model = GateRV2::load(&mut loader, "", &[])?;
    loader.finish()?;
    let layout = check(&model)?;

    let mut b = Lowering::default();
    model.forward(&mut b, vec![Value::Tensor(0)])?;

    let levels = layout.encoder.len();
    let pad = |depths: &[usize]| {
        let mut all = depths.to_vec();
        all.resize(MAX_LEVELS, 0);
        all
    };
    let mut architecture = Vec::new();
    for value in [3, 3, 1, 1 << levels, layout.base, levels, layout.latent] {
        architecture.extend((value as u32).to_le_bytes());
    }
    architecture.extend(layout.eps.to_le_bytes());
    for depth in pad(&layout.encoder).into_iter().chain(pad(&layout.decoder)) {
        architecture.extend((depth as u32).to_le_bytes());
    }
    let table = b
        .table
        .iter()
        .flat_map(|(offset, count)| [offset, count].into_iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    Ok(crate::Model {
        family: FAMILY,
        schema: SCHEMA,
        sections: vec![(1, architecture), (2, table), (3, b.weights)],
    })
}

/// One tensor's dimensions.
fn dims(tensor: &Tensor, expected: &[usize], what: &str) -> Result<()> {
    if tensor.dims() == expected {
        return Ok(());
    }
    Err(unsupported(format!(
        "Unsupported GateRV2 {what}: shape {:?}, expected {expected:?}",
        tensor.dims()
    )))
}

/// The convolution has exactly the shape and settings Resselt builds for it.
fn conv(
    layer: &nn::Conv2d,
    out: usize,
    inputs: usize,
    kernel: (usize, usize),
    groups: usize,
    bias: bool,
) -> Result<()> {
    let (kh, kw) = kernel;
    let bias_dims = [out];
    if layer.weight.dims() != [out, inputs / groups, kh, kw]
        || layer.bias.as_ref().map(Tensor::dims) != bias.then_some(&bias_dims[..])
        || layer.ints("kernel_size")? != [kh as i64, kw as i64]
        || layer.ints("padding")? != [(kh / 2) as i64, (kw / 2) as i64]
        || layer.ints("stride")? != [1, 1]
        || layer.ints("dilation")? != [1, 1]
        || layer.text("padding_mode")? != "zeros"
    {
        return Err(unsupported(format!(
            "Unsupported GateRV2 convolution: {}",
            layer.path
        )));
    }
    Ok(())
}

fn norm(layer: &crate::generated::gaterv2::RMSNorm, dim: usize) -> Result<()> {
    dims(&layer.scale, &[dim], "RMSNorm scale")?;
    dims(&layer.offset, &[dim], "RMSNorm offset")?;
    // The packed kernel hard-codes this epsilon.
    #[allow(clippy::float_cmp)]
    if layer.float("eps")? != RMS_EPS {
        return Err(unsupported(format!(
            "Unsupported GateRV2 RMSNorm: {}",
            layer.path
        )));
    }
    Ok(())
}

fn gated(block: &GatedCNNBlock, dim: usize, attention: bool) -> Result<f32> {
    norm(&block.norm, dim)?;
    conv(&block.fc1, 3 * dim, dim, (1, 1), 1, true)?;
    conv(&block.fc2, dim, 3 * dim / 2, (1, 1), 1, true)?;
    match (&block.token_mix, attention) {
        (GatedCNNBlockTokenMix::Attention(mix), true) => {
            for layer in [&mix.query_conv, &mix.key_conv] {
                conv(layer, dim / 16, dim, (1, 1), 1, true)?;
            }
            conv(&mix.value_conv, dim, dim, (1, 1), 1, true)?;
            Ok(mix.float("eps")? as f32)
        }
        (GatedCNNBlockTokenMix::InceptionDWConv2d(mix), false) => {
            let branch = dim / 8;
            for (layer, kernel) in [
                (&mix.dwconv_hw, (3, 3)),
                (&mix.dwconv_w, (1, 11)),
                (&mix.dwconv_h, (11, 1)),
            ] {
                conv(layer, branch, branch, kernel, branch, true)?;
            }
            Ok(0.0)
        }
        (mix, _) => Err(unsupported(if attention {
            format!(
                "GateRV2 latent blocks require linear attention with 16x key reduction: {}",
                mix.path()
            )
        } else {
            format!("Unsupported GateRV2 inception token mixer: {}", mix.path())
        })),
    }
}

fn meta(block: &MetaGated, dim: usize) -> Result<()> {
    norm(&block.local._0, dim)?;
    conv(&block.local._1, 2 * dim, dim, (1, 1), 1, true)?;
    conv(&block.local._2, 2 * dim, 2 * dim, (3, 3), dim, true)?;
    conv(&block.sca._1, dim, dim, (1, 1), 1, true)?;
    dims(&block.gamma0, &[1, dim, 1, 1], "gamma0")?;
    dims(&block.gamma1, &[1, dim, 1, 1], "gamma1")?;
    gated(&block.glob, dim, false)?;
    Ok(())
}

/// The topologies the native GateRV2 kernel supports.
fn check(model: &GateRV2) -> Result<Layout> {
    let levels = model.encode.len();
    let encoder: Vec<usize> = model.encode.iter().map(|b| b.gated().len()).collect();
    let decoder: Vec<usize> = model.decode.iter().map(|b| b.gated().len()).collect();
    let base = model
        .in_to_dim
        .weight
        .dims()
        .first()
        .copied()
        .unwrap_or_default();
    if model.int("scale")? != 1
        || !(1..=MAX_LEVELS).contains(&levels)
        || decoder.len() != levels
        || model.int("pad")? != 1 << levels
        || base % 16 != 0
        || !(16..=64).contains(&base)
        || model.latent.is_empty()
    {
        return Err(unsupported(format!(
            "Unsupported GateRV2 topology: base={base}, encoder={encoder:?}, decoder={decoder:?}"
        )));
    }
    conv(&model.in_to_dim, base, 3, (3, 3), 1, true)?;
    for (level, block) in model.encode.iter().enumerate() {
        let (Block::BlockV0(block), dim) = (block, base << level) else {
            return Err(unsupported("GateRV2 encoder blocks must downsample"));
        };
        for layer in block.gated.iter() {
            meta(layer, dim)?;
        }
        conv(&block.scale._0, dim / 2, dim, (3, 3), 1, false)?;
    }
    let width = base << levels;
    let mut epsilons = Vec::new();
    for block in model.latent.iter() {
        epsilons.push(gated(block, width, true)?);
    }
    for (index, block) in model.decode.iter().enumerate() {
        let (Block::BlockV1(block), dim) = (block, width >> index) else {
            return Err(unsupported("GateRV2 decoder blocks must upsample"));
        };
        conv(&block.scale._0, 2 * dim, dim, (3, 3), 1, false)?;
        conv(&block.shor, dim / 2, dim, (1, 1), 1, true)?;
        for layer in block.gated.iter() {
            meta(layer, dim / 2)?;
        }
    }
    conv(&model.dim_to_in, 3, base, (3, 3), 1, true)?;
    let eps = epsilons[0];
    if epsilons.iter().any(|&e| e != eps) {
        return Err(unsupported(
            "GateRV2 latent attention blocks use different epsilons",
        ));
    }
    Ok(Layout {
        base,
        encoder,
        decoder,
        latent: epsilons.len(),
        eps,
    })
}

/// Collects float32 weights, each at the next 256-byte boundary, and a table
/// of their byte offsets and element counts.
#[derive(Default)]
pub struct Lowering {
    weights: Vec<u8>,
    table: Vec<(u64, u64)>,
}

impl Lowering {
    fn add(&mut self, value: &Tensor) -> Result<()> {
        let data = value
            .contiguous()?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let offset = self.weights.len().next_multiple_of(256);
        self.weights.resize(offset, 0);
        self.weights
            .extend(data.iter().flat_map(|v| v.to_le_bytes()));
        self.table.push((offset as u64, data.len() as u64));
        Ok(())
    }

    fn conv(&mut self, layer: &nn::Conv2d) -> Result<()> {
        self.add(&layer.weight)?;
        layer.bias.as_ref().map_or(Ok(()), |bias| self.add(bias))
    }

    fn norm(&mut self, layer: &crate::generated::gaterv2::RMSNorm) -> Result<()> {
        self.add(&layer.scale)?;
        self.add(&layer.offset)
    }

    /// Weights are stored as one OIHW tensor; the attention's three 1x1 convolutions are stacked.
    fn gated(&mut self, block: &GatedCNNBlock) -> Result<()> {
        self.norm(&block.norm)?;
        self.conv(&block.fc1)?;
        match &block.token_mix {
            GatedCNNBlockTokenMix::Attention(mix) => {
                let layers = [&mix.query_conv, &mix.key_conv, &mix.value_conv];
                let stack = |tensors: Vec<&Tensor>| -> Result<Tensor> {
                    let tensors: Vec<Tensor> = tensors
                        .into_iter()
                        .map(|t| t.to_dtype(DType::F32))
                        .collect::<candle_core::Result<_>>()?;
                    Ok(Tensor::cat(&tensors, 0)?)
                };
                self.add(&stack(layers.iter().map(|l| &l.weight).collect())?)?;
                let biases = layers
                    .iter()
                    .map(|l| {
                        l.bias
                            .as_ref()
                            .ok_or_else(|| unsupported(format!("{} needs a bias", l.path)))
                    })
                    .collect::<Result<_>>()?;
                self.add(&stack(biases)?)?;
            }
            GatedCNNBlockTokenMix::InceptionDWConv2d(mix) => {
                for layer in [&mix.dwconv_hw, &mix.dwconv_w, &mix.dwconv_h] {
                    self.conv(layer)?;
                }
            }
        }
        self.conv(&block.fc2)
    }

    /// Python functions the generated forwards call. Only the flow of values
    /// matters here: image sizes are not fixed in a package.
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
                "Unsupported GateRV2 {name} arguments: {args:?}"
            ))),
        };
        match (name, args.as_slice()) {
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
                if items.iter().all(|v| matches!(v, Value::Tensor(_)))
                    && kwargs
                        .iter()
                        .any(|(k, v)| *k == "dim" && matches!(v, Value::Int(Some(1)))) =>
            {
                Ok(Value::Tensor(0))
            }
            ("operator.add", [Value::Tensor(_), Value::Tensor(_)]) => Ok(Value::Tensor(0)),
            _ => Err(unsupported(format!(
                "GateRV2 export does not support {name}({args:?})"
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
            "GateRV2 export does not support method {name}({args:?})"
        )))
    }
}

/// Every module's output is the opaque tensor `Value::Tensor(0)`.
fn tensor(args: Vec<Value>) -> Result<Value> {
    match nn::single(args)? {
        value @ Value::Tensor(_) => Ok(value),
        other => Err(unsupported(format!(
            "Expected a GateRV2 tensor, got {other:?}"
        ))),
    }
}

impl Forward<Lowering> for nn::Conv2d {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        tensor(args)?;
        b.conv(self)?;
        Ok(Value::Tensor(0))
    }
}

impl Forward<Lowering> for nn::Identity {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        nn::single(args)
    }
}

impl Forward<Lowering> for nn::PixelUnshuffle {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        tensor(args)
    }
}

impl Forward<Lowering> for nn::PixelShuffle {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        tensor(args)
    }
}

impl Forward<Lowering> for MetaGated {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        tensor(args)?;
        b.norm(&self.local._0)?;
        b.conv(&self.local._1)?;
        b.conv(&self.local._2)?;
        b.conv(&self.sca._1)?;
        b.add(&self.gamma0)?;
        b.gated(&self.glob)?;
        b.add(&self.gamma1)?;
        Ok(Value::Tensor(0))
    }
}

impl Forward<Lowering> for GatedCNNBlock {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        tensor(args)?;
        b.gated(self)?;
        Ok(Value::Tensor(0))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn weights_are_aligned_and_recorded() {
        let mut b = Lowering::default();
        let ones = |n| Tensor::ones(n, DType::F16, &Device::Cpu).unwrap();
        b.add(&ones(3)).unwrap();
        b.add(&ones(70)).unwrap();
        assert_eq!(b.table, [(0, 3), (256, 70)]);
        assert_eq!(b.weights.len(), 256 + 70 * 4);
        assert_eq!(b.weights[..4], 1f32.to_le_bytes());
    }
}
