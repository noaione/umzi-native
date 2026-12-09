//! Lower a GateRV3 model, rebuilt from its checkpoint by the generated code,
//! into the native operation schedule and packed weights.
//!
//! The generated code runs the traced forward of the container classes
//! (`GateRV3`, `Block`, `Down`, `Upsample`) and calls into this module for the
//! classes the CUDA kernels fuse. The output matches `_gaterv3.py` byte for byte.

use candle_core::{D, DType, Tensor};
use half::f16;

use crate::checkpoint::State;
use crate::generated::gaterv3::{
    Conv3XC, GateRV3, GatedCNNBlock, GatedCNNBlockTokenMix, MetaGated, RMSNorm, SPAB,
};
use crate::nn::{self, Forward, Loader, Settings, Value};
use crate::{Result, unsupported};

pub const FAMILY: u32 = 1;
pub const SCHEMA: u32 = 1;

#[derive(Clone, Copy)]
#[repr(i32)]
enum Op {
    Pack = 0,
    Conv = 1,
    Rms = 2,
    Local = 3,
    MeanProject = 4,
    LocalSkip = 5,
    Inception = 6,
    GlobalSkip = 7,
    Shuffle = 8,
    Concat = 9,
    Silu = 10,
    Span = 11,
    Depthwise = 12,
    Attention = 13,
    Gate = 14,
    Add = 15,
    Rgb = 16,
    ShuffleConcat = 17,
}

type Shape = (i32, i32, i32);

/// Matches `latent\.\d+\.token_mix\.flash`: old attention flags Resselt does not load.
fn is_attention_flag(name: &str) -> bool {
    name.strip_prefix("latent.")
        .and_then(|rest| rest.strip_suffix(".token_mix.flash"))
        .is_some_and(|index| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()))
}

pub struct Sections {
    pub architecture: Vec<u8>,
    pub schedule: Vec<u8>,
    pub weights: Vec<u8>,
}

pub fn export(state: &State) -> Result<Sections> {
    let mut loader = Loader::new(state, is_attention_flag);
    let model = GateRV3::load(&mut loader, "", &[])?;
    loader.finish()?;
    check(&model, state)?;

    let mut b = Lowering {
        weights: Vec::new(),
        shapes: vec![(128, 128, 3)],
        ops: Vec::new(),
        deferred: Vec::new(),
    };
    let output = model.forward(&mut b, vec![Value::Tensor(0)])?;
    if !matches!(output, Value::Tensor(t) if b.ops.last().is_some_and(|op| op[1] == t && op[0] == Op::Rgb as i32))
    {
        return Err(unsupported(
            "The GateRV3 forward must end in its RGB output",
        ));
    }

    let alignment =
        u32::try_from(model.int("pad")?).map_err(|_| unsupported("Invalid GateRV3 alignment"))?;
    let counts = [b.shapes.len(), b.ops.len()].map(|n| n as u32);
    let architecture = [3, 1, alignment, alignment, 32, 3, counts[0], counts[1]]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut schedule = Vec::new();
    for &(h, _, c) in &b.shapes {
        // Pyramid level of a tensor height: 128 >> level, or -1 for 1x1 tensors.
        let level = match h {
            1 => -1i32,
            _ => (0..5)
                .find(|&l| 128 >> l == h)
                .ok_or_else(|| unsupported(format!("Invalid GateRV3 tensor height {h}")))?,
        };
        schedule.extend(level.to_le_bytes());
        schedule.extend(c.to_le_bytes());
    }
    for op in &b.ops {
        schedule.extend(op.iter().flat_map(|v| v.to_le_bytes()));
    }
    Ok(Sections {
        architecture,
        schedule,
        weights: b.weights,
    })
}

/// The topologies the native GateRV3 kernel supports.
fn check(model: &GateRV3, state: &State) -> Result<()> {
    let enc: Vec<usize> = model
        .gater_encode()
        .iter()
        .map(|block| block.gated().len())
        .collect();
    let dec: Vec<usize> = model
        .decode()
        .iter()
        .map(|block| block.gated().len())
        .collect();
    let attention: Vec<bool> = model
        .latent()
        .iter()
        .map(|block| matches!(block.token_mix, GatedCNNBlockTokenMix::Attention(_)))
        .collect();
    if model.int("scale")? != 1
        || model.in_to_dim().weight.dims()[..2] != [32, 3]
        || model.span_n_b().len() != 4
    {
        return Err(unsupported(
            "GateRV3 export requires scale 1, RGB input, base width 32, and four SPAN blocks",
        ));
    }
    let supported = (enc == [2, 2, 4, 8] && dec == [2, 2, 2, 2] && attention == [true; 12])
        || (enc == [2, 2, 4] && dec == [2, 2, 2] && attention == [false; 8]);
    if !supported {
        return Err(unsupported(format!(
            "Unsupported GateRV3 topology: encoder={enc:?}, decoder={dec:?}, latent attention={attention:?}"
        )));
    }
    if attention.iter().any(|&a| a) {
        for (name, flag) in state.iter().filter(|(name, _)| is_attention_flag(name)) {
            if flag.elem_count() != 1
                || flag.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?[0] != 1.0
            {
                return Err(unsupported(format!(
                    "GateRV3 export requires spatial attention. Incompatible checkpoint flag {name:?}"
                )));
            }
        }
    }
    Ok(())
}

/// Values the next operation fuses instead of scheduling on their own.
enum Deferred {
    /// A 2x pixel shuffle, fused into the concatenation that follows it.
    Shuffled(i32),
    /// `gamma * image`, fused into the RGB output.
    ScaledImage(Tensor),
}

pub struct Lowering {
    weights: Vec<u8>,
    shapes: Vec<Shape>,
    ops: Vec<[i32; 11]>,
    deferred: Vec<Deferred>,
}

fn f64(tensor: &Tensor) -> Result<Tensor> {
    Ok(tensor.to_dtype(DType::F64)?)
}

fn tensor(value: &Value) -> Result<i32> {
    match value {
        Value::Tensor(t) => Ok(*t),
        other => Err(unsupported(format!(
            "Expected a GateRV3 tensor, got {other:?}"
        ))),
    }
}

impl Lowering {
    /// Append a weight at the next 256-byte boundary and return its offset.
    /// Values round to float32 first, then to float16 unless `f32` is set.
    fn weight(&mut self, value: Option<&Tensor>, f32: bool) -> Result<i32> {
        let Some(value) = value else { return Ok(-1) };
        let offset = self.weights.len().next_multiple_of(256);
        self.weights.resize(offset, 0);
        let value = value
            .contiguous()?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if f32 {
            self.weights
                .extend(value.iter().flat_map(|v| v.to_le_bytes()));
        } else {
            self.weights
                .extend(value.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()));
        }
        i32::try_from(offset).map_err(|_| unsupported("GateRV3 weights exceed 2 GiB"))
    }

    fn half(&mut self, value: &Tensor) -> Result<i32> {
        self.weight(Some(&f64(value)?), false)
    }

    fn op(
        &mut self,
        kind: Op,
        shape: Shape,
        inputs: &[i32],
        weights: &[i32],
        args: [i32; 2],
    ) -> i32 {
        let output = self.shapes.len() as i32;
        self.shapes.push(shape);
        let mut op = [-1; 11];
        op[0] = kind as i32;
        op[1] = output;
        op[2..2 + inputs.len()].copy_from_slice(inputs);
        op[6..6 + weights.len()].copy_from_slice(weights);
        op[9..].copy_from_slice(&args);
        self.ops.push(op);
        output
    }

    fn shape(&self, t: i32) -> Shape {
        self.shapes[t as usize]
    }

    fn defer(&mut self, value: Deferred) -> Value {
        self.deferred.push(value);
        Value::Deferred(self.deferred.len() - 1)
    }

    fn conv(&mut self, a: i32, layer: &nn::Conv2d) -> Result<i32> {
        // The image enters as RGB; the kernel packs it to 8 channels first.
        let rgb_in = a == 0;
        let a = if rgb_in {
            self.op(Op::Pack, (128, 128, 8), &[0], &[], [0, 0])
        } else {
            a
        };
        let rgb_out = layer.weight.dims()[0] == 3;
        let bias = layer.bias.as_ref().map(f64).transpose()?;
        self.conv_weights(a, layer, f64(&layer.weight)?, bias, rgb_in, rgb_out)
    }

    fn conv_weights(
        &mut self,
        a: i32,
        layer: &impl Settings,
        weight: Tensor,
        bias: Option<Tensor>,
        rgb_in: bool,
        rgb_out: bool,
    ) -> Result<i32> {
        let (h, w, c) = self.shape(a);
        let k = layer.ints("kernel_size")?;
        let k0 = k[0];
        let in_channels = if rgb_in { 3 } else { c as usize };
        // Grouped convolutions have fewer weight input channels than the input.
        if weight.dims()[1] != in_channels
            || k != [k0, k0]
            || layer.ints("padding")? != [k0 / 2, k0 / 2]
            || layer.ints("stride")? != [1, 1]
            || layer.ints("dilation")? != [1, 1]
        {
            return Err(unsupported(format!(
                "Unsupported GateRV3 convolution: {}",
                layer.path()
            )));
        }
        let (mut weight, mut bias) = (weight, bias);
        if rgb_in {
            weight = weight.pad_with_zeros(1, 0, 5)?;
        }
        if rgb_out {
            weight = weight.pad_with_zeros(0, 0, 5)?;
            bias = bias.map(|b| b.pad_with_zeros(0, 0, 5)).transpose()?;
        }
        let channels = weight.dims()[0] as i32;
        let packed = self.weight(Some(&weight.permute((0, 2, 3, 1))?), false)?;
        let bias = self.weight(bias.as_ref(), false)?;
        Ok(self.op(
            Op::Conv,
            (h, w, channels),
            &[a],
            &[packed, bias],
            [k0 as i32, 0],
        ))
    }

    /// Fuse a Conv3XC block into its 3x3 `eval_conv`, as Resselt's `update_params` does.
    fn conv3xc(&mut self, a: i32, block: &Conv3XC) -> Result<i32> {
        let [w1, w2, w3] = [&block.conv._0, &block.conv._1, &block.conv._2].map(|c| f64(&c.weight));
        let (w1, w2, w3) = (w1?, w2?, w3?);
        let (m, i) = (w1.dims()[0], w1.dims()[1]);
        let (n, o) = (w2.dims()[0], w3.dims()[0]);
        let w = w2
            .permute((0, 2, 3, 1))?
            .reshape((n * 9, m))?
            .matmul(&w1.reshape((m, i))?)?
            .reshape((n, 3, 3, i))?
            .permute((0, 3, 1, 2))?;
        let sk = f64(&block.sk.weight)?
            .pad_with_zeros(2, 1, 1)?
            .pad_with_zeros(3, 1, 1)?;
        let weight = (w3
            .reshape((o, n))?
            .matmul(&w.reshape((n, i * 9))?)?
            .reshape((o, i, 3, 3))?
            + sk)?;
        let bias = if block.flag("bias")? {
            let bias = |c: &nn::Conv2d| match &c.bias {
                Some(b) => f64(b),
                None => Err(unsupported(format!("{} needs a bias", c.path))),
            };
            let b = (w2
                .broadcast_mul(&bias(&block.conv._0)?.reshape((1, m, 1, 1))?)?
                .sum((1, 2, 3))?
                + bias(&block.conv._1)?)?;
            let b = (w3
                .broadcast_mul(&b.reshape((1, n, 1, 1))?)?
                .sum((1, 2, 3))?
                + bias(&block.conv._2)?)?;
            Some((b + bias(&block.sk)?)?)
        } else {
            None
        };
        self.conv_weights(a, &block.eval_conv, weight, bias, false, false)
    }

    fn norm(&mut self, a: i32, layer: &RMSNorm) -> Result<i32> {
        let eps = layer.float("eps")?;
        // The packed kernel hard-codes this epsilon; reject any other value.
        #[allow(clippy::float_cmp)]
        if eps != 1e-6 {
            return Err(unsupported(format!(
                "Unsupported GateRV3 RMSNorm epsilon: {eps}"
            )));
        }
        let previous = self.ops[a as usize - 1];
        // The fused launch reads the residual inputs while producing both
        // logical outputs. Keep them live so the norm output cannot alias them.
        let mut inputs = vec![a];
        if previous[0] == Op::LocalSkip as i32 || previous[0] == Op::GlobalSkip as i32 {
            inputs.extend(previous[2..6].iter().filter(|&&i| i >= 0));
        }
        let scale = self.half(&layer.scale)?;
        let offset = self.half(&layer.offset)?;
        Ok(self.op(Op::Rms, self.shape(a), &inputs, &[scale, offset], [0, 0]))
    }

    fn local(&mut self, a: i32, block: &MetaGated) -> Result<i32> {
        let (h, w, c) = self.shape(a);
        let normalized = self.norm(a, &block.local._0)?;
        let projected = self.conv(normalized, &block.local._1)?;
        let spatial = &block.local._2;
        if spatial.weight.dims() != [2 * c as usize, 2, 3, 3] {
            return Err(unsupported(format!(
                "Unsupported GateRV3 local convolution: {}",
                spatial.path
            )));
        }
        let packed = self.weight(Some(&f64(&spatial.weight)?.permute((2, 3, 1, 0))?), false)?;
        let bias = self.weight(spatial.bias.as_ref().map(f64).transpose()?.as_ref(), false)?;
        let gated = self.op(Op::Local, (h, w, c), &[projected], &[packed, bias], [0, 0]);
        let project = &block.sca._1;
        let weight = self.half(&project.weight)?;
        let bias = self.weight(project.bias.as_ref().map(f64).transpose()?.as_ref(), false)?;
        let scale = self.op(
            Op::MeanProject,
            (1, 1, c),
            &[gated],
            &[weight, bias],
            [0, 0],
        );
        let gamma = self.half(&block.gamma0)?;
        Ok(self.op(
            Op::LocalSkip,
            (h, w, c),
            &[gated, scale, a],
            &[gamma],
            [0, 0],
        ))
    }

    fn global_block(
        &mut self,
        a: i32,
        block: &GatedCNNBlock,
        residual: Option<&Tensor>,
    ) -> Result<i32> {
        let (h, w, c) = self.shape(a);
        let cu = c as usize;
        let normalized = self.norm(a, &block.norm)?;
        // Resselt splits fc1 into (3C/2, C/2, C); the last C channels feed the token mixer.
        let mixer_in = match &block.token_mix {
            GatedCNNBlockTokenMix::Attention(mix) => mix.qkv.weight.dims()[1],
            GatedCNNBlockTokenMix::InceptionDWConv2d(_) => cu,
        };
        if block.fc1.weight.dims()[0] != 3 * cu || mixer_in != cu {
            return Err(unsupported(format!(
                "Unsupported GateRV3 global split widths: {}",
                block.path
            )));
        }
        let gated = match &block.token_mix {
            GatedCNNBlockTokenMix::Attention(mix) => {
                if (h, w, c, mix.int("num_heads")?) != (8, 8, 512, 16) {
                    return Err(unsupported(
                        "GateRV3 spatial attention requires 16 heads and a 512-channel latent stage",
                    ));
                }
                let (Some(fc1_bias), None) = (&block.fc1.bias, &mix.qkv.bias) else {
                    return Err(unsupported(
                        "GateRV3 spatial attention requires a biased input projection and bias-free QKV",
                    ));
                };
                // The final C channels of fc1 feed only the linear QKV projection.
                // Compose those weights and biases before packing the result.
                let first = f64(&block.fc1.weight)?.flatten_from(1)?;
                let fc1_bias = f64(fc1_bias)?;
                let last = f64(&mix.qkv.weight)?.flatten_from(1)?;
                let weight = Tensor::cat(
                    &[
                        first.narrow(0, 0, 2 * cu)?,
                        last.matmul(&first.narrow(0, 2 * cu, cu)?)?,
                    ],
                    0,
                )?;
                let tail = fc1_bias.narrow(0, 2 * cu, cu)?.unsqueeze(1)?;
                let bias = Tensor::cat(
                    &[
                        fc1_bias.narrow(0, 0, 2 * cu)?,
                        last.matmul(&tail)?.squeeze(D::Minus1)?,
                    ],
                    0,
                )?;
                let weight = self.weight(Some(&weight), false)?;
                let bias = self.weight(Some(&bias), false)?;
                let projected = self.op(
                    Op::Conv,
                    (h, w, 5 * c),
                    &[normalized],
                    &[weight, bias],
                    [1, 0],
                );
                let spatial = &mix.qkv_dwconv;
                if spatial.weight.dims() != [3 * cu, 1, 3, 3] {
                    return Err(unsupported(format!(
                        "Unsupported GateRV3 QKV depthwise convolution: {}",
                        spatial.path
                    )));
                }
                let weight =
                    self.weight(Some(&f64(&spatial.weight)?.permute((2, 3, 1, 0))?), false)?;
                let bias =
                    self.weight(spatial.bias.as_ref().map(f64).transpose()?.as_ref(), false)?;
                let qkv = self.op(
                    Op::Depthwise,
                    (h, w, 3 * c),
                    &[projected],
                    &[weight, bias],
                    [0, 0],
                );
                let temperature = self.weight(Some(&f64(&mix.temperature)?), true)?;
                let attended = self.op(Op::Attention, (h, w, c), &[qkv], &[temperature], [0, 0]);
                let attended = self.conv(attended, &mix.project_out)?;
                self.op(
                    Op::Gate,
                    (h, w, 3 * c / 2),
                    &[projected, attended],
                    &[],
                    [0, 0],
                )
            }
            GatedCNNBlockTokenMix::InceptionDWConv2d(mix) => {
                let projected = self.conv(normalized, &block.fc1)?;
                if mix.dwconv_hw.weight.dims()[0] != cu / 8 {
                    return Err(unsupported(format!(
                        "Unsupported GateRV3 Inception split widths: {}",
                        mix.path
                    )));
                }
                let mut weights = Vec::new();
                let mut biases = Vec::new();
                for layer in [&mix.dwconv_hw, &mix.dwconv_w, &mix.dwconv_h] {
                    weights.push(f64(&layer.weight)?.flatten_from(1)?.t()?.flatten_all()?);
                    let bias = layer
                        .bias
                        .as_ref()
                        .ok_or_else(|| unsupported(format!("{} needs a bias", layer.path)))?;
                    biases.push(f64(bias)?);
                }
                let weight = self.weight(Some(&Tensor::cat(&weights, 0)?), false)?;
                let bias = self.weight(Some(&Tensor::cat(&biases, 0)?), false)?;
                self.op(
                    Op::Inception,
                    (h, w, 3 * c / 2),
                    &[projected],
                    &[weight, bias],
                    [0, 0],
                )
            }
        };
        let out = self.conv(gated, &block.fc2)?;
        Ok(match residual {
            None => self.op(Op::GlobalSkip, (h, w, c), &[out], &[], [0, 0]),
            Some(gamma) => {
                let gamma = self.half(gamma)?;
                self.op(Op::GlobalSkip, (h, w, c), &[out, a], &[gamma], [0, 0])
            }
        })
    }

    /// Lower a SPAB block; returns its output and the activated first convolution.
    fn span(&mut self, a: i32, block: &SPAB) -> Result<(i32, i32)> {
        let first = self.conv3xc(a, &block.c1_r)?;
        let (h, w, c) = self.shape(first);
        // SiLU runs in place, so `out1` is the activated value.
        let first = self.op(Op::Silu, (h, w, c), &[first], &[], [0, 0]);
        let current = self.conv3xc(first, &block.c2_r)?;
        let current = self.op(Op::Silu, self.shape(current), &[current], &[], [0, 0]);
        let current = self.conv3xc(current, &block.c3_r)?;
        Ok((
            self.op(Op::Span, (h, w, c), &[current, a], &[], [0, 0]),
            first,
        ))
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
                "Unsupported GateRV3 {name} arguments: {args:?}"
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
                if kwargs
                    .iter()
                    .any(|(k, v)| *k == "dim" && matches!(v, Value::Int(Some(1)))) =>
            {
                self.cat(items)
            }
            ("operator.add", [Value::Tensor(a), Value::Tensor(b)]) => Ok(Value::Tensor(self.op(
                Op::Add,
                self.shape(*b),
                &[*a, *b],
                &[],
                [0, 0],
            ))),
            ("operator.add", [Value::Tensor(a), Value::Deferred(d)]) => match &self.deferred[*d] {
                Deferred::ScaledImage(gamma) => {
                    let gamma = f64(gamma)?;
                    let gamma32 = self.weight(Some(&gamma), true)?;
                    let gamma16 = self.weight(Some(&gamma), false)?;
                    Ok(Value::Tensor(self.op(
                        Op::Rgb,
                        (128, 128, 3),
                        &[*a, 0],
                        &[gamma32, gamma16],
                        [0, 0],
                    )))
                }
                Deferred::Shuffled(_) => Err(unsupported(
                    "A GateRV3 pixel shuffle must feed a concatenation",
                )),
            },
            ("operator.mul", [Value::Param(gamma), Value::Tensor(0)]) => {
                Ok(self.defer(Deferred::ScaledImage(gamma.clone())))
            }
            _ => Err(unsupported(format!(
                "GateRV3 export does not support {name}({args:?})"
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
            "GateRV3 export does not support method {name}({args:?})"
        )))
    }

    fn cat(&mut self, items: &[Value]) -> Result<Value> {
        if let [Value::Deferred(d), Value::Tensor(shortcut)] = items
            && let Deferred::Shuffled(current) = self.deferred[*d]
        {
            let (h, w, c) = self.shape(current);
            if self.shape(*shortcut) != (h * 2, w * 2, c / 4) {
                return Err(unsupported(
                    "Incompatible GateRV3 encoder and decoder feature shapes",
                ));
            }
            let merged = self.op(
                Op::ShuffleConcat,
                (h * 2, w * 2, c / 2),
                &[current, *shortcut],
                &[],
                [0, 0],
            );
            return Ok(Value::Tensor(merged));
        }
        let inputs = items.iter().map(tensor).collect::<Result<Vec<_>>>()?;
        let (h, w, _) = self.shape(inputs[0]);
        let channels = inputs.iter().map(|&i| self.shape(i).2).sum();
        Ok(Value::Tensor(self.op(
            Op::Concat,
            (h, w, channels),
            &inputs,
            &[],
            [0, 0],
        )))
    }
}

impl Forward<Lowering> for nn::Conv2d {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        Ok(Value::Tensor(b.conv(a, self)?))
    }
}

impl Forward<Lowering> for nn::Identity {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        nn::single(args)
    }
}

impl Forward<Lowering> for nn::PixelUnshuffle {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        if self.int("downscale_factor")? != 2 {
            return Err(unsupported(format!(
                "Unsupported GateRV3 pixel unshuffle: {}",
                self.path
            )));
        }
        let (h, w, c) = b.shape(a);
        Ok(Value::Tensor(b.op(
            Op::Shuffle,
            (h / 2, w / 2, 4 * c),
            &[a],
            &[],
            [0, 0],
        )))
    }
}

impl Forward<Lowering> for nn::PixelShuffle {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        if self.int("upscale_factor")? != 2 {
            return Err(unsupported(format!(
                "Unsupported GateRV3 pixel shuffle: {}",
                self.path
            )));
        }
        Ok(b.defer(Deferred::Shuffled(a)))
    }
}

impl Forward<Lowering> for Conv3XC {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        Ok(Value::Tensor(b.conv3xc(a, self)?))
    }
}

impl Forward<Lowering> for SPAB {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        let (out, first) = b.span(a, self)?;
        Ok(if self.flag("end")? {
            Value::List(vec![Value::Tensor(out), Value::Tensor(first)])
        } else {
            Value::Tensor(out)
        })
    }
}

impl Forward<Lowering> for MetaGated {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        let local = b.local(a, self)?;
        Ok(Value::Tensor(b.global_block(
            local,
            &self.glob,
            Some(&self.gamma1),
        )?))
    }
}

impl Forward<Lowering> for GatedCNNBlock {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = tensor(&nn::single(args)?)?;
        Ok(Value::Tensor(b.global_block(a, self, None)?))
    }
}
