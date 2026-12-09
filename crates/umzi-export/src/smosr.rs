//! Lower an SMoSR model, rebuilt from its checkpoint by the generated code,
//! into the packed convolution weights of the native kernel.
//!
//! The generated code runs the traced forward of the container classes
//! (`SMoSR`, the upsampler and the block lists) and calls into this module for
//! the classes the kernel fuses. Every convolution runs in the order the packer
//! writes it, so the schedule is the sequence of filters the forward visits.
//! The output matches `_smosr.py` byte for byte.

use candle_core::{DType, Tensor};

use crate::checkpoint::State;
use crate::generated::smosr::{
    ConvNXC, DOConv2d, DOConv2dV0, DOConv2dV1, SMB, SMBBody0, SMBBody2, SMBBody4, SMBShort, SMoSR,
};
use crate::nn::{self, Attr, Forward, Loader, Settings, Value};
use crate::{Result, unsupported};

pub const FAMILY: u32 = 5;
pub const SCHEMA: u32 = 2;

/// Input and output channels, scale, reflection padding, base width, and the
/// block counts of the first list, the middle list, and the end block.
const CONFIG: [usize; 8] = [3, 3, 2, 2, 48, 2, 3, 1];
/// Weight lanes the kernel pads each filter to: input, output and kernel width.
const FILTERS: [(usize, usize, usize); 22] = [
    (8, 16, 1),
    (8, 48, 1),
    (8, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (48, 48, 3),
    (48, 96, 3),
    (48, 48, 3),
    (64, 16, 3),
];

pub(crate) fn export(state: &State) -> Result<crate::Model> {
    let mut loader = Loader::new(state, |_| false);
    let model = SMoSR::load(&mut loader, "", &[])?;
    loader.finish()?;
    let rep = check(&model)?;

    let mut b = Lowering {
        rep,
        filters: Vec::new(),
    };
    let output = model.forward(&mut b, vec![Value::Tensor(CONFIG[0] as i32)])?;
    if !matches!(output, Value::Tensor(c) if c == CONFIG[1] as i32) {
        return Err(unsupported("The SMoSR forward must end in its RGB output"));
    }
    let weights = b.pack()?;
    Ok(crate::Model {
        family: FAMILY,
        schema: SCHEMA,
        sections: vec![
            (
                1,
                CONFIG
                    .iter()
                    .flat_map(|v| (*v as u32).to_le_bytes())
                    .collect(),
            ),
            (3, weights),
        ],
    })
}

/// The topology the native SMoSR kernel supports; returns whether the model
/// uses re-parameterized `ConvNXC` blocks (`rep`) rather than `DOConv2d`.
#[allow(clippy::float_cmp)]
fn check(model: &SMoSR) -> Result<bool> {
    let [_, _, scale, context, _, _, middle, _] = CONFIG;
    if model.int("scale")? != (context * scale) as i64 || model.blocks_2.len() != middle {
        return Err(unsupported("Unsupported SMoSR topology"));
    }
    // Resselt builds the upsampler from this buffer: block version, upsampler
    // kind, scale, input width, output width, middle width, groups and `rep`.
    let meta = model
        .upsampler
        .MetaUpsample
        .to_dtype(DType::F64)?
        .to_vec1::<f64>()?;
    let [kind, upscale, out, rep] = [1, 2, 4, 7].map(|i| meta.get(i).copied().unwrap_or(-1.0));
    // Kind 1 is the direct pixel-shuffle upsampler: one convolution, then the shuffle.
    if (kind, upscale, out) != (1.0, scale as f64, CONFIG[1] as f64) || (rep != 0.0 && rep != 1.0) {
        return Err(unsupported("Unsupported SMoSR topology"));
    }
    Ok(rep == 1.0)
}

/// The convolutions the forward visits, in the order the packer writes them.
fn expected() -> Vec<(usize, usize, usize)> {
    let [cin, cout, scale, _, dim, first, middle, end] = CONFIG;
    let rgb_skip = cin * scale * scale;
    let mut filters = vec![(cin, rgb_skip, 1), (cin, dim, 1)];
    for index in 0..first + middle + end {
        filters.extend([
            (if index == 0 { cin } else { dim }, dim, 3),
            (dim, dim, 3),
            (dim, 2 * dim, 3),
        ]);
    }
    filters.push((dim, dim, 3));
    filters.push((rgb_skip + dim, cout * scale * scale, 3));
    filters
}

fn f64(tensor: &Tensor) -> Result<Tensor> {
    Ok(tensor.to_dtype(DType::F64)?)
}

/// A tensor's channel count: the only thing about it the lowering follows.
fn channels(value: &Value) -> Result<usize> {
    match value {
        Value::Tensor(c) => Ok(*c as usize),
        other => Err(unsupported(format!(
            "Expected an SMoSR tensor, got {other:?}"
        ))),
    }
}

/// A convolution's weight (output, input, height, width) and bias in float64.
struct Filter {
    weight: Tensor,
    bias: Tensor,
}

pub struct Lowering {
    rep: bool,
    filters: Vec<Filter>,
}

impl Lowering {
    /// Check the filters against the kernel's layout and pack them.
    fn pack(&self) -> Result<Vec<u8>> {
        let expected = expected();
        if self.filters.len() != expected.len() {
            return Err(unsupported(format!(
                "Unsupported SMoSR topology: {} convolutions, expected {}",
                self.filters.len(),
                expected.len()
            )));
        }
        let mut weights = Vec::new();
        for ((filter, expected), (inputs, outputs, _)) in
            self.filters.iter().zip(expected).zip(FILTERS)
        {
            let (o, i, k, _) = filter.weight.dims4()?;
            if (i, o, k) != expected || filter.weight.dims()[3] != k {
                return Err(unsupported(format!(
                    "Unsupported SMoSR convolution. Expected {} to {}, {}x{}",
                    expected.0, expected.1, expected.2, expected.2
                )));
            }
            let weight = filter
                .weight
                .pad_with_zeros(1, 0, inputs - i)?
                .pad_with_zeros(0, 0, outputs - o)?
                .permute((0, 2, 3, 1))?;
            let bias = filter.bias.pad_with_zeros(0, 0, outputs - o)?;
            for tensor in [weight, bias] {
                // Round float64 values to the packed float32.
                let values = tensor
                    .contiguous()?
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                if !values.iter().all(|v| v.is_finite()) {
                    return Err(unsupported("Non-finite SMoSR parameter after conversion"));
                }
                weights.resize(weights.len().next_multiple_of(256), 0);
                weights.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        Ok(weights)
    }

    /// Record a convolution whose input has `a` channels. `layer` is the
    /// `nn.Conv2d` that runs it, `weight` and `bias` what it is packed as.
    fn conv(
        &mut self,
        a: usize,
        layer: &nn::Conv2d,
        weight: Tensor,
        bias: Tensor,
    ) -> Result<Value> {
        let (o, i, k, _) = weight.dims4()?;
        let ints = |key: &str, want: &[i64]| match layer.attr(key) {
            // Settings that vary between instances are not recorded; Resselt builds them.
            Some(Attr::Ints(have)) => have == want,
            None => true,
            Some(_) => false,
        };
        let size = k as i64;
        if i != a
            || bias.dims() != [o]
            || layer.weight.dims() != weight.dims()
            || layer.bias.as_ref().map(Tensor::dims) != Some(&[o][..])
            || !ints("kernel_size", &[size, size])
            || !ints("padding", &[size / 2, size / 2])
            || !ints("stride", &[1, 1])
            || !ints("dilation", &[1, 1])
            || !ints("groups", &[1])
            || !matches!(layer.attr("padding_mode"), None | Some(Attr::Str("zeros")))
        {
            return Err(unsupported(format!(
                "Unsupported SMoSR convolution: {}",
                layer.path
            )));
        }
        self.filters.push(Filter { weight, bias });
        Ok(Value::Tensor(o as i32))
    }

    /// Fuse a `ConvNXC` into its 3x3 `eval_conv`, as Resselt's `update_params` does.
    fn conv3xc(&mut self, a: usize, block: &ConvNXC) -> Result<Value> {
        let (w1, b1) = doconv(&block.conv._0)?;
        let (w2, b2) = doconv(&block.conv._1)?;
        let (w3, b3) = doconv(&block.conv._2)?;
        let (sk, sk_bias) = doconv(&block.sk)?;
        let (m, i) = (w1.dims()[0], w1.dims()[1]);
        let (n, o) = (w2.dims()[0], w3.dims()[0]);
        // Resselt's gain is 2, and the 1x1, 3x3, 1x1 stack feeds a 1x1 skip.
        if [m, n] != [2 * i, 2 * o]
            || w1.dims() != [m, i, 1, 1]
            || w2.dims() != [n, m, 3, 3]
            || w3.dims() != [o, n, 1, 1]
            || sk.dims() != [o, i, 1, 1]
        {
            return Err(unsupported(format!(
                "Unsupported SMoSR ConvNXC: {}",
                block.path
            )));
        }
        let w = w2
            .permute((0, 2, 3, 1))?
            .reshape((n * 9, m))?
            .matmul(&w1.reshape((m, i))?)?
            .reshape((n, 3, 3, i))?
            .permute((0, 3, 1, 2))?;
        let weight = (w3
            .reshape((o, n))?
            .matmul(&w.reshape((n, i * 9))?)?
            .reshape((o, i, 3, 3))?
            + sk.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?)?;
        let hidden = (w2
            .broadcast_mul(&b1.reshape((1, m, 1, 1))?)?
            .sum((1, 2, 3))?
            + b2)?;
        let bias = ((w3
            .broadcast_mul(&hidden.reshape((1, n, 1, 1))?)?
            .sum((1, 2, 3))?
            + b3)?
            + sk_bias)?;
        self.conv(a, &block.eval_conv, weight, bias)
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
                "Unsupported SMoSR {name} arguments: {args:?}"
            ))),
        };
        match (name, args.as_slice()) {
            // The tiler pads input to the package alignment before inference.
            ("torch.nn.functional.pad", [tensor @ Value::Tensor(_), _])
                if kwargs
                    .iter()
                    .any(|(k, v)| *k == "mode" && matches!(v, Value::Str("reflect"))) =>
            {
                Ok(tensor.clone())
            }
            ("torch.cat", [Value::List(items), Value::Int(Some(1))]) => Ok(Value::Tensor(
                items
                    .iter()
                    .map(|item| channels(item).map(|c| c as i32))
                    .sum::<Result<i32>>()?,
            )),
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
            ("operator.sub", [..]) => arithmetic(i64::checked_sub, &args),
            _ => Err(unsupported(format!(
                "SMoSR export does not support {name}({args:?})"
            ))),
        }
    }

    pub fn call_method(
        &mut self,
        name: &str,
        args: Vec<Value>,
        _: Vec<(&str, Value)>,
    ) -> Result<Value> {
        match (name, args.as_slice()) {
            ("add_", [Value::Tensor(a), Value::Tensor(b)]) if a == b => Ok(Value::Tensor(*a)),
            _ => Err(unsupported(format!(
                "SMoSR export does not support method {name}({args:?})"
            ))),
        }
    }
}

/// The `eval_conv` of a `DOConv2d`, as its `update_eval` computes it: `W`, or
/// `D + d_diag` applied to `W`, scaled by `mul`. `kernel` is the square kernel width.
fn doconv_parts(
    path: &str,
    kernel: usize,
    w: &Tensor,
    d: Option<(&Tensor, &Tensor)>,
    mul: &Tensor,
    bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (o, i, kk) = w.dims3()?;
    // `W` and the optional `D` flatten the square kernel.
    if kernel * kernel != kk
        || mul.dims() != [1]
        || bias.dims() != [o]
        || d.is_some_and(|(d, d_diag)| d.dims() != [i, kk, kk] || d_diag.dims() != [i, kk, kk])
    {
        return Err(unsupported(format!("Unsupported SMoSR DOConv2d: {path}")));
    }
    let (w, mul) = (f64(w)?, f64(mul)?);
    let weight = match d {
        None => w,
        Some((d, d_diag)) => dow(&w, &(f64(d)? + f64(d_diag)?)?)?,
    };
    let weight = weight
        .reshape((o, i, kernel, kernel))?
        .broadcast_mul(&mul.reshape((1, 1, 1, 1))?)?;
    Ok((weight, f64(bias)?.broadcast_mul(&mul)?))
}

fn doconv_v0(l: &DOConv2dV0) -> Result<(Tensor, Tensor)> {
    doconv_parts(&l.path, 1, &l.W, None, &l.mul, &l.bias)
}

fn doconv_v1(l: &DOConv2dV1) -> Result<(Tensor, Tensor)> {
    let kernel = l.ints("kernel_size")?[0] as usize;
    doconv_parts(
        &l.path,
        kernel,
        &l.W,
        Some((&l.D, &l.d_diag)),
        &l.mul,
        &l.bias,
    )
}

fn doconv(layer: &DOConv2d) -> Result<(Tensor, Tensor)> {
    match layer {
        DOConv2d::DOConv2dV0(l) => doconv_v0(l),
        DOConv2d::DOConv2dV1(l) => doconv_v1(l),
    }
}

/// `torch.einsum('ims,ois->oim', d, w)` for `d` of shape (i, m, s) and `w` of (o, i, s).
fn dow(w: &Tensor, d: &Tensor) -> Result<Tensor> {
    Ok(d.matmul(&w.permute((1, 2, 0))?.contiguous()?)?
        .permute((2, 0, 1))?
        .contiguous()?)
}

impl Forward<Lowering> for nn::Conv2d {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = channels(&nn::single(args)?)?;
        let bias = self
            .bias
            .as_ref()
            .ok_or_else(|| unsupported(format!("{} needs a bias", self.path)))?;
        b.conv(a, self, f64(&self.weight)?, f64(bias)?)
    }
}

impl Forward<Lowering> for nn::PixelShuffle {
    fn forward(&self, _: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = channels(&nn::single(args)?)?;
        let factor = self.int("upscale_factor")? as usize;
        if factor != CONFIG[2] || a % (factor * factor) != 0 {
            return Err(unsupported(format!(
                "Unsupported SMoSR pixel shuffle: {}",
                self.path
            )));
        }
        Ok(Value::Tensor((a / (factor * factor)) as i32))
    }
}

impl Forward<Lowering> for ConvNXC {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let a = channels(&nn::single(args)?)?;
        if !b.rep {
            return Err(unsupported(format!(
                "{} is a ConvNXC in a model that is not re-parameterized",
                self.path
            )));
        }
        b.conv3xc(a, self)
    }
}

impl Lowering {
    /// A `DOConv2d` outside a `ConvNXC`, which runs as its `eval_conv`.
    fn standalone(
        &mut self,
        args: Vec<Value>,
        path: &str,
        eval_conv: &nn::Conv2d,
        (weight, bias): (Tensor, Tensor),
    ) -> Result<Value> {
        let a = channels(&nn::single(args)?)?;
        if self.rep {
            return Err(unsupported(format!(
                "{path} is a DOConv2d in a re-parameterized model"
            )));
        }
        self.conv(a, eval_conv, weight, bias)
    }
}

impl Forward<Lowering> for DOConv2dV0 {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        b.standalone(args, &self.path, &self.eval_conv, doconv_v0(self)?)
    }
}

impl Forward<Lowering> for DOConv2dV1 {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        b.standalone(args, &self.path, &self.eval_conv, doconv_v1(self)?)
    }
}

/// The convolution fields of an `SMB` body hold either class.
macro_rules! either_convolution {
    ($($name:ident),*) => {$(
        impl Forward<Lowering> for $name {
            fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
                match self {
                    Self::ConvNXC(m) => m.forward(b, args),
                    Self::DOConv2d(m) => m.forward(b, args),
                }
            }
        }
    )*};
}

either_convolution!(SMBBody0, SMBBody2, SMBBody4);

impl Forward<Lowering> for SMB {
    fn forward(&self, b: &mut Lowering, args: Vec<Value>) -> Result<Value> {
        let x = nn::single(args)?;
        // The packer writes the shortcut convolution before the body.
        let shortcut = match &self.short {
            SMBShort::Conv2d(short) => short.forward(b, vec![x.clone()])?,
            SMBShort::Identity(_) => x.clone(),
        };
        let body = &self.body;
        let y = body._0.forward(b, vec![x])?;
        let y = body._2.forward(b, vec![y])?;
        let y = body._4.forward(b, vec![y])?;
        // `chunk(2, 1)` splits the output from the gate; the shortcut adds to the output.
        let out = channels(&y)? / 2;
        if channels(&y)? != 2 * out || channels(&shortcut)? != out {
            return Err(unsupported(format!(
                "Unsupported SMoSR block: {}",
                self.path
            )));
        }
        Ok(Value::Tensor(out as i32))
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn dow_matches_the_einsum_definition() {
        let device = Device::Cpu;
        let (o, i, s) = (3, 2, 4);
        let w = Tensor::arange(0f64, (o * i * s) as f64, &device)
            .unwrap()
            .reshape((o, i, s))
            .unwrap();
        let d = (Tensor::arange(0f64, (i * s * s) as f64, &device)
            .unwrap()
            .reshape((i, s, s))
            .unwrap()
            * 0.5)
            .unwrap();
        let got = dow(&w, &d).unwrap().to_vec3::<f64>().unwrap();
        let (w, d) = (w.to_vec3::<f64>().unwrap(), d.to_vec3::<f64>().unwrap());
        for (oi, row) in got.iter().enumerate() {
            for (ii, col) in row.iter().enumerate() {
                for (mi, value) in col.iter().enumerate() {
                    let want: f64 = (0..s).map(|si| d[ii][mi][si] * w[oi][ii][si]).sum();
                    assert!((value - want).abs() < 1e-9, "{oi} {ii} {mi}");
                }
            }
        }
    }

    #[test]
    fn expected_filters_match_the_kernel_layout() {
        let filters = expected();
        assert_eq!(filters.len(), FILTERS.len());
        for ((i, o, k), (inputs, outputs, width)) in filters.into_iter().zip(FILTERS) {
            assert!(i <= inputs && o <= outputs && k == width);
        }
    }
}
