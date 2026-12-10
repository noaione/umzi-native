//! `exporter/_moesr.py`: pack the direct-shuffle MoESR topology for the
//! native CUDA session.

use candle_core::{DType, Tensor};

use crate::archs::moesr::{Blocks, GatedCNNBlock, Layer, MoESR};
use crate::pack::Weights;
use crate::torch::Conv2d;
use crate::{Model, Result, unsupported};

pub const FAMILY: u32 = 4;
pub const SCHEMA: u32 = 1;

/// `MOESR_CONFIG`: input and output channels, scale, alignment, width,
/// groups, full and reduced blocks per group, and their hidden widths.
const CONFIG: [usize; 10] = [3, 3, 4, 2, 64, 9, 4, 3, 170, 96];
const NORM_EPS: f64 = 1e-6;
const LEAKY_SLOPE: f64 = 0.1;

struct Packer {
    weights: Weights,
}

impl Packer {
    /// `Packer.add`: unlike the other packers, the values are not checked
    /// for NaN or infinity.
    fn add(&mut self, value: &Tensor, dtype: DType) -> Result<()> {
        self.weights.put(value, dtype)?;
        Ok(())
    }

    fn layer(&mut self, layer: &Layer, cin: usize, cout: usize, kernel: [usize; 2]) -> Result<()> {
        let Layer::Conv2d(layer) = layer else {
            return Err(unsupported(format!(
                "Unsupported MoESR convolution: {layer:?}"
            )));
        };
        self.conv(layer, cin, cout, kernel, 1)
    }

    fn conv(
        &mut self,
        layer: &Conv2d,
        cin: usize,
        cout: usize,
        kernel: [usize; 2],
        groups: usize,
    ) -> Result<()> {
        let cfg = layer.config();
        // `padding_mode` is always "zeros": no MoESR convolution sets another.
        if (layer.in_channels, layer.out_channels, cfg.groups) != (cin, cout, groups)
            || layer.kernel_size != kernel
            || layer.padding != [kernel[0] / 2, kernel[1] / 2]
            || cfg.stride != 1
            || cfg.dilation != 1
            || layer.bias().is_none()
        {
            return Err(unsupported(format!(
                "Unsupported MoESR convolution: {cin}->{cout} expected, got {}->{} kernel {:?}",
                layer.in_channels, layer.out_channels, layer.kernel_size
            )));
        }
        if groups == 1 {
            // OIHW to OHWI.
            self.add(&layer.weight().permute((0, 2, 3, 1))?, DType::F16)?;
        } else {
            self.add(layer.weight(), DType::F32)?;
        }
        if let Some(bias) = layer.bias() {
            self.add(bias, DType::F32)?;
        }
        Ok(())
    }

    fn gated(&mut self, layer: &GatedCNNBlock, dim: usize, hidden: usize) -> Result<()> {
        if layer.norm.eps != NORM_EPS
            || !matches!(layer.act, Layer::Mish)
            || layer.split_indices != [hidden as i64, hidden as i64 - dim as i64, dim as i64]
            || layer.conv.split_indexes != [40, 8, 8, 8]
            || layer.gamma.dims() != [1, dim, 1, 1]
        {
            return Err(unsupported("Unsupported MoESR gated block"));
        }
        self.add(&layer.norm.weight, DType::F32)?;
        self.add(&layer.norm.bias, DType::F32)?;
        self.conv(&layer.fc1, dim, 2 * hidden, [3, 3], 1)?;
        self.conv(&layer.conv.dwconv_hw, 8, 8, [3, 3], 8)?;
        self.conv(&layer.conv.dwconv_w, 8, 8, [1, 11], 8)?;
        self.conv(&layer.conv.dwconv_h, 8, 8, [11, 1], 8)?;
        self.conv(&layer.fc2, hidden, dim, [3, 3], 1)?;
        self.add(&layer.gamma, DType::F32)
    }

    fn group(&mut self, group: &Blocks, dim: usize) -> Result<()> {
        let [_, _, _, _, _, _, full, reduced, full_hidden, reduced_hidden] = CONFIG;
        if group.blocks.len() != full || group.msg.gated.len() != reduced {
            return Err(unsupported("Unsupported MoESR group"));
        }
        for layer in &group.blocks {
            self.gated(layer, dim, full_hidden)?;
        }
        let (down, up) = (&group.msg.down, &group.msg.up);
        // `down` and `up` are fixed-size arrays: their lengths need no check.
        let is_slope = |layer: &Layer| matches!(layer, Layer::LeakyReLU(s) if *s == LEAKY_SLOPE);
        if !matches!(down[1], Layer::PixelUnshuffle(2))
            || !matches!(up[1], Layer::PixelShuffle(2))
            || !is_slope(&down[2])
            || !is_slope(&up[2])
        {
            return Err(unsupported("Unsupported MoESR multiscale branch"));
        }
        self.layer(&down[0], dim, dim / 4, [3, 3])?;
        for layer in &group.msg.gated {
            self.gated(layer, dim, reduced_hidden)?;
        }
        self.layer(&up[0], dim, dim * 4, [3, 3])
    }

    fn build(&mut self, model: &MoESR) -> Result<()> {
        let [cin, cout, scale, _, dim, groups, ..] = CONFIG;
        if model.scale != scale || model.blocks.len() != groups || model.upscale.layers.len() != 2 {
            return Err(unsupported("Unsupported MoESR topology"));
        }
        self.conv(&model.in_to_dim, cin, dim, [3, 3], 1)?;
        for group in &model.blocks {
            self.group(group, dim)?;
        }
        let upscale = &model.upscale.layers;
        if !matches!(upscale[1], Layer::PixelShuffle(factor) if factor == scale) {
            return Err(unsupported("MoESR requires direct 4x pixel shuffle"));
        }
        self.layer(&upscale[0], dim, cout * scale * scale, [3, 3])
    }
}

/// `_model.moesr_parameter_sizes`: packed parameter sizes in bytes, in the
/// order used by the native runner.
fn parameter_sizes() -> Vec<usize> {
    let [
        _,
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
    let branch = dim / 8;
    let convolution = |cin: usize, cout: usize| [cin * cout * 9 * 2, cout * 4];
    let block = |hidden: usize| {
        let mut sizes = vec![dim * 4, dim * 4];
        sizes.extend(convolution(dim, 2 * hidden));
        for taps in [9, 11, 11] {
            sizes.extend([branch * taps * 4, branch * 4]);
        }
        sizes.extend(convolution(hidden, dim));
        sizes.push(dim * 4);
        sizes
    };
    let mut sizes = convolution(3, dim).to_vec();
    for _ in 0..groups {
        sizes.extend(block(full_hidden).repeat(full));
        sizes.extend(convolution(dim, dim / 4));
        sizes.extend(block(reduced_hidden).repeat(reduced));
        sizes.extend(convolution(dim, 4 * dim));
    }
    sizes.extend(convolution(dim, 48));
    sizes
}

/// `build_schedule` and `Package.write_model`.
pub fn export(model: &MoESR) -> Result<Model> {
    let mut packer = Packer {
        weights: Weights::default(),
    };
    packer.build(model)?;
    if packer.weights.sizes != parameter_sizes() {
        return Err(unsupported(
            "Packed MoESR parameters differ from the native schema",
        ));
    }
    Ok(Model {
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
            (3, packer.weights.bytes),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_sizes_match_the_config() {
        // 9 groups of 7 blocks (13 tensors each) and two convolutions + the final convolution
        let tensors = 2 + 9 * ((4 + 3) * 13 + 4) + 2;
        assert_eq!(parameter_sizes().len(), tensors);
    }
}
