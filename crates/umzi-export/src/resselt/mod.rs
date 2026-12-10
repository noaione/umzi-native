//! Ports of the Resselt architectures the native kernels run: each family's
//! detection, its config read from tensor shapes, and its module tree.

use candle_core::Tensor;
use candle_nn::{Conv2dConfig, VarBuilder};

use crate::checkpoint::State;
use crate::torch::{Conv2d, conv2d, conv2d_no_bias};
use crate::{Result, unsupported};

pub mod mosr;

/// `KeyCondition.has_all`.
pub fn has_all(state: &State, keys: &[&str]) -> bool {
    keys.iter().all(|key| state.contains_key(*key))
}

/// `KeyCondition.has_any`.
pub fn has_any(state: &State, keys: &[&str]) -> bool {
    keys.iter().any(|key| state.contains_key(*key))
}

/// `resselt.utilities.DySample`.
#[derive(Debug)]
pub struct DySample {
    pub scale: usize,
    pub groups: usize,
    pub end_convolution: bool,
    pub end_conv: Option<Conv2d>,
    pub offset: Conv2d,
    pub scope: Conv2d,
    pub init_pos: Tensor,
}

impl DySample {
    pub fn new(
        in_channels: usize,
        out_ch: usize,
        scale: usize,
        groups: usize,
        end_convolution: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        if in_channels < groups || !in_channels.is_multiple_of(groups) {
            return Err(unsupported("Incorrect in_channels and groups values."));
        }
        let out_channels = 2 * groups * scale * scale;
        let cfg = Conv2dConfig::default();
        let end_conv = if end_convolution {
            Some(conv2d(in_channels, out_ch, 1, cfg, vb.pp("end_conv"))?)
        } else {
            None
        };
        Ok(Self {
            scale,
            groups,
            end_convolution,
            end_conv,
            offset: conv2d(in_channels, out_channels, 1, cfg, vb.pp("offset"))?,
            scope: conv2d_no_bias(in_channels, out_channels, 1, cfg, vb.pp("scope"))?,
            init_pos: vb.get((1, out_channels, 1, 1), "init_pos")?,
        })
    }
}
