//! GateRV2 architecture description and parameter-table layout.

use umzi_common::binary::BinaryReader;

use crate::error::{InferError, Result};

use super::MAX_LEVELS;

const ARCHITECTURE_WORDS: usize = 16;

#[derive(Clone, Copy, Default)]
pub(super) struct Architecture {
    pub(super) input: u32,
    pub(super) output: u32,
    pub(super) scale: u32,
    pub(super) alignment: u32,
    pub(super) base: u32,
    pub(super) levels: u32,
    pub(super) latent: u32,
    pub(super) eps: f32,
    pub(super) encoder: [u32; MAX_LEVELS],
    pub(super) decoder: [u32; MAX_LEVELS],
}

impl Architecture {
    pub(super) const fn dim(self, level: usize) -> usize {
        (self.base as usize) << level
    }

    pub(super) const fn latent_dim(self) -> usize {
        (self.base as usize) << (self.levels as usize)
    }

    pub(super) const fn keys(self) -> usize {
        self.latent_dim() / 16
    }
}

pub(super) fn parse_architecture(bytes: &[u8]) -> Result<Architecture> {
    if bytes.len() != ARCHITECTURE_WORDS * 4 {
        return Err(InferError::InvalidArgument(
            "Invalid GateRV2 model metadata size".into(),
        ));
    }
    let mut reader = BinaryReader::new(bytes);
    let mut arch = Architecture {
        input: reader.read_u32()?,
        output: reader.read_u32()?,
        scale: reader.read_u32()?,
        alignment: reader.read_u32()?,
        base: reader.read_u32()?,
        levels: reader.read_u32()?,
        latent: reader.read_u32()?,
        eps: f32::from_bits(reader.read_u32()?),
        encoder: [0; MAX_LEVELS],
        decoder: [0; MAX_LEVELS],
    };
    for v in &mut arch.encoder {
        *v = reader.read_u32()?;
    }
    for v in &mut arch.decoder {
        *v = reader.read_u32()?;
    }

    let mut valid = arch.input == 3
        && arch.output == 3
        && arch.scale == 1
        && (1..=(MAX_LEVELS as u32)).contains(&arch.levels)
        && arch.alignment == (1u32 << arch.levels)
        && (16..=64).contains(&arch.base)
        && arch.base.is_multiple_of(16)
        && (1..=64).contains(&arch.latent)
        && arch.eps > 0.0
        && arch.eps < 1.0
        && (arch.base << (arch.levels - 1)) <= 256
        && (arch.base << arch.levels) / 16 <= 64;
    for i in 0..MAX_LEVELS {
        let used = i < arch.levels as usize;
        valid = valid
            && if used {
                arch.encoder[i] <= 32 && arch.decoder[i] <= 32
            } else {
                arch.encoder[i] == 0 && arch.decoder[i] == 0
            };
    }
    if !valid {
        return Err(InferError::InvalidArgument(
            "Unsupported GateRV2 model architecture".into(),
        ));
    }
    Ok(arch)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Meta {
    pub(super) dim: usize,
    pub(super) norm_scale: usize,
    pub(super) norm_offset: usize,
    pub(super) expand_w: usize,
    pub(super) expand_b: usize,
    pub(super) local_w: usize,
    pub(super) local_b: usize,
    pub(super) sca_w: usize,
    pub(super) sca_b: usize,
    pub(super) gamma0: usize,
    pub(super) glob_scale: usize,
    pub(super) glob_offset: usize,
    pub(super) fc1_w: usize,
    pub(super) fc1_b: usize,
    pub(super) square_w: usize,
    pub(super) square_b: usize,
    pub(super) row_w: usize,
    pub(super) row_b: usize,
    pub(super) column_w: usize,
    pub(super) column_b: usize,
    pub(super) fc2_w: usize,
    pub(super) fc2_b: usize,
    pub(super) gamma1: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Latent {
    pub(super) scale: usize,
    pub(super) offset: usize,
    pub(super) fc1_w: usize,
    pub(super) fc1_b: usize,
    pub(super) qkv_w: usize,
    pub(super) qkv_b: usize,
    pub(super) fc2_w: usize,
    pub(super) fc2_b: usize,
}

#[derive(Clone, Default)]
pub(super) struct Level {
    pub(super) dim: usize,
    pub(super) blocks: Vec<Meta>,
    pub(super) scale_w: usize,
    pub(super) shor_w: usize,
    pub(super) shor_b: usize,
}

#[derive(Clone)]
pub(super) struct Network {
    pub(super) counts: Vec<u64>,
    pub(super) in_w: usize,
    pub(super) in_b: usize,
    pub(super) out_w: usize,
    pub(super) out_b: usize,
    pub(super) encoder: Vec<Level>,
    pub(super) decoder: Vec<Level>,
    pub(super) latent: Vec<Latent>,
}

impl Network {
    fn add(counts: &mut Vec<u64>, count: u64) -> usize {
        counts.push(count);
        counts.len() - 1
    }

    fn meta(counts: &mut Vec<u64>, d: usize) -> Meta {
        let c = d as u64;
        let hidden = 3 * c / 2;
        let branch = c / 8;
        Meta {
            dim: d,
            norm_scale: Self::add(counts, c),
            norm_offset: Self::add(counts, c),
            expand_w: Self::add(counts, 2 * c * c),
            expand_b: Self::add(counts, 2 * c),
            local_w: Self::add(counts, 2 * c * 2 * 9),
            local_b: Self::add(counts, 2 * c),
            sca_w: Self::add(counts, c * c),
            sca_b: Self::add(counts, c),
            gamma0: Self::add(counts, c),
            glob_scale: Self::add(counts, c),
            glob_offset: Self::add(counts, c),
            fc1_w: Self::add(counts, 2 * hidden * c),
            fc1_b: Self::add(counts, 2 * hidden),
            square_w: Self::add(counts, branch * 9),
            square_b: Self::add(counts, branch),
            row_w: Self::add(counts, branch * 11),
            row_b: Self::add(counts, branch),
            column_w: Self::add(counts, branch * 11),
            column_b: Self::add(counts, branch),
            fc2_w: Self::add(counts, c * hidden),
            fc2_b: Self::add(counts, c),
            gamma1: Self::add(counts, c),
        }
    }

    pub(super) fn build(arch: Architecture) -> Self {
        let mut counts = Vec::new();
        let base = u64::from(arch.base);
        let in_w = Self::add(&mut counts, base * u64::from(arch.input) * 9);
        let in_b = Self::add(&mut counts, base);

        let levels = arch.levels as usize;
        let mut encoder = Vec::with_capacity(levels);
        for level in 0..levels {
            let dim = arch.dim(level);
            let count = arch.encoder[level] as usize;
            let mut blocks = Vec::with_capacity(count);
            for _ in 0..count {
                blocks.push(Self::meta(&mut counts, dim));
            }
            let scale_w = Self::add(&mut counts, ((dim as u64) / 2) * (dim as u64) * 9);
            encoder.push(Level {
                dim,
                blocks,
                scale_w,
                shor_w: 0,
                shor_b: 0,
            });
        }

        let l = arch.latent_dim() as u64;
        let k = arch.keys() as u64;
        let mut latent = Vec::with_capacity(arch.latent as usize);
        for _ in 0..arch.latent {
            latent.push(Latent {
                scale: Self::add(&mut counts, l),
                offset: Self::add(&mut counts, l),
                fc1_w: Self::add(&mut counts, 3 * l * l),
                fc1_b: Self::add(&mut counts, 3 * l),
                qkv_w: Self::add(&mut counts, (2 * k + l) * l),
                qkv_b: Self::add(&mut counts, 2 * k + l),
                fc2_w: Self::add(&mut counts, l * 3 * l / 2),
                fc2_b: Self::add(&mut counts, l),
            });
        }

        let mut decoder = Vec::with_capacity(levels);
        for i in 0..levels {
            let d = (arch.latent_dim() as u64) >> i;
            let half = (d / 2) as usize;
            let scale_w = Self::add(&mut counts, 2 * d * d * 9);
            let shor_w = Self::add(&mut counts, (d / 2) * d);
            let shor_b = Self::add(&mut counts, d / 2);
            let count = arch.decoder[i] as usize;
            let mut blocks = Vec::with_capacity(count);
            for _ in 0..count {
                blocks.push(Self::meta(&mut counts, half));
            }
            decoder.push(Level {
                dim: half,
                blocks,
                scale_w,
                shor_w,
                shor_b,
            });
        }

        let out_w = Self::add(&mut counts, u64::from(arch.output) * base * 9);
        let out_b = Self::add(&mut counts, u64::from(arch.output));

        Self {
            counts,
            in_w,
            in_b,
            out_w,
            out_b,
            encoder,
            decoder,
            latent,
        }
    }
}
