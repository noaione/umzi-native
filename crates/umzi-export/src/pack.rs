//! The weights section: tensors written one after another, each starting on
//! a 256-byte boundary, as the Python packers write them.

use candle_core::{DType, Tensor};
use half::f16;

use crate::{Result, unsupported};

pub const ALIGNMENT: usize = 256;

#[derive(Debug, Default)]
pub struct Weights {
    pub bytes: Vec<u8>,
    /// The byte size of each tensor, without padding.
    pub sizes: Vec<usize>,
}

impl Weights {
    /// `tensor.to(torch.float32)`, rejecting NaN and infinity.
    pub fn f32(&mut self, tensor: &Tensor) -> Result<()> {
        let values = tensor
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err(unsupported("Non-finite parameter"));
        }
        self.write(values.iter().flat_map(|v| v.to_le_bytes()))
    }

    /// `tensor.to(torch.float16)` (through float32), rejecting NaN and infinity.
    pub fn f16(&mut self, tensor: &Tensor) -> Result<()> {
        let values = tensor
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let values: Vec<f16> = values.into_iter().map(f16::from_f32).collect();
        if !values.iter().all(|v| v.is_finite()) {
            return Err(unsupported("Non-finite parameter"));
        }
        self.write(values.iter().flat_map(|v| v.to_le_bytes()))
    }

    fn write(&mut self, data: impl Iterator<Item = u8>) -> Result<()> {
        self.bytes
            .resize(self.bytes.len().next_multiple_of(ALIGNMENT), 0);
        let start = self.bytes.len();
        self.bytes.extend(data);
        self.sizes.push(self.bytes.len() - start);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn tensors_start_on_alignment_and_reject_nan() {
        let mut w = Weights::default();
        w.f32(&Tensor::new(&[1f32, 2., 3.], &Device::Cpu).expect("tensor"))
            .expect("f32");
        w.f16(&Tensor::new(&[1f32], &Device::Cpu).expect("tensor"))
            .expect("f16");
        assert_eq!(w.sizes, [12, 2]);
        assert_eq!(w.bytes.len(), ALIGNMENT + 2);
        assert_eq!(&w.bytes[ALIGNMENT..], f16::ONE.to_le_bytes());
        assert!(
            w.f32(&Tensor::new(&[f32::NAN], &Device::Cpu).expect("tensor"))
                .is_err()
        );
    }
}
