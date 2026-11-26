use std::fs;
use std::path::Path;

use crate::activation::Activation;
use crate::error::{NnError, Result};
use crate::layer::{DenseLayer, DropoutLayer, Layer};
use crate::matrix::Matrix;
use crate::network::Sequential;

const MAGIC: &[u8; 4] = b"NNRS";
const FORMAT_VERSION: u32 = 1;
const LAYER_TAG_DENSE: u8 = 1;
const LAYER_TAG_DROPOUT: u8 = 2;

// packs model weights into a binary buffer with a trailing 64-bit checksum
pub fn to_bytes(model: &Sequential) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&(model.layers().len() as u32).to_le_bytes());

    for layer in model.layers() {
        match layer {
            Layer::Dense(dense) => {
                buf.push(LAYER_TAG_DENSE);
                buf.extend_from_slice(&(dense.in_dim() as u64).to_le_bytes());
                buf.extend_from_slice(&(dense.out_dim() as u64).to_le_bytes());
                let (act_code, act_param) = dense.activation().to_wire();
                buf.push(act_code);
                buf.extend_from_slice(&act_param.to_le_bytes());
                for &w in dense.weights().as_slice() {
                    buf.extend_from_slice(&w.to_le_bytes());
                }
                for &b in dense.bias().as_slice() {
                    buf.extend_from_slice(&b.to_le_bytes());
                }
            }
            Layer::Dropout(drop) => {
                buf.push(LAYER_TAG_DROPOUT);
                buf.extend_from_slice(&drop.rate().to_le_bytes());
            }
        }
    }

    let checksum = fnv1a_64(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf
}

// verifies the header, version, and trailing checksum before rebuilding layers
pub fn from_bytes(bytes: &[u8]) -> Result<Sequential> {
    if bytes.len() < 4 + 4 + 4 + 8 {
        return Err(NnError::Serialization("payload too short".to_string()));
    }

    let (payload, checksum_bytes) = bytes.split_at(bytes.len() - 8);
    let expected_checksum = u64::from_le_bytes(
        checksum_bytes
            .try_into()
            .expect("checksum slice has length 8"),
    );
    let actual_checksum = fnv1a_64(payload);
    if expected_checksum != actual_checksum {
        return Err(NnError::Serialization(format!(
            "checksum mismatch: expected {expected_checksum:#018x}, got {actual_checksum:#018x}"
        )));
    }

    let mut cursor = ByteCursor::new(payload);
    let magic = cursor.read_bytes(4)?;
    if magic != MAGIC {
        return Err(NnError::Serialization("invalid file magic".to_string()));
    }
    let version = cursor.read_u32()?;
    if version != FORMAT_VERSION {
        return Err(NnError::Serialization(format!(
            "unsupported format version: {version}"
        )));
    }

    let layer_count = cursor.read_u32()? as usize;
    let mut model = Sequential::new();

    for idx in 0..layer_count {
        let tag = cursor.read_u8()?;
        match tag {
            LAYER_TAG_DENSE => {
                let in_dim = cursor.read_u64()? as usize;
                let out_dim = cursor.read_u64()? as usize;
                let act_code = cursor.read_u8()?;
                let act_param = cursor.read_f64()?;
                let activation = Activation::from_wire(act_code, act_param)?;

                let weight_len = in_dim.checked_mul(out_dim).ok_or_else(|| {
                    NnError::Serialization("dense weight count overflow".to_string())
                })?;
                let mut w_data = Vec::with_capacity(weight_len);
                for _ in 0..weight_len {
                    w_data.push(cursor.read_f64()?);
                }
                let mut b_data = Vec::with_capacity(out_dim);
                for _ in 0..out_dim {
                    b_data.push(cursor.read_f64()?);
                }
                let weights = Matrix::from_vec(in_dim, out_dim, w_data)?;
                let bias = Matrix::from_vec(1, out_dim, b_data)?;
                let dense = DenseLayer::from_params(weights, bias, activation)?;
                model.push_layer(Layer::Dense(Box::new(dense)));
            }
            LAYER_TAG_DROPOUT => {
                let rate = cursor.read_f64()?;
                let drop = DropoutLayer::new(rate, (idx as u64).wrapping_add(1))?;
                model.push_layer(Layer::Dropout(drop));
            }
            other => {
                return Err(NnError::Serialization(format!(
                    "unknown layer tag {other} at index {idx}"
                )));
            }
        }
    }

    if cursor.remaining() != 0 {
        return Err(NnError::Serialization(format!(
            "unexpected trailing {} bytes",
            cursor.remaining()
        )));
    }

    Ok(model)
}

pub fn save_to_file(model: &Sequential, path: &Path) -> Result<()> {
    let bytes = to_bytes(model);
    fs::write(path, bytes)?;
    Ok(())
}

pub fn load_from_file(path: &Path) -> Result<Sequential> {
    let bytes = fs::read(path)?;
    from_bytes(&bytes)
}

fn fnv1a_64(data: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(NnError::Serialization("unexpected end of payload".into()));
        }
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().expect("4 bytes");
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().expect("8 bytes");
        Ok(u64::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().expect("8 bytes");
        Ok(f64::from_le_bytes(b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn roundtrip_preserves_predictions_exactly() {
        let mut rng = Rng::new(2026);
        let mut model = Sequential::new();
        model
            .add_dense(3, 6, Activation::LeakyReLU(0.02), &mut rng)
            .unwrap();
        model.add_dropout(0.25, 11).unwrap();
        model
            .add_dense(6, 2, Activation::Sigmoid, &mut rng)
            .unwrap();

        let x = Matrix::from_vec(2, 3, vec![0.1, -0.5, 0.8, -0.3, 0.4, 0.2]).unwrap();
        let before = model.predict(&x).unwrap();

        let bytes = to_bytes(&model);
        let mut restored = from_bytes(&bytes).unwrap();
        let after = restored.predict(&x).unwrap();

        assert_eq!(before, after);
        assert_eq!(model.param_count(), restored.param_count());
    }

    #[test]
    fn corrupted_byte_triggers_checksum_error() {
        let mut rng = Rng::new(5);
        let mut model = Sequential::new();
        model.add_dense(2, 2, Activation::ReLU, &mut rng).unwrap();

        let mut bytes = to_bytes(&model);
        bytes[10] ^= 0xff;
        assert!(matches!(from_bytes(&bytes), Err(NnError::Serialization(_))));
    }
}
