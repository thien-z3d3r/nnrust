use crate::error::{NnError, Result};

// stored flat in row-major order
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![1.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected_len = rows.checked_mul(cols).ok_or_else(|| {
            NnError::InvalidArgument("matrix dimensions overflow usize".to_string())
        })?;
        if data.len() != expected_len {
            return Err(NnError::ShapeMismatch {
                expected: format!("{rows}x{cols} ({expected_len} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        Ok(Self { rows, cols, data })
    }

    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self> {
        if rows.is_empty() || rows[0].is_empty() {
            return Err(NnError::EmptyInput);
        }
        let cols = rows[0].len();
        let mut data = Vec::with_capacity(rows.len() * cols);
        for (idx, row) in rows.iter().enumerate() {
            if row.len() != cols {
                return Err(NnError::ShapeMismatch {
                    expected: format!("row length {cols}"),
                    actual: format!("row {idx} length {}", row.len()),
                });
            }
            data.extend_from_slice(row);
        }
        Ok(Self {
            rows: rows.len(),
            cols,
            data,
        })
    }

    pub fn from_fn<F: FnMut(usize, usize) -> f64>(rows: usize, cols: usize, mut f: F) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Self { rows, cols, data }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.cols + col]
    }

    #[inline]
    pub fn set(&mut self, row: usize, col: usize, val: f64) {
        self.data[row * self.cols + col] = val;
    }

    #[inline]
    pub fn row(&self, row: usize) -> &[f64] {
        let start = row * self.cols;
        &self.data[start..start + self.cols]
    }

    pub fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        if indices.is_empty() {
            return Err(NnError::EmptyInput);
        }
        let mut data = Vec::with_capacity(indices.len() * self.cols);
        for &idx in indices {
            if idx >= self.rows {
                return Err(NnError::InvalidArgument(format!(
                    "row index {idx} out of bounds for {} rows",
                    self.rows
                )));
            }
            data.extend_from_slice(self.row(idx));
        }
        Ok(Self {
            rows: indices.len(),
            cols: self.cols,
            data,
        })
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, |a, b| a - b)
    }

    pub fn mul_elem(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, |a, b| a * b)
    }

    pub fn scale(&self, factor: f64) -> Self {
        self.map(|v| v * factor)
    }

    // adds a single bias row across every row in the matrix
    pub fn add_row_bias(&self, bias: &Self) -> Result<Self> {
        if bias.rows != 1 || bias.cols != self.cols {
            return Err(NnError::ShapeMismatch {
                expected: format!("1x{}", self.cols),
                actual: format!("{}x{}", bias.rows, bias.cols),
            });
        }
        let mut data = self.data.clone();
        for r in 0..self.rows {
            let offset = r * self.cols;
            for c in 0..self.cols {
                data[offset + c] += bias.data[c];
            }
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn sum_rows(&self) -> Self {
        let mut sums = vec![0.0; self.cols];
        for r in 0..self.rows {
            let row = self.row(r);
            for c in 0..self.cols {
                sums[c] += row[c];
            }
        }
        Self {
            rows: 1,
            cols: self.cols,
            data: sums,
        }
    }

    pub fn transpose(&self) -> Self {
        let mut out = vec![0.0; self.data.len()];
        for r in 0..self.rows {
            let src_offset = r * self.cols;
            for c in 0..self.cols {
                out[c * self.rows + r] = self.data[src_offset + c];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data: out,
        }
    }

    // i-k-j loop order keeps the inner loop walking contiguous memory
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(NnError::ShapeMismatch {
                expected: format!("{}x* for rhs", self.cols),
                actual: format!("{}x{}", rhs.rows, rhs.cols),
            });
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let mut out = vec![0.0; m * n];

        for i in 0..m {
            let out_row = &mut out[i * n..(i + 1) * n];
            let lhs_row = &self.data[i * k..(i + 1) * k];
            for p in 0..k {
                let a = lhs_row[p];
                if a == 0.0 {
                    continue;
                }
                let rhs_row = &rhs.data[p * n..(p + 1) * n];
                for j in 0..n {
                    out_row[j] += a * rhs_row[j];
                }
            }
        }

        Ok(Self {
            rows: m,
            cols: n,
            data: out,
        })
    }

    pub fn map<F: FnMut(f64) -> f64>(&self, f: F) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().copied().map(f).collect(),
        }
    }

    pub fn zip_map<F: FnMut(f64, f64) -> f64>(&self, other: &Self, mut f: F) -> Result<Self> {
        if self.shape() != other.shape() {
            return Err(NnError::ShapeMismatch {
                expected: format!("{}x{}", self.rows, self.cols),
                actual: format!("{}x{}", other.rows, other.cols),
            });
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| f(a, b))
            .collect();
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub fn argmax_rows(&self) -> Vec<usize> {
        let mut result = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = self.row(r);
            let mut best_idx = 0;
            let mut best_val = f64::NEG_INFINITY;
            for (c, &val) in row.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_idx = c;
                }
            }
            result.push(best_idx);
        }
        result
    }

    pub fn max_abs_diff(&self, other: &Self) -> Result<f64> {
        if self.shape() != other.shape() {
            return Err(NnError::ShapeMismatch {
                expected: format!("{}x{}", self.rows, self.cols),
                actual: format!("{}x{}", other.rows, other.cols),
            });
        }
        Ok(self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max))
    }

    pub fn has_non_finite(&self) -> bool {
        self.data.iter().any(|v| !v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_exact_values() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), (2, 2));
        assert_eq!(c.as_slice(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_rejects_bad_shapes() {
        let a = Matrix::zeros(2, 3);
        let b = Matrix::zeros(2, 2);
        assert!(matches!(a.matmul(&b), Err(NnError::ShapeMismatch { .. })));
    }

    #[test]
    fn transpose_and_bias_and_sum() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = a.transpose();
        assert_eq!(t.shape(), (3, 2));
        assert_eq!(t.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        let bias = Matrix::from_vec(1, 3, vec![10.0, 20.0, 30.0]).unwrap();
        let added = a.add_row_bias(&bias).unwrap();
        assert_eq!(added.as_slice(), &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

        let summed = added.sum_rows();
        assert_eq!(summed.shape(), (1, 3));
        assert_eq!(summed.as_slice(), &[25.0, 47.0, 69.0]);
    }

    #[test]
    fn select_rows_and_argmax() {
        let m = Matrix::from_rows(&[
            vec![0.1, 0.9, 0.0],
            vec![0.8, 0.1, 0.1],
            vec![0.2, 0.3, 0.5],
        ])
        .unwrap();
        let sub = m.select_rows(&[2, 0]).unwrap();
        assert_eq!(sub.argmax_rows(), vec![2, 1]);
    }
}
