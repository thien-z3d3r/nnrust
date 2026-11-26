use crate::error::{NnError, Result};
use crate::matrix::Matrix;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    Linear,
    ReLU,
    LeakyReLU(f64),
    Sigmoid,
    Tanh,
    Softmax,
}

impl Activation {
    pub fn forward(&self, z: &Matrix) -> Matrix {
        match *self {
            Activation::Linear => z.clone(),
            Activation::ReLU => z.map(|v| v.max(0.0)),
            Activation::LeakyReLU(alpha) => z.map(|v| if v > 0.0 { v } else { alpha * v }),
            Activation::Sigmoid => z.map(stable_sigmoid),
            Activation::Tanh => z.map(f64::tanh),
            Activation::Softmax => softmax_rows(z),
        }
    }

    // computes gradient with respect to pre-activation from cached pre-activation, output, and upstream gradient
    pub fn backward(&self, z: &Matrix, output: &Matrix, grad_output: &Matrix) -> Result<Matrix> {
        if z.shape() != output.shape() || z.shape() != grad_output.shape() {
            return Err(NnError::ShapeMismatch {
                expected: format!("{}x{}", z.rows(), z.cols()),
                actual: format!(
                    "output {}x{}, grad {}x{}",
                    output.rows(),
                    output.cols(),
                    grad_output.rows(),
                    grad_output.cols()
                ),
            });
        }

        match *self {
            Activation::Linear => Ok(grad_output.clone()),
            Activation::ReLU => z.zip_map(grad_output, |zv, g| if zv > 0.0 { g } else { 0.0 }),
            Activation::LeakyReLU(alpha) => {
                z.zip_map(grad_output, |zv, g| if zv > 0.0 { g } else { alpha * g })
            }
            Activation::Sigmoid => output.zip_map(grad_output, |y, g| g * y * (1.0 - y)),
            Activation::Tanh => output.zip_map(grad_output, |y, g| g * (1.0 - y * y)),
            Activation::Softmax => softmax_backward(output, grad_output),
        }
    }

    // maps each activation variant to a wire tag and optional parameter for saving
    pub fn to_wire(&self) -> (u8, f64) {
        match *self {
            Activation::Linear => (0, 0.0),
            Activation::ReLU => (1, 0.0),
            Activation::LeakyReLU(alpha) => (2, alpha),
            Activation::Sigmoid => (3, 0.0),
            Activation::Tanh => (4, 0.0),
            Activation::Softmax => (5, 0.0),
        }
    }

    pub fn from_wire(code: u8, param: f64) -> Result<Self> {
        match code {
            0 => Ok(Activation::Linear),
            1 => Ok(Activation::ReLU),
            2 => Ok(Activation::LeakyReLU(param)),
            3 => Ok(Activation::Sigmoid),
            4 => Ok(Activation::Tanh),
            5 => Ok(Activation::Softmax),
            other => Err(NnError::Serialization(format!(
                "unknown activation wire code: {other}"
            ))),
        }
    }
}

#[inline]
fn stable_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// subtracts each row max before exponentiating to prevent overflow
pub fn softmax_rows(z: &Matrix) -> Matrix {
    let mut out = vec![0.0; z.rows() * z.cols()];
    for r in 0..z.rows() {
        let row = z.row(r);
        let max_val = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        let dst = &mut out[r * z.cols()..(r + 1) * z.cols()];
        for (c, &val) in row.iter().enumerate() {
            let e = (val - max_val).exp();
            dst[c] = e;
            sum += e;
        }
        for v in dst.iter_mut() {
            *v /= sum;
        }
    }
    Matrix::from_vec(z.rows(), z.cols(), out).expect("dimensions match input matrix")
}

fn softmax_backward(output: &Matrix, grad_output: &Matrix) -> Result<Matrix> {
    let mut out = vec![0.0; output.rows() * output.cols()];
    for r in 0..output.rows() {
        let y_row = output.row(r);
        let g_row = grad_output.row(r);
        let dot: f64 = y_row.iter().zip(g_row.iter()).map(|(y, g)| y * g).sum();
        let dst = &mut out[r * output.cols()..(r + 1) * output.cols()];
        for c in 0..output.cols() {
            dst[c] = y_row[c] * (g_row[c] - dot);
        }
    }
    Matrix::from_vec(output.rows(), output.cols(), out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numerical_check(act: Activation) {
        let z = Matrix::from_vec(2, 3, vec![-0.7, 0.25, 1.3, 0.8, -1.2, 0.4]).unwrap();
        let weights = Matrix::from_vec(2, 3, vec![0.5, -0.3, 0.9, -0.4, 0.2, 0.7]).unwrap();

        let y = act.forward(&z);
        let analytic = act.backward(&z, &y, &weights).unwrap();

        let eps = 1e-6;
        for r in 0..z.rows() {
            for c in 0..z.cols() {
                let mut z_plus = z.clone();
                z_plus.set(r, c, z.get(r, c) + eps);
                let mut z_minus = z.clone();
                z_minus.set(r, c, z.get(r, c) - eps);

                let y_plus = act.forward(&z_plus);
                let y_minus = act.forward(&z_minus);

                let loss_plus: f64 = y_plus
                    .as_slice()
                    .iter()
                    .zip(weights.as_slice())
                    .map(|(a, b)| a * b)
                    .sum();
                let loss_minus: f64 = y_minus
                    .as_slice()
                    .iter()
                    .zip(weights.as_slice())
                    .map(|(a, b)| a * b)
                    .sum();

                let numeric = (loss_plus - loss_minus) / (2.0 * eps);
                let diff = (analytic.get(r, c) - numeric).abs();
                assert!(
                    diff < 1e-6,
                    "{act:?} mismatch at ({r},{c}): analytic={}, numeric={numeric}",
                    analytic.get(r, c)
                );
            }
        }
    }

    #[test]
    fn all_activations_match_finite_differences() {
        for act in [
            Activation::Linear,
            Activation::ReLU,
            Activation::LeakyReLU(0.05),
            Activation::Sigmoid,
            Activation::Tanh,
            Activation::Softmax,
        ] {
            numerical_check(act);
        }
    }

    #[test]
    fn softmax_rows_sum_to_one_for_large_inputs() {
        let z =
            Matrix::from_vec(2, 3, vec![1000.0, 1001.0, 999.0, -500.0, -501.0, -499.0]).unwrap();
        let p = Activation::Softmax.forward(&z);
        assert!(!p.has_non_finite());
        for r in 0..2 {
            let sum: f64 = p.row(r).iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }
}
