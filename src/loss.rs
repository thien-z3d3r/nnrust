use crate::error::{NnError, Result};
use crate::matrix::Matrix;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    Mse,
    // expects probabilities in (0, 1), clamps edges to avoid log of zero
    BinaryCrossEntropy,
    // expects raw logits and fuses log-sum-exp for numerical stability
    SoftmaxCrossEntropy,
}

impl Loss {
    // returns the scalar loss along with its gradient with respect to predictions
    pub fn compute(&self, predictions: &Matrix, targets: &Matrix) -> Result<(f64, Matrix)> {
        if predictions.is_empty() || targets.is_empty() {
            return Err(NnError::EmptyInput);
        }
        if predictions.shape() != targets.shape() {
            return Err(NnError::ShapeMismatch {
                expected: format!("{}x{}", targets.rows(), targets.cols()),
                actual: format!("{}x{}", predictions.rows(), predictions.cols()),
            });
        }

        match self {
            Loss::Mse => mse(predictions, targets),
            Loss::BinaryCrossEntropy => binary_cross_entropy(predictions, targets),
            Loss::SoftmaxCrossEntropy => softmax_cross_entropy(predictions, targets),
        }
    }
}

fn mse(pred: &Matrix, target: &Matrix) -> Result<(f64, Matrix)> {
    let n = pred.as_slice().len() as f64;
    let mut sum_sq = 0.0;
    let mut grad = Vec::with_capacity(pred.as_slice().len());

    for (&p, &t) in pred.as_slice().iter().zip(target.as_slice().iter()) {
        let diff = p - t;
        sum_sq += diff * diff;
        grad.push(2.0 * diff / n);
    }

    Ok((
        sum_sq / n,
        Matrix::from_vec(pred.rows(), pred.cols(), grad)?,
    ))
}

fn binary_cross_entropy(pred: &Matrix, target: &Matrix) -> Result<(f64, Matrix)> {
    const EPS: f64 = 1e-12;
    let n = pred.as_slice().len() as f64;
    let mut total = 0.0;
    let mut grad = Vec::with_capacity(pred.as_slice().len());

    for (&p_raw, &y) in pred.as_slice().iter().zip(target.as_slice().iter()) {
        let p = p_raw.clamp(EPS, 1.0 - EPS);
        total += -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
        grad.push((-(y / p) + (1.0 - y) / (1.0 - p)) / n);
    }

    Ok((total / n, Matrix::from_vec(pred.rows(), pred.cols(), grad)?))
}

fn softmax_cross_entropy(logits: &Matrix, targets: &Matrix) -> Result<(f64, Matrix)> {
    let batch = logits.rows() as f64;
    let cols = logits.cols();
    let mut total_loss = 0.0;
    let mut grad = vec![0.0; logits.rows() * cols];

    for r in 0..logits.rows() {
        let row = logits.row(r);
        let tgt = targets.row(r);
        let max_val = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let mut exp_sum = 0.0;
        let dst = &mut grad[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let e = (row[c] - max_val).exp();
            dst[c] = e;
            exp_sum += e;
        }
        let log_sum_exp = max_val + exp_sum.ln();
        let target_sum: f64 = tgt.iter().sum();

        for c in 0..cols {
            let prob = dst[c] / exp_sum;
            let log_prob = row[c] - log_sum_exp;
            total_loss += -tgt[c] * log_prob;
            dst[c] = (prob * target_sum - tgt[c]) / batch;
        }
    }

    Ok((
        total_loss / batch,
        Matrix::from_vec(logits.rows(), cols, grad)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_loss_grad(loss_fn: Loss, pred: &Matrix, target: &Matrix) {
        let (_, analytic) = loss_fn.compute(pred, target).unwrap();
        let eps = 1e-6;
        for r in 0..pred.rows() {
            for c in 0..pred.cols() {
                let mut p_plus = pred.clone();
                p_plus.set(r, c, pred.get(r, c) + eps);
                let mut p_minus = pred.clone();
                p_minus.set(r, c, pred.get(r, c) - eps);

                let (l_plus, _) = loss_fn.compute(&p_plus, target).unwrap();
                let (l_minus, _) = loss_fn.compute(&p_minus, target).unwrap();
                let numeric = (l_plus - l_minus) / (2.0 * eps);
                let diff = (analytic.get(r, c) - numeric).abs();
                assert!(
                    diff < 1e-6,
                    "{loss_fn:?} gradient mismatch at ({r},{c}): analytic={}, numeric={numeric}",
                    analytic.get(r, c)
                );
            }
        }
    }

    #[test]
    fn mse_gradient_matches_finite_difference() {
        let pred = Matrix::from_vec(2, 2, vec![0.4, -1.2, 2.5, 0.1]).unwrap();
        let target = Matrix::from_vec(2, 2, vec![0.0, -1.0, 2.0, 0.5]).unwrap();
        check_loss_grad(Loss::Mse, &pred, &target);
    }

    #[test]
    fn bce_gradient_matches_finite_difference() {
        let pred = Matrix::from_vec(3, 1, vec![0.15, 0.72, 0.51]).unwrap();
        let target = Matrix::from_vec(3, 1, vec![0.0, 1.0, 1.0]).unwrap();
        check_loss_grad(Loss::BinaryCrossEntropy, &pred, &target);
    }

    #[test]
    fn softmax_ce_gradient_matches_finite_difference() {
        let logits = Matrix::from_vec(2, 3, vec![1.2, -0.5, 0.3, -1.0, 2.1, 0.4]).unwrap();
        let targets = Matrix::from_vec(2, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        check_loss_grad(Loss::SoftmaxCrossEntropy, &logits, &targets);
    }

    #[test]
    fn loss_rejects_shape_mismatch() {
        let a = Matrix::zeros(2, 2);
        let b = Matrix::zeros(2, 3);
        assert!(matches!(
            Loss::Mse.compute(&a, &b),
            Err(NnError::ShapeMismatch { .. })
        ));
    }
}
