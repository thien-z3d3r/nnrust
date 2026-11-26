use std::f64::consts::PI;

use crate::error::{NnError, Result};
use crate::matrix::Matrix;
use crate::rng::Rng;

pub fn xor() -> (Matrix, Matrix) {
    let x = Matrix::from_vec(4, 2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
        .expect("static xor inputs");
    let y = Matrix::from_vec(4, 1, vec![0.0, 1.0, 1.0, 0.0]).expect("static xor targets");
    (x, y)
}

pub fn spiral(points_per_class: usize, classes: usize, seed: u64) -> Result<(Matrix, Matrix)> {
    if points_per_class == 0 || classes < 2 {
        return Err(NnError::InvalidArgument(
            "spiral requires points_per_class > 0 and classes >= 2".to_string(),
        ));
    }

    let total = points_per_class * classes;
    let mut x_data = Vec::with_capacity(total * 2);
    let mut y_data = vec![0.0; total * classes];
    let mut rng = Rng::new(seed);

    let denom = (points_per_class.saturating_sub(1)).max(1) as f64;
    for cls in 0..classes {
        for i in 0..points_per_class {
            let r = (i as f64) / denom;
            let theta = (cls as f64) * 4.0 + r * 4.0 + rng.next_gaussian() * 0.15;
            x_data.push(r * theta.sin());
            x_data.push(r * theta.cos());

            let row_idx = cls * points_per_class + i;
            y_data[row_idx * classes + cls] = 1.0;
        }
    }

    let x = Matrix::from_vec(total, 2, x_data)?;
    let y = Matrix::from_vec(total, classes, y_data)?;
    Ok((x, y))
}

// samples sine across minus pi to pi with optional gaussian noise
pub fn sine_wave(n_samples: usize, noise_std: f64, seed: u64) -> Result<(Matrix, Matrix)> {
    if n_samples == 0 {
        return Err(NnError::InvalidArgument(
            "sine_wave requires n_samples > 0".to_string(),
        ));
    }
    if noise_std < 0.0 || !noise_std.is_finite() {
        return Err(NnError::InvalidArgument(
            "noise_std must be non-negative and finite".to_string(),
        ));
    }

    let mut rng = Rng::new(seed);
    let mut x_data = Vec::with_capacity(n_samples);
    let mut y_data = Vec::with_capacity(n_samples);

    let denom = (n_samples.saturating_sub(1)).max(1) as f64;
    for i in 0..n_samples {
        let x = -PI + 2.0 * PI * (i as f64) / denom;
        let noise = if noise_std > 0.0 {
            rng.next_gaussian() * noise_std
        } else {
            0.0
        };
        x_data.push(x);
        y_data.push(x.sin() + noise);
    }

    let x = Matrix::from_vec(n_samples, 1, x_data)?;
    let y = Matrix::from_vec(n_samples, 1, y_data)?;
    Ok((x, y))
}

pub fn train_val_split(
    x: &Matrix,
    y: &Matrix,
    val_fraction: f64,
    seed: u64,
) -> Result<((Matrix, Matrix), (Matrix, Matrix))> {
    if x.rows() != y.rows() {
        return Err(NnError::ShapeMismatch {
            expected: format!("{} rows", x.rows()),
            actual: format!("{} rows", y.rows()),
        });
    }
    if x.rows() < 2 {
        return Err(NnError::InvalidArgument(
            "need at least 2 samples to split".to_string(),
        ));
    }
    if !(0.0..1.0).contains(&val_fraction) || val_fraction <= 0.0 {
        return Err(NnError::InvalidArgument(format!(
            "val_fraction must be in (0.0, 1.0), got {val_fraction}"
        )));
    }

    let mut indices: Vec<usize> = (0..x.rows()).collect();
    let mut rng = Rng::new(seed);
    rng.shuffle(&mut indices);

    let val_count = ((x.rows() as f64) * val_fraction)
        .round()
        .clamp(1.0, (x.rows() - 1) as f64) as usize;
    let split = x.rows() - val_count;

    let train_idx = &indices[..split];
    let val_idx = &indices[split..];

    Ok((
        (x.select_rows(train_idx)?, y.select_rows(train_idx)?),
        (x.select_rows(val_idx)?, y.select_rows(val_idx)?),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spiral_shapes_and_one_hot_labels() {
        let (x, y) = spiral(40, 3, 12).unwrap();
        assert_eq!(x.shape(), (120, 2));
        assert_eq!(y.shape(), (120, 3));
        for r in 0..120 {
            let sum: f64 = y.row(r).iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn split_partitions_all_samples() {
        let (x, y) = sine_wave(100, 0.0, 7).unwrap();
        let ((tx, ty), (vx, vy)) = train_val_split(&x, &y, 0.2, 9).unwrap();
        assert_eq!(tx.rows(), 80);
        assert_eq!(ty.rows(), 80);
        assert_eq!(vx.rows(), 20);
        assert_eq!(vy.rows(), 20);
    }
}
