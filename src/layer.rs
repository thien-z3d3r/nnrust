use crate::activation::Activation;
use crate::error::{NnError, Result};
use crate::matrix::Matrix;
use crate::rng::Rng;

pub struct ParamSlot<'a> {
    pub id: usize,
    pub values: &'a mut [f64],
    pub grads: &'a [f64],
    pub decay: bool,
}

#[derive(Debug, Clone)]
pub struct DenseLayer {
    in_dim: usize,
    out_dim: usize,
    activation: Activation,
    weights: Matrix,
    bias: Matrix,
    grad_weights: Matrix,
    grad_bias: Matrix,
    last_input: Option<Matrix>,
    last_pre_act: Option<Matrix>,
    last_output: Option<Matrix>,
}

impl DenseLayer {
    // he init for rectified linear activations, xavier init for everything else
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        activation: Activation,
        rng: &mut Rng,
    ) -> Result<Self> {
        if in_dim == 0 || out_dim == 0 {
            return Err(NnError::InvalidArgument(
                "dense layer dimensions must be greater than zero".to_string(),
            ));
        }

        let std_dev = match activation {
            Activation::ReLU | Activation::LeakyReLU(_) => (2.0 / in_dim as f64).sqrt(),
            Activation::Linear | Activation::Sigmoid | Activation::Tanh | Activation::Softmax => {
                (2.0 / (in_dim + out_dim) as f64).sqrt()
            }
        };

        let weights = Matrix::from_fn(in_dim, out_dim, |_, _| rng.next_gaussian() * std_dev);
        let bias = Matrix::zeros(1, out_dim);

        Ok(Self {
            in_dim,
            out_dim,
            activation,
            weights,
            bias,
            grad_weights: Matrix::zeros(in_dim, out_dim),
            grad_bias: Matrix::zeros(1, out_dim),
            last_input: None,
            last_pre_act: None,
            last_output: None,
        })
    }

    pub fn from_params(weights: Matrix, bias: Matrix, activation: Activation) -> Result<Self> {
        if weights.rows() == 0 || weights.cols() == 0 {
            return Err(NnError::InvalidArgument(
                "dense weights cannot be empty".to_string(),
            ));
        }
        if bias.rows() != 1 || bias.cols() != weights.cols() {
            return Err(NnError::ShapeMismatch {
                expected: format!("1x{}", weights.cols()),
                actual: format!("{}x{}", bias.rows(), bias.cols()),
            });
        }
        let in_dim = weights.rows();
        let out_dim = weights.cols();
        Ok(Self {
            in_dim,
            out_dim,
            activation,
            weights,
            bias,
            grad_weights: Matrix::zeros(in_dim, out_dim),
            grad_bias: Matrix::zeros(1, out_dim),
            last_input: None,
            last_pre_act: None,
            last_output: None,
        })
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub fn activation(&self) -> Activation {
        self.activation
    }

    pub fn weights(&self) -> &Matrix {
        &self.weights
    }

    pub fn bias(&self) -> &Matrix {
        &self.bias
    }

    pub fn weights_mut(&mut self) -> &mut Matrix {
        &mut self.weights
    }

    pub fn bias_mut(&mut self) -> &mut Matrix {
        &mut self.bias
    }

    pub fn grad_weights(&self) -> &Matrix {
        &self.grad_weights
    }

    pub fn grad_bias(&self) -> &Matrix {
        &self.grad_bias
    }

    pub fn param_count(&self) -> usize {
        self.in_dim * self.out_dim + self.out_dim
    }

    pub fn forward(&mut self, input: &Matrix, training: bool) -> Result<Matrix> {
        if input.is_empty() {
            return Err(NnError::EmptyInput);
        }
        if input.cols() != self.in_dim {
            return Err(NnError::ShapeMismatch {
                expected: format!("*x{}", self.in_dim),
                actual: format!("{}x{}", input.rows(), input.cols()),
            });
        }

        let z = input.matmul(&self.weights)?.add_row_bias(&self.bias)?;
        let out = self.activation.forward(&z);

        if training {
            self.last_input = Some(input.clone());
            self.last_pre_act = Some(z);
            self.last_output = Some(out.clone());
        } else {
            self.last_input = None;
            self.last_pre_act = None;
            self.last_output = None;
        }
        Ok(out)
    }

    pub fn backward(&mut self, grad_output: &Matrix) -> Result<Matrix> {
        let input = self.last_input.as_ref().ok_or_else(|| {
            NnError::NotInitialized("dense backward called before forward".into())
        })?;
        let pre_act = self.last_pre_act.as_ref().ok_or_else(|| {
            NnError::NotInitialized("dense backward missing cached pre-activation".into())
        })?;
        let output = self.last_output.as_ref().ok_or_else(|| {
            NnError::NotInitialized("dense backward missing cached output".into())
        })?;

        let dz = self.activation.backward(pre_act, output, grad_output)?;
        self.grad_weights = input.transpose().matmul(&dz)?;
        self.grad_bias = dz.sum_rows();
        dz.matmul(&self.weights.transpose())
    }

    pub fn zero_grad(&mut self) {
        self.grad_weights.as_mut_slice().fill(0.0);
        self.grad_bias.as_mut_slice().fill(0.0);
    }
}

// inverted dropout scales kept activations during training so eval stays a plain pass-through
#[derive(Debug, Clone)]
pub struct DropoutLayer {
    rate: f64,
    rng: Rng,
    mask: Option<Matrix>,
}

impl DropoutLayer {
    pub fn new(rate: f64, seed: u64) -> Result<Self> {
        if !(0.0..1.0).contains(&rate) || !rate.is_finite() {
            return Err(NnError::InvalidArgument(format!(
                "dropout rate must be in [0.0, 1.0), got {rate}"
            )));
        }
        Ok(Self {
            rate,
            rng: Rng::new(seed),
            mask: None,
        })
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    pub fn forward(&mut self, input: &Matrix, training: bool) -> Result<Matrix> {
        if input.is_empty() {
            return Err(NnError::EmptyInput);
        }
        if !training || self.rate == 0.0 {
            self.mask = None;
            return Ok(input.clone());
        }

        let keep_prob = 1.0 - self.rate;
        let scale = 1.0 / keep_prob;
        let mask = Matrix::from_fn(input.rows(), input.cols(), |_, _| {
            if self.rng.next_f64() < keep_prob {
                scale
            } else {
                0.0
            }
        });
        let out = input.mul_elem(&mask)?;
        self.mask = Some(mask);
        Ok(out)
    }

    pub fn backward(&mut self, grad_output: &Matrix) -> Result<Matrix> {
        match &self.mask {
            Some(mask) => grad_output.mul_elem(mask),
            None => Ok(grad_output.clone()),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Layer {
    Dense(Box<DenseLayer>),
    Dropout(DropoutLayer),
}

impl Layer {
    pub fn forward(&mut self, input: &Matrix, training: bool) -> Result<Matrix> {
        match self {
            Layer::Dense(dense) => dense.forward(input, training),
            Layer::Dropout(drop) => drop.forward(input, training),
        }
    }

    pub fn backward(&mut self, grad_output: &Matrix) -> Result<Matrix> {
        match self {
            Layer::Dense(dense) => dense.backward(grad_output),
            Layer::Dropout(drop) => drop.backward(grad_output),
        }
    }

    pub fn zero_grad(&mut self) {
        if let Layer::Dense(dense) = self {
            dense.zero_grad();
        }
    }

    pub fn param_count(&self) -> usize {
        match self {
            Layer::Dense(dense) => dense.param_count(),
            Layer::Dropout(_) => 0,
        }
    }

    pub fn collect_param_slots<'a>(
        &'a mut self,
        next_id: &mut usize,
        out: &mut Vec<ParamSlot<'a>>,
    ) {
        if let Layer::Dense(dense) = self {
            let w_id = *next_id;
            *next_id += 1;
            let b_id = *next_id;
            *next_id += 1;

            out.push(ParamSlot {
                id: w_id,
                values: dense.weights.as_mut_slice(),
                grads: dense.grad_weights.as_slice(),
                decay: true,
            });
            out.push(ParamSlot {
                id: b_id,
                values: dense.bias.as_mut_slice(),
                grads: dense.grad_bias.as_slice(),
                decay: false,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loss::Loss;

    #[test]
    fn dense_backward_matches_numerical_gradients() {
        let mut rng = Rng::new(101);
        let mut layer = DenseLayer::new(3, 4, Activation::Tanh, &mut rng).unwrap();
        let x = Matrix::from_vec(2, 3, vec![0.5, -0.4, 0.9, -0.2, 0.7, -0.6]).unwrap();
        let target =
            Matrix::from_vec(2, 4, vec![0.1, -0.3, 0.4, 0.2, -0.5, 0.6, -0.1, 0.3]).unwrap();

        let y = layer.forward(&x, true).unwrap();
        let (_, d_out) = Loss::Mse.compute(&y, &target).unwrap();
        let dx = layer.backward(&d_out).unwrap();
        let dw = layer.grad_weights().clone();
        let db = layer.grad_bias().clone();

        let eps = 1e-6;
        for r in 0..3 {
            for c in 0..4 {
                let orig = layer.weights().get(r, c);
                layer.weights_mut().set(r, c, orig + eps);
                let l_plus = Loss::Mse
                    .compute(&layer.forward(&x, false).unwrap(), &target)
                    .unwrap()
                    .0;
                layer.weights_mut().set(r, c, orig - eps);
                let l_minus = Loss::Mse
                    .compute(&layer.forward(&x, false).unwrap(), &target)
                    .unwrap()
                    .0;
                layer.weights_mut().set(r, c, orig);

                let num = (l_plus - l_minus) / (2.0 * eps);
                assert!((dw.get(r, c) - num).abs() < 1e-6);
            }
        }

        for c in 0..4 {
            let orig = layer.bias().get(0, c);
            layer.bias_mut().set(0, c, orig + eps);
            let l_plus = Loss::Mse
                .compute(&layer.forward(&x, false).unwrap(), &target)
                .unwrap()
                .0;
            layer.bias_mut().set(0, c, orig - eps);
            let l_minus = Loss::Mse
                .compute(&layer.forward(&x, false).unwrap(), &target)
                .unwrap()
                .0;
            layer.bias_mut().set(0, c, orig);

            let num = (l_plus - l_minus) / (2.0 * eps);
            assert!((db.get(0, c) - num).abs() < 1e-6);
        }

        for r in 0..2 {
            for c in 0..3 {
                let mut x_plus = x.clone();
                x_plus.set(r, c, x.get(r, c) + eps);
                let mut x_minus = x.clone();
                x_minus.set(r, c, x.get(r, c) - eps);

                let l_plus = Loss::Mse
                    .compute(&layer.forward(&x_plus, false).unwrap(), &target)
                    .unwrap()
                    .0;
                let l_minus = Loss::Mse
                    .compute(&layer.forward(&x_minus, false).unwrap(), &target)
                    .unwrap()
                    .0;
                let num = (l_plus - l_minus) / (2.0 * eps);
                assert!((dx.get(r, c) - num).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn dropout_scales_in_train_and_is_identity_in_eval() {
        let mut drop = DropoutLayer::new(0.5, 42).unwrap();
        let x = Matrix::ones(100, 100);
        let y_train = drop.forward(&x, true).unwrap();
        let mean: f64 = y_train.as_slice().iter().sum::<f64>() / (y_train.as_slice().len() as f64);
        assert!(
            (mean - 1.0).abs() < 0.08,
            "inverted dropout mean was {mean}"
        );
        assert!(y_train.as_slice().contains(&0.0));
        assert!(y_train.as_slice().contains(&2.0));

        let y_eval = drop.forward(&x, false).unwrap();
        assert_eq!(y_eval, x);
    }

    #[test]
    fn dropout_rejects_invalid_rates() {
        assert!(DropoutLayer::new(-0.1, 1).is_err());
        assert!(DropoutLayer::new(1.0, 1).is_err());
        assert!(DropoutLayer::new(f64::NAN, 1).is_err());
    }
}
