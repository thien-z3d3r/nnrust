use crate::activation::Activation;
use crate::error::{NnError, Result};
use crate::layer::{DenseLayer, DropoutLayer, Layer, ParamSlot};
use crate::loss::Loss;
use crate::matrix::Matrix;
use crate::optimizer::Optimizer;
use crate::rng::Rng;

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub shuffle: bool,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 100,
            batch_size: 32,
            shuffle: true,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub train_loss: f64,
    pub val_loss: Option<f64>,
    pub train_accuracy: Option<f64>,
    pub val_accuracy: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Sequential {
    layers: Vec<Layer>,
}

impl Sequential {
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    pub fn add_dense(
        &mut self,
        in_dim: usize,
        out_dim: usize,
        activation: Activation,
        rng: &mut Rng,
    ) -> Result<&mut Self> {
        let layer = DenseLayer::new(in_dim, out_dim, activation, rng)?;
        self.layers.push(Layer::Dense(Box::new(layer)));
        Ok(self)
    }

    pub fn add_dropout(&mut self, rate: f64, seed: u64) -> Result<&mut Self> {
        let layer = DropoutLayer::new(rate, seed)?;
        self.layers.push(Layer::Dropout(layer));
        Ok(self)
    }

    pub fn push_layer(&mut self, layer: Layer) -> &mut Self {
        self.layers.push(layer);
        self
    }

    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    pub fn layers_mut(&mut self) -> &mut [Layer] {
        &mut self.layers
    }

    pub fn param_count(&self) -> usize {
        self.layers.iter().map(Layer::param_count).sum()
    }

    pub fn forward(&mut self, input: &Matrix, training: bool) -> Result<Matrix> {
        if self.layers.is_empty() {
            return Err(NnError::NotInitialized("network has no layers".to_string()));
        }
        let mut current = input.clone();
        for layer in &mut self.layers {
            current = layer.forward(&current, training)?;
        }
        Ok(current)
    }

    pub fn backward(&mut self, grad_output: &Matrix) -> Result<Matrix> {
        if self.layers.is_empty() {
            return Err(NnError::NotInitialized("network has no layers".to_string()));
        }
        let mut grad = grad_output.clone();
        for layer in self.layers.iter_mut().rev() {
            grad = layer.backward(&grad)?;
        }
        Ok(grad)
    }

    // runs in eval mode so dropout stays off and nothing gets cached
    pub fn predict(&mut self, input: &Matrix) -> Result<Matrix> {
        self.forward(input, false)
    }

    pub fn evaluate(
        &mut self,
        x: &Matrix,
        y: &Matrix,
        loss_fn: Loss,
    ) -> Result<(f64, Option<f64>)> {
        let preds = self.predict(x)?;
        let (loss, _) = loss_fn.compute(&preds, y)?;
        let acc = compute_accuracy(&preds, y, loss_fn);
        Ok((loss, acc))
    }

    pub fn train_batch(
        &mut self,
        x_batch: &Matrix,
        y_batch: &Matrix,
        loss_fn: Loss,
        optimizer: &mut Optimizer,
    ) -> Result<f64> {
        for layer in &mut self.layers {
            layer.zero_grad();
        }
        let preds = self.forward(x_batch, true)?;
        let (loss, grad) = loss_fn.compute(&preds, y_batch)?;
        self.backward(&grad)?;

        let mut next_id = 0;
        let mut slots: Vec<ParamSlot<'_>> = Vec::with_capacity(self.layers.len() * 2);
        for layer in &mut self.layers {
            layer.collect_param_slots(&mut next_id, &mut slots);
        }
        optimizer.step(&mut slots);
        Ok(loss)
    }

    pub fn fit(
        &mut self,
        x: &Matrix,
        y: &Matrix,
        val: Option<(&Matrix, &Matrix)>,
        loss_fn: Loss,
        optimizer: &mut Optimizer,
        config: &TrainConfig,
    ) -> Result<Vec<EpochMetrics>> {
        if x.is_empty() || y.is_empty() {
            return Err(NnError::EmptyInput);
        }
        if x.rows() != y.rows() {
            return Err(NnError::ShapeMismatch {
                expected: format!("{} sample rows in targets", x.rows()),
                actual: format!("{} sample rows", y.rows()),
            });
        }
        if config.batch_size == 0 {
            return Err(NnError::InvalidArgument(
                "batch_size must be greater than zero".to_string(),
            ));
        }

        let n_samples = x.rows();
        let mut indices: Vec<usize> = (0..n_samples).collect();
        let mut rng = Rng::new(config.seed);
        let mut history = Vec::with_capacity(config.epochs);

        for epoch in 1..=config.epochs {
            if config.shuffle {
                rng.shuffle(&mut indices);
            }

            let mut loss_sum = 0.0;
            let mut seen = 0usize;

            for chunk in indices.chunks(config.batch_size) {
                let x_batch = x.select_rows(chunk)?;
                let y_batch = y.select_rows(chunk)?;
                let batch_loss = self.train_batch(&x_batch, &y_batch, loss_fn, optimizer)?;
                loss_sum += batch_loss * (chunk.len() as f64);
                seen += chunk.len();
            }

            let train_loss = loss_sum / (seen as f64);
            let train_accuracy = if matches!(
                loss_fn,
                Loss::BinaryCrossEntropy | Loss::SoftmaxCrossEntropy
            ) {
                let preds = self.predict(x)?;
                compute_accuracy(&preds, y, loss_fn)
            } else {
                None
            };

            let (val_loss, val_accuracy) = match val {
                Some((vx, vy)) => {
                    let (vl, va) = self.evaluate(vx, vy, loss_fn)?;
                    (Some(vl), va)
                }
                None => (None, None),
            };

            history.push(EpochMetrics {
                epoch,
                train_loss,
                val_loss,
                train_accuracy,
                val_accuracy,
            });
        }

        Ok(history)
    }

    // checks analytic gradients against central finite differences, needs active dropout turned off
    pub fn max_gradient_error(
        &mut self,
        x: &Matrix,
        y: &Matrix,
        loss_fn: Loss,
        eps: f64,
    ) -> Result<f64> {
        let preds = self.forward(x, true)?;
        let (_, grad_out) = loss_fn.compute(&preds, y)?;
        self.backward(&grad_out)?;

        // copy analytic gradients first since finite differences tweak weights in place
        let analytic_grads: Vec<Option<(Matrix, Matrix)>> = self
            .layers
            .iter()
            .map(|layer| match layer {
                Layer::Dense(d) => Some((d.grad_weights().clone(), d.grad_bias().clone())),
                Layer::Dropout(_) => None,
            })
            .collect();

        let mut max_err = 0.0_f64;

        for (layer_idx, maybe_grads) in analytic_grads.into_iter().enumerate() {
            let Some((gw, gb)) = maybe_grads else {
                continue;
            };

            let (w_len, b_len) = match &self.layers[layer_idx] {
                Layer::Dense(d) => (d.weights().as_slice().len(), d.bias().as_slice().len()),
                Layer::Dropout(_) => continue,
            };

            for i in 0..w_len {
                let orig = match &self.layers[layer_idx] {
                    Layer::Dense(d) => d.weights().as_slice()[i],
                    _ => unreachable!(),
                };

                if let Layer::Dense(d) = &mut self.layers[layer_idx] {
                    d.weights_mut().as_mut_slice()[i] = orig + eps;
                }
                let l_plus = loss_fn.compute(&self.forward(x, false)?, y)?.0;

                if let Layer::Dense(d) = &mut self.layers[layer_idx] {
                    d.weights_mut().as_mut_slice()[i] = orig - eps;
                }
                let l_minus = loss_fn.compute(&self.forward(x, false)?, y)?.0;

                if let Layer::Dense(d) = &mut self.layers[layer_idx] {
                    d.weights_mut().as_mut_slice()[i] = orig;
                }

                let numeric = (l_plus - l_minus) / (2.0 * eps);
                let analytic = gw.as_slice()[i];
                max_err = max_err.max((analytic - numeric).abs());
            }

            for i in 0..b_len {
                let orig = match &self.layers[layer_idx] {
                    Layer::Dense(d) => d.bias().as_slice()[i],
                    _ => unreachable!(),
                };

                if let Layer::Dense(d) = &mut self.layers[layer_idx] {
                    d.bias_mut().as_mut_slice()[i] = orig + eps;
                }
                let l_plus = loss_fn.compute(&self.forward(x, false)?, y)?.0;

                if let Layer::Dense(d) = &mut self.layers[layer_idx] {
                    d.bias_mut().as_mut_slice()[i] = orig - eps;
                }
                let l_minus = loss_fn.compute(&self.forward(x, false)?, y)?.0;

                if let Layer::Dense(d) = &mut self.layers[layer_idx] {
                    d.bias_mut().as_mut_slice()[i] = orig;
                }

                let numeric = (l_plus - l_minus) / (2.0 * eps);
                let analytic = gb.as_slice()[i];
                max_err = max_err.max((analytic - numeric).abs());
            }
        }

        Ok(max_err)
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

fn compute_accuracy(preds: &Matrix, targets: &Matrix, loss_fn: Loss) -> Option<f64> {
    match loss_fn {
        Loss::Mse => None,
        Loss::BinaryCrossEntropy => {
            let total = preds.as_slice().len() as f64;
            let correct = preds
                .as_slice()
                .iter()
                .zip(targets.as_slice().iter())
                .filter(|(&p, &t)| ((p >= 0.5) as u8) == ((t >= 0.5) as u8))
                .count() as f64;
            Some(correct / total)
        }
        Loss::SoftmaxCrossEntropy => {
            let pred_cls = preds.argmax_rows();
            let tgt_cls = targets.argmax_rows();
            let correct = pred_cls
                .iter()
                .zip(tgt_cls.iter())
                .filter(|(a, b)| a == b)
                .count() as f64;
            Some(correct / (preds.rows() as f64))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_network_gradients_match_finite_differences() {
        let mut rng = Rng::new(77);
        let mut net = Sequential::new();
        net.add_dense(3, 5, Activation::Tanh, &mut rng).unwrap();
        net.add_dense(5, 4, Activation::Sigmoid, &mut rng).unwrap();
        net.add_dense(4, 3, Activation::Linear, &mut rng).unwrap();

        let x = Matrix::from_vec(2, 3, vec![0.4, -0.8, 0.2, -0.5, 0.9, -0.3]).unwrap();
        let y = Matrix::from_vec(2, 3, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();

        let err = net
            .max_gradient_error(&x, &y, Loss::SoftmaxCrossEntropy, 1e-6)
            .unwrap();
        assert!(err < 1e-6, "multi-layer gradient error was {err}");
    }

    #[test]
    fn empty_network_returns_error() {
        let mut net = Sequential::new();
        let x = Matrix::ones(2, 2);
        assert!(matches!(net.predict(&x), Err(NnError::NotInitialized(_))));
    }
}
