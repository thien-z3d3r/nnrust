use std::collections::HashMap;

use crate::error::{NnError, Result};
use crate::layer::ParamSlot;

#[derive(Debug, Clone)]
pub enum Optimizer {
    Sgd(Sgd),
    Adam(Adam),
}

impl Optimizer {
    pub fn sgd(lr: f64, momentum: f64, weight_decay: f64) -> Result<Self> {
        Ok(Optimizer::Sgd(Sgd::new(lr, momentum, weight_decay)?))
    }

    pub fn adam(lr: f64) -> Result<Self> {
        Ok(Optimizer::Adam(Adam::new(lr, 0.9, 0.999, 1e-8, 0.0)?))
    }

    pub fn adamw(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> Result<Self> {
        Ok(Optimizer::Adam(Adam::new(
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        )?))
    }

    pub fn step(&mut self, slots: &mut [ParamSlot<'_>]) {
        match self {
            Optimizer::Sgd(opt) => opt.step(slots),
            Optimizer::Adam(opt) => opt.step(slots),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Sgd {
    lr: f64,
    momentum: f64,
    weight_decay: f64,
    velocities: HashMap<usize, Vec<f64>>,
}

impl Sgd {
    pub fn new(lr: f64, momentum: f64, weight_decay: f64) -> Result<Self> {
        if !(lr > 0.0 && lr.is_finite()) {
            return Err(NnError::InvalidArgument(format!(
                "learning rate must be positive and finite, got {lr}"
            )));
        }
        if !(0.0..1.0).contains(&momentum) || !momentum.is_finite() {
            return Err(NnError::InvalidArgument(format!(
                "momentum must be in [0.0, 1.0), got {momentum}"
            )));
        }
        if weight_decay < 0.0 || !weight_decay.is_finite() {
            return Err(NnError::InvalidArgument(format!(
                "weight_decay must be non-negative and finite, got {weight_decay}"
            )));
        }
        Ok(Self {
            lr,
            momentum,
            weight_decay,
            velocities: HashMap::new(),
        })
    }

    pub fn step(&mut self, slots: &mut [ParamSlot<'_>]) {
        for slot in slots.iter_mut() {
            let vel = self
                .velocities
                .entry(slot.id)
                .or_insert_with(|| vec![0.0; slot.values.len()]);
            if vel.len() != slot.values.len() {
                *vel = vec![0.0; slot.values.len()];
            }

            for ((w, &g), v) in slot
                .values
                .iter_mut()
                .zip(slot.grads.iter())
                .zip(vel.iter_mut())
            {
                let grad = if slot.decay && self.weight_decay > 0.0 {
                    g + self.weight_decay * *w
                } else {
                    g
                };
                *v = self.momentum * *v + grad;
                *w -= self.lr * *v;
            }
        }
    }
}

// bias-corrected adam step with weight decay applied only to weights, not biases
#[derive(Debug, Clone)]
pub struct Adam {
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    timestep: u64,
    m: HashMap<usize, Vec<f64>>,
    v: HashMap<usize, Vec<f64>>,
}

impl Adam {
    pub fn new(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> Result<Self> {
        if !(lr > 0.0 && lr.is_finite()) {
            return Err(NnError::InvalidArgument(format!(
                "learning rate must be positive and finite, got {lr}"
            )));
        }
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err(NnError::InvalidArgument(format!(
                "beta1 ({beta1}) and beta2 ({beta2}) must be in [0.0, 1.0)"
            )));
        }
        if !(eps > 0.0 && eps.is_finite()) {
            return Err(NnError::InvalidArgument(format!(
                "eps must be positive and finite, got {eps}"
            )));
        }
        if weight_decay < 0.0 || !weight_decay.is_finite() {
            return Err(NnError::InvalidArgument(format!(
                "weight_decay must be non-negative and finite, got {weight_decay}"
            )));
        }
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            timestep: 0,
            m: HashMap::new(),
            v: HashMap::new(),
        })
    }

    pub fn step(&mut self, slots: &mut [ParamSlot<'_>]) {
        self.timestep += 1;
        let t = self.timestep as i32;
        let bias_corr1 = 1.0 - self.beta1.powi(t);
        let bias_corr2 = 1.0 - self.beta2.powi(t);

        for slot in slots.iter_mut() {
            let m_buf = self
                .m
                .entry(slot.id)
                .or_insert_with(|| vec![0.0; slot.values.len()]);
            let v_buf = self
                .v
                .entry(slot.id)
                .or_insert_with(|| vec![0.0; slot.values.len()]);
            if m_buf.len() != slot.values.len() {
                *m_buf = vec![0.0; slot.values.len()];
                *v_buf = vec![0.0; slot.values.len()];
            }

            for (((w, &g), m), v) in slot
                .values
                .iter_mut()
                .zip(slot.grads.iter())
                .zip(m_buf.iter_mut())
                .zip(v_buf.iter_mut())
            {
                if slot.decay && self.weight_decay > 0.0 {
                    *w *= 1.0 - self.lr * self.weight_decay;
                }
                *m = self.beta1 * *m + (1.0 - self.beta1) * g;
                *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;

                let m_hat = *m / bias_corr1;
                let v_hat = *v / bias_corr2;
                *w -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgd_minimizes_quadratic() {
        let mut opt = Optimizer::sgd(0.1, 0.5, 0.0).unwrap();
        let mut x = [5.0, -3.0];
        for _ in 0..80 {
            let grads = [2.0 * (x[0] - 1.0), 2.0 * (x[1] + 2.0)];
            let mut slots = [ParamSlot {
                id: 0,
                values: &mut x,
                grads: &grads,
                decay: true,
            }];
            opt.step(&mut slots);
        }
        assert!((x[0] - 1.0).abs() < 1e-4, "x[0]={}", x[0]);
        assert!((x[1] + 2.0).abs() < 1e-4, "x[1]={}", x[1]);
    }

    #[test]
    fn adam_minimizes_quadratic() {
        let mut opt = Optimizer::adam(0.1).unwrap();
        let mut x = [4.0, -6.0];
        for _ in 0..250 {
            let grads = [2.0 * (x[0] + 1.5), 2.0 * (x[1] - 2.5)];
            let mut slots = [ParamSlot {
                id: 0,
                values: &mut x,
                grads: &grads,
                decay: true,
            }];
            opt.step(&mut slots);
        }
        assert!((x[0] + 1.5).abs() < 1e-3, "x[0]={}", x[0]);
        assert!((x[1] - 2.5).abs() < 1e-3, "x[1]={}", x[1]);
    }

    #[test]
    fn adamw_decays_weights_only() {
        let mut opt = Optimizer::adamw(0.1, 0.9, 0.999, 1e-8, 0.5).unwrap();
        let mut weights = [2.0];
        let mut bias = [2.0];
        let zero_grad = [0.0];
        let mut slots = [
            ParamSlot {
                id: 0,
                values: &mut weights,
                grads: &zero_grad,
                decay: true,
            },
            ParamSlot {
                id: 1,
                values: &mut bias,
                grads: &zero_grad,
                decay: false,
            },
        ];
        opt.step(&mut slots);
        assert!((weights[0] - 1.9).abs() < 1e-12);
        assert!((bias[0] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn invalid_hyperparams_rejected() {
        assert!(Optimizer::sgd(0.0, 0.9, 0.0).is_err());
        assert!(Optimizer::sgd(0.1, 1.0, 0.0).is_err());
        assert!(Optimizer::adam(-0.01).is_err());
    }
}
