//! Batched RMSNorm — pure normalization (no residual, no inner layer).

use crate::cpu::ops::GroupRms;
use crate::cpu::optim::{AdamCfg, AdamState};
use crate::tensor::Tensor;

/// Matches the old `EPS` so the two systems normalize identically.
const EPS: f32 = 1e-6;

pub struct RmsNorm {
    pub gamma: Tensor,  // [F]
    pub dgamma: Tensor, // [F]

    /// Per-row `1/rms`, saved from forward for the backward pass. Length `B`.
    inv_rms: Vec<f32>,
    /// Normalized activations `x̂` `[B, F]`, saved for backward.
    x_hat: Tensor,
    size: usize,
    opt: AdamState,
}

impl RmsNorm {
    pub fn new(size: usize) -> Self {
        Self {
            gamma: Tensor::new(&[size], vec![1.0; size]),
            dgamma: Tensor::zeros(&[size]),
            inv_rms: Vec::new(),
            x_hat: Tensor::zeros(&[0, size]),
            size,
            opt: AdamState::new(),
        }
    }

    /// AdamW step (norm scale is never decayed). Clears the grad.
    pub fn step(&mut self, cfg: &AdamCfg) {
        self.opt
            .step(&mut self.gamma.data, &self.dgamma.data, cfg, false);
        self.zero_grad();
    }

    /// `y = γ ⊙ (x / rms(x))`, row-wise. `x` is `[B, F]`, result `[B, F]`.
    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        assert_eq!(x.cols(), self.size, "RmsNorm::forward — width mismatch");
        // Plain RMSNorm is the single-group case (group == full width).
        let fwd = GroupRms {
            gamma: &self.gamma,
            group: self.size,
        }
        .forward(x, EPS);
        self.x_hat = fwd.x_hat;
        self.inv_rms = fwd.inv_rms;
        fwd.out
    }

    /// Given `dY` `[B, F]`, accumulate `dγ` and return `dX` `[B, F]`.
    pub fn backward(&mut self, dy: &Tensor) -> Tensor {
        assert_eq!(dy.cols(), self.size, "RmsNorm::backward — width mismatch");
        GroupRms {
            gamma: &self.gamma,
            group: self.size,
        }
        .backward(dy, &self.x_hat, &self.inv_rms, &mut self.dgamma)
    }

    pub fn grads_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.dgamma]
    }

    pub fn zero_grad(&mut self) {
        self.dgamma.zero_();
    }
}

#[cfg(test)]
#[path = "../tests/cpu/rms_norm.rs"]
mod tests;
