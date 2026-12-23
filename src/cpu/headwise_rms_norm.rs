//! Batched head-wise RMSNorm: RMS normalization applied independently to each
//! head-slice of a `[B, d]` row.

use crate::cpu::ops::GroupRms;
use crate::tensor::Tensor;

const EPS: f32 = 1e-6;

pub struct HeadwiseRmsNorm {
    pub gamma: Tensor,  // [d]
    pub dgamma: Tensor, // [d]
    num_heads: usize,
    dhv: usize,

    /// Per-(row, head) `1/rms`, `[B, H]`, saved for backward.
    inv_rms: Vec<f32>,
    /// Normalized `x̂` `[B, d]`, saved for backward.
    x_hat: Tensor,
}

impl HeadwiseRmsNorm {
    pub fn new(d: usize, num_heads: usize) -> Self {
        assert_eq!(
            d % num_heads,
            0,
            "HeadwiseRmsNorm: d must be divisible by heads"
        );
        Self {
            gamma: Tensor::new(&[d], vec![1.0; d]),
            dgamma: Tensor::zeros(&[d]),
            num_heads,
            dhv: d / num_heads,
            inv_rms: Vec::new(),
            x_hat: Tensor::zeros(&[0, d]),
        }
    }

    #[inline]
    fn d(&self) -> usize {
        self.num_heads * self.dhv
    }

    /// `x` is `[B, d]`; returns `[B, d]`, each head-group normalized.
    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        assert_eq!(
            x.cols(),
            self.d(),
            "HeadwiseRmsNorm::forward — width mismatch"
        );
        // Head-wise RMSNorm is the grouped case with one group per head.
        let fwd = GroupRms {
            gamma: &self.gamma,
            group: self.dhv,
        }
        .forward(x, EPS);
        self.x_hat = fwd.x_hat;
        self.inv_rms = fwd.inv_rms;
        fwd.out
    }

    /// Given `dY` `[B, d]`, accumulate `dγ` and return `dX` `[B, d]`.
    pub fn backward(&mut self, dy: &Tensor) -> Tensor {
        assert_eq!(
            dy.cols(),
            self.d(),
            "HeadwiseRmsNorm::backward — width mismatch"
        );
        GroupRms {
            gamma: &self.gamma,
            group: self.dhv,
        }
        .backward(dy, &self.x_hat, &self.inv_rms, &mut self.dgamma)
    }

    pub fn zero_grad(&mut self) {
        self.dgamma.zero_();
    }
}

#[cfg(test)]
#[path = "../tests/cpu/headwise_rms_norm.rs"]
mod tests;
