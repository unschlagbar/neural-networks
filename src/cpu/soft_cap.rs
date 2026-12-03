//! Batched logit soft-cap: `y = cap · tanh(x / cap)`, applied element-wise.

use crate::cpu::ops;
use crate::tensor::Tensor;

pub struct SoftCap {
    pub cap: f32,
    /// Capped output `[B, F]`, saved for the exact backward.
    out: Tensor,
}

impl SoftCap {
    pub fn new(cap: f32) -> Self {
        assert!(cap > 0.0, "SoftCap cap must be positive");
        Self {
            cap,
            out: Tensor::zeros(&[0, 0]),
        }
    }

    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        let y = ops::softcap_forward(x, self.cap);
        self.out = y.clone();
        y
    }

    /// `dX = dY · (1 − (y/cap)²)`.
    pub fn backward(&self, dy: &Tensor) -> Tensor {
        ops::softcap_backward(dy, &self.out, self.cap)
    }
}

#[cfg(test)]
#[path = "../tests/cpu/soft_cap.rs"]
mod tests;
