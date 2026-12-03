//! Batched embedding table: token id -> row of a `[vocab, dim]` matrix.

use crate::cpu::ops;
use crate::cpu::optim::{AdamCfg, AdamState};
use crate::tensor::Tensor;

pub struct Embedding {
    pub table: Tensor,  // [vocab, dim]
    pub dtable: Tensor, // [vocab, dim]

    /// Token ids from the last forward, for the scatter-add backward.
    ids: Vec<usize>,
    dim: usize,
    opt: AdamState,
}

impl Embedding {
    pub fn new(vocab: usize, dim: usize) -> Self {
        // Small uniform init, like a typical embedding table.
        let scale = (1.0 / dim as f32).sqrt();
        Self {
            table: Tensor::random(&[vocab, dim], scale),
            dtable: Tensor::zeros(&[vocab, dim]),
            ids: Vec::new(),
            dim,
            opt: AdamState::new(),
        }
    }

    /// AdamW step (embedding table is never decayed). Clears the grad.
    pub fn step(&mut self, cfg: &AdamCfg) {
        self.opt
            .step(&mut self.table.data, &self.dtable.data, cfg, false);
        self.zero_grad();
    }

    #[inline]
    pub fn vocab(&self) -> usize {
        self.table.rows()
    }
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Gather: `out[b] = table[ids[b]]`. Result is `[B, dim]`.
    pub fn forward(&mut self, ids: &[usize]) -> Tensor {
        let out = ops::embedding_gather(&self.table, ids, self.dim);
        self.ids = ids.to_vec();
        out
    }

    /// Scatter-add: `dtable[ids[b]] += dy[b]`. No input gradient.
    pub fn backward(&mut self, dy: &Tensor) {
        let d = self.dim;
        assert_eq!(
            dy.rows(),
            self.ids.len(),
            "Embedding::backward — batch mismatch"
        );
        assert_eq!(dy.cols(), d, "Embedding::backward — dim mismatch");
        ops::embedding_scatter_add(&mut self.dtable, &self.ids, dy, d);
    }

    pub fn grads_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.dtable]
    }

    pub fn zero_grad(&mut self) {
        self.dtable.zero_();
    }
}

#[cfg(test)]
#[path = "../tests/cpu/embedding.rs"]
mod tests;
