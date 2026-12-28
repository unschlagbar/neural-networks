//! Gradient accumulators of the `Sequential` layers, each with its Adam moments.
//! Matrices and vectors are separate types, so a bias or norm scale cannot be decayed.

use iron_oxide::collections::Matrix;

use crate::cpu::optim::{AdamCfg, AdamState};

/// Allocated on first use, so a layer that is only built to be serialized or run
/// holds its weights and nothing else.
pub struct GradMatrix {
    rows: usize,
    cols: usize,
    grads: Option<Matrix>,
    opt: AdamState,
}

pub struct GradVec {
    grads: Box<[f32]>,
    opt: AdamState,
}

impl GradMatrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            grads: None,
            opt: AdamState::new(),
        }
    }

    /// One AdamW step on `weights`. `decay` is off for embedding tables and logit heads.
    pub fn apply_to(&mut self, weights: &mut Matrix, cfg: &AdamCfg, decay: bool) {
        if let Some(g) = &self.grads {
            self.opt.step(weights.as_slice_mut(), g.as_slice(), cfg, decay);
        }
    }

    pub fn clear(&mut self) {
        if let Some(g) = &mut self.grads {
            g.clear();
        }
    }

    pub fn matrix(&mut self) -> &mut Matrix {
        let (rows, cols) = (self.rows, self.cols);
        self.grads.get_or_insert_with(|| Matrix::zeros(rows, cols))
    }
}

impl GradVec {
    pub fn zeros(len: usize) -> Self {
        Self {
            grads: vec![0.0; len].into(),
            opt: AdamState::new(),
        }
    }

    /// One Adam step on `weights`, never decayed.
    pub fn apply_to(&mut self, weights: &mut [f32], cfg: &AdamCfg) {
        self.opt.step(weights, &self.grads, cfg, false);
    }

    pub fn clear(&mut self) {
        self.grads.fill(0.0);
    }

    pub fn vec(&mut self) -> &mut [f32] {
        &mut self.grads
    }
}
