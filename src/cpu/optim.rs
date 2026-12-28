//! AdamW for the `cpu` and `sequential` layers.

use crate::config::{BETA2_BASE, BETA2_BASE_BATCH};

/// Shared optimizer configuration. `t` is the global step count (>= 1 at step
/// time); the model increments it once per optimizer step.
#[derive(Clone, Copy)]
pub struct AdamCfg {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Per-element gradient clip, applied before the moment update. `f32::INFINITY`
    /// disables it.
    pub clip: f32,
    pub t: u64,
}

/// Default per-element gradient clip.
pub const GRAD_CLIP: f32 = 5.0;

impl AdamCfg {
    pub fn new(lr: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: BETA2_BASE,
            eps: 1e-8,
            weight_decay,
            clip: GRAD_CLIP,
            t: 0,
        }
    }

    /// This config with one stage's learning-rate factor and weight decay. Everything
    /// else (the betas, the clip, the step count) belongs to the schedule and is shared,
    /// so the stages stay on one curve and differ only by a factor.
    pub fn for_stage(&self, lr_scale: f32, weight_decay: f32) -> Self {
        Self {
            lr: self.lr * lr_scale,
            weight_decay,
            ..*self
        }
    }

    /// This config with `β₂` rescaled for `windows` per optimizer step, so the
    /// second moment keeps averaging over the same number of windows as
    /// `BETA2_BASE` does at `BETA2_BASE_BATCH`.
    pub fn for_batch(self, windows: usize) -> Self {
        Self {
            beta2: BETA2_BASE.powf(windows as f32 / BETA2_BASE_BATCH as f32),
            ..self
        }
    }
}

/// Per-parameter Adam moments. Lazily sized on the first step.
#[derive(Default)]
pub struct AdamState {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamState {
    /// Grow a lazily-managed pool of `AdamState` to at least `n` entries.
    pub fn ensure(states: &mut Vec<AdamState>, n: usize) {
        while states.len() < n {
            states.push(AdamState::new());
        }
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// One AdamW update of `param` from `grad`. `decay` toggles the decoupled
    /// weight-decay term for this parameter.
    pub fn step(&mut self, param: &mut [f32], grad: &[f32], cfg: &AdamCfg, decay: bool) {
        let n = param.len();
        debug_assert_eq!(grad.len(), n);
        if self.m.len() != n {
            self.m = vec![0.0; n];
            self.v = vec![0.0; n];
        }
        let (b1, b2) = (cfg.beta1, cfg.beta2);
        let (c1, c2) = (1.0 - b1, 1.0 - b2);
        let inv_bc1 = (1.0 - b1.powi(cfg.t as i32)).recip();
        let inv_bc2 = (1.0 - b2.powi(cfg.t as i32)).recip();
        // Decoupled decay on the raw parameter.
        let wd = if decay { cfg.lr * cfg.weight_decay } else { 0.0 };
        for k in 0..n {
            let g = grad[k];
            let g = if g > cfg.clip {
                cfg.clip
            } else if g < -cfg.clip {
                -cfg.clip
            } else {
                g
            };
            self.m[k] = b1.algebraic_mul(self.m[k]).algebraic_add(c1.algebraic_mul(g));
            self.v[k] = b2.algebraic_mul(self.v[k]).algebraic_add(c2.algebraic_mul(g).algebraic_mul(g));
            let mh = self.m[k].algebraic_mul(inv_bc1);
            let vh = self.v[k].algebraic_mul(inv_bc2);
            let step = cfg.lr.algebraic_mul(mh).algebraic_div(vh.sqrt().algebraic_add(cfg.eps));
            param[k] = param[k].algebraic_sub(wd.algebraic_mul(param[k]).algebraic_add(step));
        }
    }
}
