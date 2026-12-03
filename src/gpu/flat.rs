//! A small fully GPU-resident training stack, checking that the ported ops compose.

use super::ops::{self, GpuRmsForward};
use super::{GTensor, Gpu, linear::Linear};
use crate::cpu::optim::AdamCfg;
use crate::tensor::Tensor;

/// RMSNorm epsilon — matches `cpu::rms_norm::EPS` so the two systems normalize
/// identically.
const EPS: f32 = 1e-6;

pub struct Flat {
    // Embedding table + grad + Adam moments.
    table: GTensor<f32>,
    dtable: GTensor<f32>,
    m_tbl: GTensor<f32>,
    v_tbl: GTensor<f32>,
    dim: usize,

    lin1: Linear,

    // RMSNorm scale + grad + moments.
    gamma: GTensor<f32>,
    dgamma: GTensor<f32>,
    m_g: GTensor<f32>,
    v_g: GTensor<f32>,
    hidden: usize,

    head: Linear,
    cap: f32,

    /// Window scratch, built at the first backward. One per model — see
    /// [`temp`](super::temp).
    cache: Option<crate::gpu::arena::TrainingCache>,
    // Per-forward caches for backward.
    ids: Vec<usize>,
    rms: Option<GpuRmsForward>,
    logits: Option<GTensor<f32>>, // capped logits, for SoftCap backward
}

impl Flat {
    /// Build from explicit host weights so a CPU reference stack can start from
    /// the exact same parameters. `table` is `[vocab, dim]`, `lin1_*` map
    /// `dim → hidden`, `gamma` is `[hidden]`, `head_*` map `hidden → vocab`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        gpu: &Gpu,
        table: &Tensor,
        lin1_w: &Tensor,
        lin1_b: &Tensor,
        gamma: &Tensor,
        head_w: &Tensor,
        head_b: &Tensor,
        cap: f32,
    ) -> Self {
        let (vocab, dim) = (table.rows(), table.cols());
        let hidden = gamma.len();
        Self {
            cache: None,
            table: GTensor::from_host(gpu, table),
            dtable: GTensor::zeros(gpu, &[vocab, dim]),
            m_tbl: GTensor::zeros(gpu, &[vocab, dim]),
            v_tbl: GTensor::zeros(gpu, &[vocab, dim]),
            dim,
            lin1: Linear::from_parts(gpu, lin1_w, lin1_b),
            gamma: GTensor::from_host(gpu, gamma),
            dgamma: GTensor::zeros(gpu, &[hidden]),
            m_g: GTensor::zeros(gpu, &[hidden]),
            v_g: GTensor::zeros(gpu, &[hidden]),
            hidden,
            head: {
                // fp32: feeds the softmax/CE directly. See `gpu::lm`.
                let mut h = Linear::from_parts(gpu, head_w, head_b);
                h.set_fp32();
                h.set_no_decay();
                h
            },
            cap,
            ids: Vec::new(),
            rms: None,
            logits: None,
        }
    }

    /// Forward to capped logits `[B, vocab]`. Caches everything backward needs.
    pub fn forward(&mut self, gpu: &Gpu, ids: &[usize]) -> GTensor<f32> {
        let e = ops::embedding_gather(gpu, &self.table, ids, self.dim);
        let h = self.lin1.forward_alloc(gpu, &e);
        let (rms_out, rms) = ops::rms_norm_forward(gpu, &h, &self.gamma, self.hidden, EPS);
        let pre = self.head.forward_alloc(gpu, &rms_out);
        let logits = ops::softcap_forward(gpu, &pre, self.cap);
        self.ids = ids.to_vec();
        self.rms = Some(rms);
        self.logits = Some(logits.dup(gpu));
        logits
    }

    /// Given `dlogits` from the fused CE, backprop through the whole stack,
    /// accumulating every parameter gradient.
    pub fn backward(&mut self, gpu: &Gpu, dlogits: &GTensor<f32>) {
        let logits = self.logits.as_ref().expect("forward before backward");
        let rms = self.rms.as_ref().expect("forward before backward");
        let cache = self.cache.get_or_insert_with(|| {
            crate::gpu::arena::TrainingCache::for_shape(gpu, dlogits.rows(), self.hidden)
        });
        let d_pre = ops::softcap_backward(gpu, dlogits, logits, self.cap);
        let d_rmsout = self.head.backward_alloc(gpu, &d_pre, cache);
        let d_h = ops::rms_norm_backward(
            gpu,
            &d_rmsout,
            rms,
            self.head.saved_x(),
            &self.gamma,
            &mut self.dgamma,
            self.hidden,
            &cache.temps,
        );
        let d_e = self.lin1.backward_alloc(gpu, &d_h, cache);
        ops::embedding_scatter_add(gpu, &mut self.dtable, &self.ids, &d_e, self.dim);
    }

    /// AdamW step for every parameter (embedding/scale/head undecayed, interior
    /// Linear decayed), then clear the accumulators.
    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        ops::adamw(
            gpu,
            &mut self.table,
            &self.dtable,
            &mut self.m_tbl,
            &mut self.v_tbl,
            cfg,
            false,
        );
        self.dtable.zero_(gpu);
        self.lin1.step(gpu, cfg);
        ops::adamw(
            gpu,
            &mut self.gamma,
            &self.dgamma,
            &mut self.m_g,
            &mut self.v_g,
            cfg,
            false,
        );
        self.dgamma.zero_(gpu);
        self.head.step(gpu, cfg);
    }

    /// Convenience: one full train step, returning the mean CE loss.
    pub fn train_step(
        &mut self,
        gpu: &Gpu,
        ids: &[usize],
        targets: &[usize],
        cfg: &AdamCfg,
    ) -> f32 {
        let logits = self.forward(gpu, ids);
        let (loss, dlogits) = ops::softmax_cross_entropy(gpu, &logits, targets);
        self.backward(gpu, &dlogits);
        self.step(gpu, cfg);
        loss
    }
}

#[cfg(test)]
#[path = "../tests/gpu/flat.rs"]
mod tests;
