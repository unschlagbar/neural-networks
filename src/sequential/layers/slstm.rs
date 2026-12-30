// slstm.rs ── sLSTM from xLSTM (Beck et al. 2024, arXiv:2405.04517)

use iron_oxide::collections::Matrix;
use rand::random_range;

use crate::{
    cpu::optim::AdamCfg,
    data::bytes::WriteLe,
    sequential::layer::{DynCache, NnLayer},
    sequential::layers::{
        GRAD_BLOCK, MatrixOps, SliceOps,
    },
    sequential::grad::{GradMatrix, GradVec},
    tensor::FloatSlice,
};
use std::{any::Any, io};
use crate::tensor::activation::Activation;

/// All per-timestep activations + scratch needed for backward.
/// Pre-allocated at the start of training; zero dynamic allocation in the hot path.
pub struct SLSTMCache {
    pub input_size: usize,

    /// concat(x_t, h_{t-1})
    pub xh: Box<[f32]>,

    /// Previous states (saved for backward).
    pub c_prev: Box<[f32]>,
    pub n_prev: Box<[f32]>,
    pub m_prev: Box<[f32]>,

    // Pre-activations (linear outputs before any non-linearity).
    pub zt_pre: Box<[f32]>, // z̃
    pub it_pre: Box<[f32]>, // ĩ       (log-space input gate)
    pub ft_pre: Box<[f32]>, // f̃
    pub ot_pre: Box<[f32]>, // õ

    // Post-activations.
    pub zt: Box<[f32]>,    // tanh(z̃)
    pub ot: Box<[f32]>,    // σ(õ)
    pub log_f: Box<[f32]>, // log σ(f̃)

    // Stabilized exponential gates.
    pub i_prime: Box<[f32]>, // exp(ĩ − m)
    pub f_prime: Box<[f32]>, // exp(log_f + m_prev − m)

    // States at time t.
    m: Box<[f32]>,
    c: Box<[f32]>,
    n: Box<[f32]>,
    pub h: Box<[f32]>,

    /// dL/d(concat(x_t, h_{t-1})).  First `input_size` entries = dx.
    pub dconcat: Box<[f32]>,
}

impl DynCache for SLSTMCache {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn output(&self) -> &[f32] {
        &self.h
    }
    fn input_grad(&self) -> &[f32] {
        &self.dconcat[..self.input_size]
    }
}

pub struct SLSTMLayerGrads {
    pub wz: GradMatrix,
    pub wi: GradMatrix,
    pub wf: GradMatrix,
    pub wo: GradMatrix,
    pub bz: GradVec,
    pub bi: GradVec,
    pub bf: GradVec,
    pub bo: GradVec,
}

impl SLSTMLayerGrads {
    pub fn zeros(rows: usize, h: usize) -> Self {
        Self {
            wz: GradMatrix::zeros(rows, h),
            wi: GradMatrix::zeros(rows, h),
            wf: GradMatrix::zeros(rows, h),
            wo: GradMatrix::zeros(rows, h),
            bz: GradVec::zeros(h),
            bi: GradVec::zeros(h),
            bf: GradVec::zeros(h),
            bo: GradVec::zeros(h),
        }
    }
}

pub struct SLSTMLayer {
    pub input_size: usize,
    pub hidden_size: usize,

    pub wz: Matrix,
    pub wi: Matrix,
    pub wf: Matrix,
    pub wo: Matrix,

    pub bz: Box<[f32]>,
    pub bi: Box<[f32]>,
    pub bf: Box<[f32]>,
    pub bo: Box<[f32]>,

    // Forward state carried across timesteps
    pub h: Box<[f32]>,
    pub c: Box<[f32]>,
    pub n: Box<[f32]>,
    pub m: Box<[f32]>,

    // BPTT gradients flowing t+1 → t
    dh_bptt: Box<[f32]>,
    dc_bptt: Box<[f32]>,
    dn_bptt: Box<[f32]>,

    // ── Learnable initial states (h, c only — n, m start at 0 per paper) ─────
    pub h_init: Box<[f32]>,
    pub c_init: Box<[f32]>,

    pub grads: SLSTMLayerGrads,

    pend_len: usize,
    pend_xh: Box<[f32]>, // GRAD_BLOCK × (input+hidden)
    pend_dz: Box<[f32]>, // GRAD_BLOCK × hidden
    pend_di: Box<[f32]>,
    pend_df: Box<[f32]>,
    pend_do: Box<[f32]>,
}

impl SLSTMLayer {
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        let rows = input_size + hidden_size;
        let scale = (6.0 / rows as f32).sqrt();
        let h_init: Box<[f32]> = vec![0.0; hidden_size].into();
        let c_init: Box<[f32]> = vec![0.0; hidden_size].into();

        Self {
            input_size,
            hidden_size,

            wz: Matrix::random(rows, hidden_size, scale),
            wi: Matrix::random(rows, hidden_size, scale),
            wf: Matrix::random(rows, hidden_size, scale),
            wo: Matrix::random(rows, hidden_size, scale),

            bz: vec![0.0; hidden_size].into(),
            bi: vec![0.0; hidden_size].into(),
            bf: (0..hidden_size).map(|_| random_range(3.0..6.0)).collect(),
            bo: vec![0.0; hidden_size].into(),

            h: h_init.clone(),
            c: c_init.clone(),
            n: vec![0.0; hidden_size].into(),
            m: vec![0.0; hidden_size].into(),
            dh_bptt: vec![0.0; hidden_size].into(),
            dc_bptt: vec![0.0; hidden_size].into(),
            dn_bptt: vec![0.0; hidden_size].into(),
            h_init,
            c_init,
            grads: SLSTMLayerGrads::zeros(rows, hidden_size),
            pend_len: 0,
            pend_xh: vec![0.0; GRAD_BLOCK * rows].into(),
            pend_dz: vec![0.0; GRAD_BLOCK * hidden_size].into(),
            pend_di: vec![0.0; GRAD_BLOCK * hidden_size].into(),
            pend_df: vec![0.0; GRAD_BLOCK * hidden_size].into(),
            pend_do: vec![0.0; GRAD_BLOCK * hidden_size].into(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_loaded(
        input_size: usize,
        hidden_size: usize,
        wz: Matrix,
        wi: Matrix,
        wf: Matrix,
        wo: Matrix,
        bz: Box<[f32]>,
        bi: Box<[f32]>,
        bf: Box<[f32]>,
        bo: Box<[f32]>,
        h_init: Box<[f32]>,
        c_init: Box<[f32]>,
    ) -> Self {
        let rows = input_size + hidden_size;
        Self {
            input_size,
            hidden_size,
            wz,
            wi,
            wf,
            wo,
            bz,
            bi,
            bf,
            bo,
            h: h_init.clone(),
            c: c_init.clone(),
            n: vec![0.0; hidden_size].into(),
            m: vec![0.0; hidden_size].into(),
            dh_bptt: vec![0.0; hidden_size].into(),
            dc_bptt: vec![0.0; hidden_size].into(),
            dn_bptt: vec![0.0; hidden_size].into(),
            h_init,
            c_init,
            grads: SLSTMLayerGrads::zeros(rows, hidden_size),
            pend_len: 0,
            pend_xh: vec![0.0; GRAD_BLOCK * rows].into(),
            pend_dz: vec![0.0; GRAD_BLOCK * hidden_size].into(),
            pend_di: vec![0.0; GRAD_BLOCK * hidden_size].into(),
            pend_df: vec![0.0; GRAD_BLOCK * hidden_size].into(),
            pend_do: vec![0.0; GRAD_BLOCK * hidden_size].into(),
        }
    }

    pub fn forward(&mut self, input: &[f32], cache: &mut SLSTMCache) {
        let h = self.hidden_size;

        // Save prev states for backward
        cache.c_prev.copy_from_slice(&self.c);
        cache.n_prev.copy_from_slice(&self.n);
        cache.m_prev.copy_from_slice(&self.m);

        // Build xh = concat(x, h_{t-1})
        cache.xh[..input.len()].copy_from_slice(input);
        cache.xh[input.len()..].copy_from_slice(&self.h);

        // Pre-activations (one matmul per gate); the bias is the accumulator init.
        cache.zt_pre.copy_from_slice(&self.bz);
        cache.it_pre.copy_from_slice(&self.bi);
        cache.ft_pre.copy_from_slice(&self.bf);
        cache.ot_pre.copy_from_slice(&self.bo);
        self.wz.matvec_acc(&cache.xh, &mut cache.zt_pre);
        self.wi.matvec_acc(&cache.xh, &mut cache.it_pre);
        self.wf.matvec_acc(&cache.xh, &mut cache.ft_pre);
        self.wo.matvec_acc(&cache.xh, &mut cache.ot_pre);

        for (z, &pre) in cache.zt.iter_mut().zip(&cache.zt_pre) {
            *z = pre.tanh_fast();
        }
        for (o, &pre) in cache.ot.iter_mut().zip(&cache.ot_pre) {
            *o = pre.sigmoid_fast();
        }
        for (f, &pre) in cache.log_f.iter_mut().zip(&cache.ft_pre) {
            *f = pre.log_sigmoid_fast();
        }

        // Equal-length slices, so the loops below vectorize.
        let (n_prev, c_prev, m_prev) = (&cache.n_prev[..h], &cache.c_prev[..h], &cache.m_prev[..h]);
        let (it_pre, log_f) = (&cache.it_pre[..h], &cache.log_f[..h]);
        let (i_prime, f_prime) = (&mut cache.i_prime[..h], &mut cache.f_prime[..h]);
        let m = &mut cache.m[..h];
        for j in 0..h {
            // Plain ops up to the exponents: m − fm has to cancel to exactly 0.
            let fm = log_f[j] + m_prev[j];
            let first = n_prev[j] == 0.0;
            m[j] = if first { it_pre[j] } else { fm.max(it_pre[j]) };
            i_prime[j] = (m[j] - it_pre[j]).exp_neg_fast();
            let kept = (m[j] - fm).exp_neg_fast();
            f_prime[j] = if first { 0.0 } else { kept };
        }

        let (zt, ot) = (&cache.zt[..h], &cache.ot[..h]);
        let (c, n) = (&mut cache.c[..h], &mut cache.n[..h]);
        let out = &mut cache.h[..h];
        for j in 0..h {
            c[j] = f_prime[j]
                .algebraic_mul(c_prev[j])
                .algebraic_add(i_prime[j].algebraic_mul(zt[j]));
            n[j] = f_prime[j].algebraic_mul(n_prev[j]).algebraic_add(i_prime[j]);
            // h = o·c/n — c and n both carry exp(−m), so it cancels in the ratio.
            out[j] = ot[j].algebraic_mul(c[j]).algebraic_div(n[j]);
        }

        // Propagate persistent state
        self.h.copy_from_slice(&cache.h);
        self.c.copy_from_slice(&cache.c);
        self.n.copy_from_slice(&cache.n);
        self.m.copy_from_slice(&cache.m);
    }


    pub fn backward(&mut self, delta: &mut [f32], cache: &mut SLSTMCache) {
        let h = self.hidden_size;
        let r = self.input_size + h;

        let slot = self.pend_len;
        self.pend_xh[slot * r..(slot + 1) * r].copy_from_slice(&cache.xh);
        let dz = &mut self.pend_dz[slot * h..(slot + 1) * h];
        let di = &mut self.pend_di[slot * h..(slot + 1) * h];
        let df = &mut self.pend_df[slot * h..(slot + 1) * h];
        let dob = &mut self.pend_do[slot * h..(slot + 1) * h];

        // d(log σ(f̃))/df̃ = 1 − σ(f̃), completed into dL/df̃ below.
        for (d, &pre) in df.iter_mut().zip(&cache.ft_pre) {
            *d = 1.0 - pre.sigmoid_fast();
        }

        for j in 0..h {
            let d = delta[j].algebraic_add(self.dh_bptt[j]);
            delta[j] = d;
            let ot = cache.ot[j];
            let inv_n = cache.n[j].recip();
            // dL/d(c/n)
            let dr = d.algebraic_mul(ot);
            let ratio = cache.c[j].algebraic_mul(inv_n);

            //   h = o · (c / n)   →   do/dõ = δh · c/n · o·(1-o)
            dob[j] = d.algebraic_mul(ratio).algebraic_mul(ot.sigmoid_prime_at());

            let dc_h = dr.algebraic_mul(inv_n);
            let dc = dc_h.algebraic_add(self.dc_bptt[j]);
            let dn = self.dn_bptt[j].algebraic_sub(dc_h.algebraic_mul(ratio));

            let df_prime = dc
                .algebraic_mul(cache.c_prev[j])
                .algebraic_add(dn.algebraic_mul(cache.n_prev[j]));
            let di_prime = dc.algebraic_mul(cache.zt[j]).algebraic_add(dn);
            let dz_post = dc.algebraic_mul(cache.i_prime[j]); // dL/dz (post-tanh)

            // tanh derivative for z
            dz[j] = dz_post.algebraic_mul(cache.zt[j].tanh_prime_at());

            // i' = exp(ĩ − m)   →   dĩ = di' · i'     (m treated as constant — see header)
            di[j] = di_prime.algebraic_mul(cache.i_prime[j]);

            df[j] = df_prime
                .algebraic_mul(cache.f_prime[j])
                .algebraic_mul(df[j]);

            // BPTT channels for t-1
            self.dc_bptt[j] = dc.algebraic_mul(cache.f_prime[j]);
            self.dn_bptt[j] = dn.algebraic_mul(cache.f_prime[j]);
        }

        // ── 4. Bias gradients (per step — h-sized, cheap)
        {
            let g = &mut self.grads;
            g.bz.vec().add_in_place(dz);
            g.bi.vec().add_in_place(di);
            g.bf.vec().add_in_place(df);
            g.bo.vec().add_in_place(dob);
        }

        {
            let wz = self.wz.as_slice();
            let wi = self.wi.as_slice();
            let wf = self.wf.as_slice();
            let wo = self.wo.as_slice();
            let dz = &self.pend_dz[slot * h..(slot + 1) * h];
            let di = &self.pend_di[slot * h..(slot + 1) * h];
            let df = &self.pend_df[slot * h..(slot + 1) * h];
            let dob = &self.pend_do[slot * h..(slot + 1) * h];

            for i in 0..r {
                let off = i * h;
                cache.dconcat[i] = wz[off..off + h]
                    .dot(dz)
                    .algebraic_add(wi[off..off + h].dot(di))
                    .algebraic_add(wf[off..off + h].dot(df))
                    .algebraic_add(wo[off..off + h].dot(dob));
            }
        }
        self.dh_bptt
            .copy_from_slice(&cache.dconcat[self.input_size..]);

        self.pend_len += 1;
        if self.pend_len == GRAD_BLOCK {
            self.flush_grads();
        }
    }

    /// Fold the pending (xh, gate-delta) outer products into the weight-grad
    /// matrices. No-op when nothing is pending.
    fn flush_grads(&mut self) {
        let n = self.pend_len;
        if n == 0 {
            return;
        }
        self.pend_len = 0;
        let h = self.hidden_size;
        let r = self.input_size + h;
        let xh = &self.pend_xh;
        let g = &mut self.grads;
        g.wz.matrix()
            .as_slice_mut()
            .outer_acc_block(xh, &self.pend_dz, n, r, h);
        g.wi.matrix()
            .as_slice_mut()
            .outer_acc_block(xh, &self.pend_di, n, r, h);
        g.wf.matrix()
            .as_slice_mut()
            .outer_acc_block(xh, &self.pend_df, n, r, h);
        g.wo.matrix()
            .as_slice_mut()
            .outer_acc_block(xh, &self.pend_do, n, r, h);
    }

    pub fn alloc_cache(&self) -> SLSTMCache {
        let h = self.hidden_size;
        let r = self.input_size + h;
        SLSTMCache {
            input_size: self.input_size,
            xh: vec![0.0; r].into(),
            c_prev: vec![0.0; h].into(),
            n_prev: vec![0.0; h].into(),
            m_prev: vec![0.0; h].into(),
            zt_pre: vec![0.0; h].into(),
            it_pre: vec![0.0; h].into(),
            ft_pre: vec![0.0; h].into(),
            ot_pre: vec![0.0; h].into(),
            zt: vec![0.0; h].into(),
            ot: vec![0.0; h].into(),
            log_f: vec![0.0; h].into(),
            i_prime: vec![0.0; h].into(),
            f_prime: vec![0.0; h].into(),
            m: vec![0.0; h].into(),
            c: vec![0.0; h].into(),
            n: vec![0.0; h].into(),

            h: vec![0.0; h].into(),
            dconcat: vec![0.0; r].into(),
        }
    }
}

impl NnLayer for SLSTMLayer {
    fn params_mut(&mut self) -> Vec<&mut [f32]> {
        vec![
            self.wz.as_slice_mut(),
            self.wi.as_slice_mut(),
            self.wf.as_slice_mut(),
            self.wo.as_slice_mut(),
            &mut self.bz,
            &mut self.bi,
            &mut self.bf,
            &mut self.bo,
            &mut self.h_init,
            &mut self.c_init,
        ]
    }

    //type Cache = SLSTMCache;
    fn forward(&mut self, input: &[f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<SLSTMCache>()
            .expect("SLSTMLayer::forward — expected SLSTMCache");
        SLSTMLayer::forward(self, input, c);
    }

    fn backward(&mut self, delta: &mut [f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<SLSTMCache>()
            .expect("SLSTMLayer::backward — expected SLSTMCache");
        SLSTMLayer::backward(self, delta, c);
    }

    fn layer_tag(&self) -> u8 {
        5
    }

    fn save(&self, w: &mut dyn io::Write) -> io::Result<()> {
        w.write_matrix(&self.wz)?;
        w.write_matrix(&self.wi)?;
        w.write_matrix(&self.wf)?;
        w.write_matrix(&self.wo)?;

        w.write_f32_slice(&self.bz)?;
        w.write_f32_slice(&self.bi)?;
        w.write_f32_slice(&self.bf)?;
        w.write_f32_slice(&self.bo)?;

        w.write_f32_slice(&self.h_init)?;
        w.write_f32_slice(&self.c_init)
    }

    fn make_cache(&self) -> Box<dyn DynCache> {
        Box::new(SLSTMLayer::alloc_cache(self))
    }

    fn input_size(&self) -> usize {
        self.input_size
    }
    fn output_size(&self) -> usize {
        self.hidden_size
    }

    fn apply_grads(&mut self, cfg: &AdamCfg) {
        self.flush_grads();

        self.grads.wz.apply_to(&mut self.wz, cfg, true);
        self.grads.wi.apply_to(&mut self.wi, cfg, true);
        self.grads.wf.apply_to(&mut self.wf, cfg, true);
        self.grads.wo.apply_to(&mut self.wo, cfg, true);
        self.grads.bz.apply_to(&mut self.bz, cfg);
        self.grads.bi.apply_to(&mut self.bi, cfg);
        self.grads.bf.apply_to(&mut self.bf, cfg);
        self.grads.bo.apply_to(&mut self.bo, cfg);

    }

    fn clear_grads(&mut self) {
        // Pending outer products belong to the grads being discarded.
        self.pend_len = 0;
        self.grads.wz.clear();
        self.grads.wi.clear();
        self.grads.wf.clear();
        self.grads.wo.clear();
        self.grads.bz.clear();
        self.grads.bi.clear();
        self.grads.bf.clear();
        self.grads.bo.clear();
    }

    fn reset_state(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.n.fill(0.0);
        self.m.fill(0.0);
    }
    fn reset_bptt_state(&mut self) {
        // Window seam — fold any partial pending block into the grad matrices.
        self.flush_grads();
        self.dh_bptt.fill(0.0);
        self.dc_bptt.fill(0.0);
        self.dn_bptt.fill(0.0);
    }

    fn accumulate_init_grad(&mut self) {
        // Window seam — fold any partial pending block into the grad matrices.
        self.flush_grads();
    }

}

#[cfg(test)]
#[path = "../../tests/sequential/layers/slstm.rs"]
mod tests;
