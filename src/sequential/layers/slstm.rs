// slstm.rs ── sLSTM from xLSTM (Beck et al. 2024, arXiv:2405.04517)

use iron_oxide::collections::Matrix;
use rand::random_range;

use crate::{
    sequential::layers::{
        GRAD_BLOCK,
        activations::{log_sigmoid, stable_sigmoid},
        add_vec_in_place, dot, matvec_acc, outer_acc_block,
    },
    sequential::layer::{DynCache, NnLayer},
    sequential::optim::{GradMatrix, GradVec},
    bytes,
};
use std::{any::Any, io};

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
        matvec_acc(&self.wz, &cache.xh, &mut cache.zt_pre);
        matvec_acc(&self.wi, &cache.xh, &mut cache.it_pre);
        matvec_acc(&self.wf, &cache.xh, &mut cache.ft_pre);
        matvec_acc(&self.wo, &cache.xh, &mut cache.ot_pre);

        for j in 0..h {
            let zt = cache.zt_pre[j].tanh();
            let ot = stable_sigmoid(cache.ot_pre[j]);
            let log_f = log_sigmoid(cache.ft_pre[j]);

            let fm = log_f + cache.m_prev[j];
            let np = cache.n_prev[j];
            let first = np == 0.0;
            let m = if first {
                cache.it_pre[j]
            } else {
                fm.max(cache.it_pre[j])
            };

            let i_prime = (cache.it_pre[j] - m).exp();
            let f_prime = if first { 0.0 } else { (fm - m).exp() };

            let c = f_prime * cache.c_prev[j] + i_prime * zt;
            let n = f_prime * np + i_prime;

            cache.zt[j] = zt;
            cache.ot[j] = ot;
            cache.log_f[j] = log_f;
            cache.m[j] = m;
            cache.i_prime[j] = i_prime;
            cache.f_prime[j] = f_prime;
            cache.c[j] = c;
            cache.n[j] = n;
            // h = o·c/n — c and n both carry exp(−m), so it cancels in the ratio.
            cache.h[j] = ot * c / n;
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

        for j in 0..h {
            let d = delta[j] + self.dh_bptt[j];
            delta[j] = d;
            let ot = cache.ot[j];
            let n = cache.n[j];

            //   h = o · (c / n)   →   do/dõ = δh · c/n · o·(1-o)
            dob[j] = d * (cache.c[j] / n) * ot * (1.0 - ot);

            let dc = d * ot / n + self.dc_bptt[j];
            let dn = d * ot * (-cache.c[j]) / (n * n) + self.dn_bptt[j];

            let df_prime = dc * cache.c_prev[j] + dn * cache.n_prev[j];
            let di_prime = dc * cache.zt[j] + dn;
            let dz_post = dc * cache.i_prime[j]; // dL/dz (post-tanh)

            // tanh derivative for z
            dz[j] = dz_post * (1.0 - cache.zt[j] * cache.zt[j]);

            // i' = exp(ĩ − m)   →   dĩ = di' · i'     (m treated as constant — see header)
            di[j] = di_prime * cache.i_prime[j];

            let sigm_f = stable_sigmoid(cache.ft_pre[j]);
            df[j] = df_prime * cache.f_prime[j] * (1.0 - sigm_f);

            // BPTT channels for t-1
            self.dc_bptt[j] = dc * cache.f_prime[j];
            self.dn_bptt[j] = dn * cache.f_prime[j];
        }

        // ── 4. Bias gradients (per step — h-sized, cheap)
        {
            let g = &mut self.grads;
            add_vec_in_place(g.bz.vec(), dz);
            add_vec_in_place(g.bi.vec(), di);
            add_vec_in_place(g.bf.vec(), df);
            add_vec_in_place(g.bo.vec(), dob);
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
                cache.dconcat[i] = dot(&wz[off..off + h], dz)
                    .algebraic_add(dot(&wi[off..off + h], di))
                    .algebraic_add(dot(&wf[off..off + h], df))
                    .algebraic_add(dot(&wo[off..off + h], dob));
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
        outer_acc_block(g.wz.matrix().as_slice_mut(), xh, &self.pend_dz, n, r, h);
        outer_acc_block(g.wi.matrix().as_slice_mut(), xh, &self.pend_di, n, r, h);
        outer_acc_block(g.wf.matrix().as_slice_mut(), xh, &self.pend_df, n, r, h);
        outer_acc_block(g.wo.matrix().as_slice_mut(), xh, &self.pend_do, n, r, h);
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
        bytes::write_matrix(w, &self.wz)?;
        bytes::write_matrix(w, &self.wi)?;
        bytes::write_matrix(w, &self.wf)?;
        bytes::write_matrix(w, &self.wo)?;

        bytes::write_f32_slice(w, &self.bz)?;
        bytes::write_f32_slice(w, &self.bi)?;
        bytes::write_f32_slice(w, &self.bf)?;
        bytes::write_f32_slice(w, &self.bo)?;

        bytes::write_f32_slice(w, &self.h_init)?;
        bytes::write_f32_slice(w, &self.c_init)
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

    fn apply_grads(&mut self, lr: f32, weight_decay: f32) {
        self.flush_grads();
        self.grads.wi.clip();
        self.grads.wo.clip();

        self.grads.wz.apply_to(&mut self.wz, lr, weight_decay);
        self.grads.wi.apply_to(&mut self.wi, lr, weight_decay);
        self.grads.wf.apply_to(&mut self.wf, lr, weight_decay);
        self.grads.wo.apply_to(&mut self.wo, lr, weight_decay);
        self.grads.bz.apply_to(&mut self.bz, lr);
        self.grads.bi.apply_to(&mut self.bi, lr);
        self.grads.bf.apply_to(&mut self.bf, lr);
        self.grads.bo.apply_to(&mut self.bo, lr);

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
