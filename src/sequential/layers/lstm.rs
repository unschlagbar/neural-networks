use iron_oxide::collections::Matrix;

use crate::tensor::activation::Activation;
use crate::{
    cpu::optim::AdamCfg,
    data::bytes::WriteLe,
    sequential::layer::{DynCache, NnLayer},
    sequential::layers::{MatrixOps, SliceOps},
    sequential::grad::{GradMatrix, GradVec},
    tensor::FloatSlice,
};
use std::{any::Any, io};

const F: usize = 0;
const I: usize = 1;
const C: usize = 2;
const O: usize = 3;

/// All activations and scratch buffers needed for one LSTM timestep.
/// Pre-allocated at the start of training; zero dynamic allocation in the hot path.
pub struct LSTMCache {
    /// Needed for `input_grad()` to split `dconcat` correctly.
    pub input_size: usize,
    /// concat(x_t, h_{t-1})
    pub xh: Box<[f32]>,
    /// c_{t-1} (saved for gate grad computation)
    pub c_prev: Box<[f32]>,
    pub ft: Box<[f32]>,
    pub it: Box<[f32]>,
    /// Cell candidate c̃_t (tanh output)
    pub ct: Box<[f32]>,
    pub ot: Box<[f32]>,
    /// h_t output (carries to next layer or timestep)
    pub h: Box<[f32]>,
    /// c_t (tanh is applied)
    pub c: Box<[f32]>,
    /// dconcat layout: [dL/d(x_t) | dh_{t-1}]
    pub dconcat: Box<[f32]>,
}

impl DynCache for LSTMCache {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn output(&self) -> &[f32] {
        &self.h
    }
    /// dL/d(x_t) — the input portion of dconcat.
    fn input_grad(&self) -> &[f32] {
        &self.dconcat[..self.input_size]
    }
}

pub struct LSTMLayerGrads {
    pub wf: GradMatrix,
    pub wi: GradMatrix,
    pub wc: GradMatrix,
    pub wo: GradMatrix,
    pub b: GradMatrix,
    pub h_init_grad: GradVec,
    pub c_init_grad: GradVec,
}

impl LSTMLayerGrads {
    pub fn zeros(rows: usize, h: usize) -> Self {
        Self {
            wf: GradMatrix::zeros(rows, h),
            wi: GradMatrix::zeros(rows, h),
            wc: GradMatrix::zeros(rows, h),
            wo: GradMatrix::zeros(rows, h),
            b: GradMatrix::zeros(4, h),
            h_init_grad: GradVec::zeros(h),
            c_init_grad: GradVec::zeros(h),
        }
    }
}

pub struct LSTMLayer {
    pub input_size: usize,
    pub hidden_size: usize,

    pub wf: Matrix,
    pub wi: Matrix,
    pub wc: Matrix,
    pub wo: Matrix,
    pub b: Matrix,
    pub h: Box<[f32]>,
    pub c: Box<[f32]>,
    pub dh_bptt: Box<[f32]>,
    pub dc_bptt: Box<[f32]>,
    pub h_init: Box<[f32]>,
    pub c_init: Box<[f32]>,
    /// Gradient accumulators, cleared per batch, applied in `sgd_step`.
    pub grads: LSTMLayerGrads,

    // backward scratch (no allocation during backward)
    pub do_: Box<[f32]>,
    pub df: Box<[f32]>,
    pub di: Box<[f32]>,
    pub dct: Box<[f32]>,
}

impl LSTMLayer {
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        let rows = input_size + hidden_size;

        let scale = (6.0 / rows as f32).sqrt();

        let h_init: Box<[f32]> = vec![0.0; hidden_size].into();
        let c_init: Box<[f32]> = vec![0.0; hidden_size].into();

        let mut b = Matrix::zeros(4, hidden_size);
        b[F].fill(1.0);

        let wf = Matrix::random(rows, hidden_size, scale);
        let wi = Matrix::random(rows, hidden_size, scale);
        let wc = Matrix::random(rows, hidden_size, scale);
        let wo = Matrix::random(rows, hidden_size, scale);

        Self {
            input_size,
            hidden_size,
            wf,
            wi,
            wc,
            wo,
            b,
            h: h_init.clone(),
            c: c_init.clone(),
            dh_bptt: vec![0.0; hidden_size].into(),
            dc_bptt: vec![0.0; hidden_size].into(),
            h_init,
            c_init,
            grads: LSTMLayerGrads::zeros(rows, hidden_size),
            do_: vec![0.0; hidden_size].into(),
            df: vec![0.0; hidden_size].into(),
            di: vec![0.0; hidden_size].into(),
            dct: vec![0.0; hidden_size].into(),
        }
    }

    pub fn from_loaded(
        input_size: usize,
        hidden_size: usize,
        wf: Matrix,
        wi: Matrix,
        wc: Matrix,
        wo: Matrix,
        b: Matrix,
        h_init: Box<[f32]>,
        c_init: Box<[f32]>,
    ) -> Self {
        Self {
            input_size,
            hidden_size,
            wf,
            wi,
            wc,
            wo,
            b,
            h: h_init.clone(),
            c: c_init.clone(),
            dh_bptt: vec![0.0; hidden_size].into(),
            dc_bptt: vec![0.0; hidden_size].into(),
            h_init,
            c_init,
            grads: LSTMLayerGrads::zeros(input_size + hidden_size, hidden_size),
            do_: vec![0.0; hidden_size].into(),
            df: vec![0.0; hidden_size].into(),
            di: vec![0.0; hidden_size].into(),
            dct: vec![0.0; hidden_size].into(),
        }
    }

    pub fn forward(&mut self, input: &[f32], cache: &mut LSTMCache) {
        let h = self.hidden_size;

        cache.c_prev.copy_from_slice(&self.c);

        cache.xh[..input.len()].copy_from_slice(input);
        cache.xh[input.len()..].copy_from_slice(&self.h);

        self.wf.matvec_into(&cache.xh, &mut cache.ft);
        self.wi.matvec_into(&cache.xh, &mut cache.it);
        self.wc.matvec_into(&cache.xh, &mut cache.ct);
        self.wo.matvec_into(&cache.xh, &mut cache.ot);

        for j in 0..h {
            cache.ft[j] = cache.ft[j].algebraic_add(self.b[F][j]).sigmoid_naive();
            cache.it[j] = cache.it[j].algebraic_add(self.b[I][j]).sigmoid_naive();
            cache.ct[j] = cache.ct[j].algebraic_add(self.b[C][j]).tanh();
            cache.ot[j] = cache.ot[j].algebraic_add(self.b[O][j]).sigmoid_naive();
        }

        for j in 0..h {
            self.c[j] = cache.ft[j]
                .algebraic_mul(cache.c_prev[j])
                .algebraic_add(cache.it[j].algebraic_mul(cache.ct[j]));
        }
        for j in 0..h {
            let tanh_c = self.c[j].tanh();
            self.h[j] = cache.ot[j].algebraic_mul(tanh_c);
            cache.c[j] = tanh_c;
        }

        cache.h.copy_from_slice(&self.h);
    }

    pub fn backward(&mut self, delta: &mut [f32], cache: &mut LSTMCache) {
        let h = self.hidden_size;
        let r = self.input_size + h;

        for j in 0..h {
            delta[j] = delta[j].algebraic_add(self.dh_bptt[j]);
        }

        for i in 0..h {
            self.do_[i] = delta[i]
                .algebraic_mul(cache.c[i])
                .algebraic_mul(cache.ot[i].sigmoid_prime_at());
        }

        for i in 0..h {
            delta[i] = delta[i]
                .algebraic_mul(cache.ot[i])
                .algebraic_mul(cache.c[i].tanh_prime_at())
                .algebraic_add(self.dc_bptt[i]);
        }

        for i in 0..h {
            let dc = delta[i];
            self.df[i] = dc
                .algebraic_mul(cache.c_prev[i])
                .algebraic_mul(cache.ft[i].sigmoid_prime_at());
            self.di[i] = dc
                .algebraic_mul(cache.ct[i])
                .algebraic_mul(cache.it[i].sigmoid_prime_at());
            self.dct[i] = dc
                .algebraic_mul(cache.it[i])
                .algebraic_mul(cache.ct[i].tanh_prime_at());
        }

        let g = &mut self.grads;
        g.wf.matrix().add_outer(&cache.xh, &self.df);
        g.wi.matrix().add_outer(&cache.xh, &self.di);
        g.wc.matrix().add_outer(&cache.xh, &self.dct);
        g.wo.matrix().add_outer(&cache.xh, &self.do_);

        for j in 0..h {
            g.b.matrix()[F][j] += self.df[j];
            g.b.matrix()[I][j] += self.di[j];
            g.b.matrix()[C][j] += self.dct[j];
            g.b.matrix()[O][j] += self.do_[j];
        }

        for i in 0..r {
            cache.dconcat[i] = self.wf[i]
                .dot(&self.df)
                .algebraic_add(self.wi[i].dot(&self.di))
                .algebraic_add(self.wc[i].dot(&self.dct))
                .algebraic_add(self.wo[i].dot(&self.do_));
        }

        self.dh_bptt
            .copy_from_slice(&cache.dconcat[self.input_size..]);
        for i in 0..h {
            self.dc_bptt[i] = delta[i].algebraic_mul(cache.ft[i]);
        }
    }

    pub fn alloc_cache(&self) -> LSTMCache {
        let h = self.hidden_size;
        let r = self.input_size + h;
        LSTMCache {
            input_size: self.input_size,
            xh: vec![0.0; r].into(),
            c_prev: vec![0.0; h].into(),
            ft: vec![0.0; h].into(),
            it: vec![0.0; h].into(),
            ct: vec![0.0; h].into(),
            ot: vec![0.0; h].into(),
            h: vec![0.0; h].into(),
            c: vec![0.0; h].into(),
            dconcat: vec![0.0; r].into(),
        }
    }
}

impl NnLayer for LSTMLayer {
    fn params_mut(&mut self) -> Vec<&mut [f32]> {
        vec![
            self.wf.as_slice_mut(),
            self.wi.as_slice_mut(),
            self.wc.as_slice_mut(),
            self.wo.as_slice_mut(),
            self.b.as_slice_mut(),
            &mut self.h_init,
            &mut self.c_init,
        ]
    }

    //type Cache = LSTMCache;
    fn forward(&mut self, input: &[f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<LSTMCache>()
            .expect("LSTMLayer::forward — expected LSTMCache");
        LSTMLayer::forward(self, input, c);
    }

    fn backward(&mut self, delta: &mut [f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<LSTMCache>()
            .expect("LSTMLayer::backward — expected LSTMCache");
        LSTMLayer::backward(self, delta, c);
    }

    fn layer_tag(&self) -> u8 {
        0
    }

    fn save(&self, w: &mut dyn io::Write) -> io::Result<()> {
        w.write_matrix(&self.wf)?;
        w.write_matrix(&self.wi)?;
        w.write_matrix(&self.wc)?;
        w.write_matrix(&self.wo)?;
        w.write_matrix(&self.b)?;
        w.write_f32_slice(&self.h_init)?;
        w.write_f32_slice(&self.c_init)
    }

    fn make_cache(&self) -> Box<dyn DynCache> {
        Box::new(LSTMLayer::alloc_cache(self))
    }

    fn input_size(&self) -> usize {
        self.input_size
    }
    fn output_size(&self) -> usize {
        self.hidden_size
    }

    fn apply_grads(&mut self, cfg: &AdamCfg) {
        self.grads.wf.apply_to(&mut self.wf, cfg, true);
        self.grads.wi.apply_to(&mut self.wi, cfg, true);
        self.grads.wc.apply_to(&mut self.wc, cfg, true);
        self.grads.wo.apply_to(&mut self.wo, cfg, true);
        // `b` is a bias (stored as a matrix): never decayed.
        self.grads.b.apply_to(&mut self.b, cfg, false);
        self.grads.h_init_grad.apply_to(&mut self.h_init, cfg);
        self.grads.c_init_grad.apply_to(&mut self.c_init, cfg);
    }

    fn clear_grads(&mut self) {
        self.grads.wf.clear();
        self.grads.wi.clear();
        self.grads.wc.clear();
        self.grads.wo.clear();
        self.grads.b.clear();
        self.grads.h_init_grad.clear();
        self.grads.c_init_grad.clear();
    }

    fn reset_state(&mut self) {
        self.c.copy_from_slice(&self.c_init);
        self.h.copy_from_slice(&self.h_init);
    }

    fn reset_bptt_state(&mut self) {
        self.dh_bptt.fill(0.0);
        self.dc_bptt.fill(0.0);
    }

    fn accumulate_init_grad(&mut self) {
        self.grads.h_init_grad.vec().add_in_place(&self.dh_bptt);
        self.grads.c_init_grad.vec().add_in_place(&self.dc_bptt);
    }
}
