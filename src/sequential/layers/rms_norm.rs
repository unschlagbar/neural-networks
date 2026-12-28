// norm.rs — RMSNorm-Wrapper with pre-norm residual connection

use std::{any::Any, io};

use crate::{
    cpu::optim::AdamCfg,
    sequential::layer::{DynCache, NnLayer},
    sequential::grad::GradVec,
    data::bytes::WriteLe,
    tensor::FloatSlice,
};

// Larger than f32::EPSILON to avoid denormal blow-up on near-zero vectors at init.
const EPS: f32 = 1e-6;

pub struct RMSNormCache {
    /// Saved raw input x (residual add + backward).
    pub input: Box<[f32]>,
    /// x̂ = x / rms — reused in the backward pass.
    pub x_hat: Box<[f32]>,
    /// 1 / rms (scalar) — stored to avoid re-sqrt in backward.
    pub inv_rms: f32,
    /// Final output = inner(normed) + x — seen by the next layer.
    pub output: Box<[f32]>,
    /// dL/d(input) of the whole wrapper, written by backward.
    pub dx: Box<[f32]>,
}

impl DynCache for RMSNormCache {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn output(&self) -> &[f32] {
        &self.output
    }
    fn input_grad(&self) -> &[f32] {
        &self.dx
    }
}

pub struct RMSNorm {
    /// Learnable per-element scale (init 1 → wrapper starts as near-identity).
    pub gamma: Box<[f32]>,
    pub grads_gamma: GradVec,
    pub norm_size: usize,
}

impl RMSNorm {
    pub fn new(size: usize) -> Self {
        let n = size;

        Self {
            gamma: vec![1.0; n].into(),
            grads_gamma: GradVec::zeros(n),
            norm_size: n,
        }
    }


    #[inline]
    fn rms_norm(
        input: &[f32],
        gamma: &[f32],
        x_hat: &mut [f32],
        normed: &mut [f32],
        inv_rms: &mut f32,
        n: usize,
    ) {
        let ss = input.sum_sq();
        let rms = (ss / n as f32 + EPS).sqrt();
        *inv_rms = 1.0 / rms;
        for i in 0..n {
            x_hat[i] = input[i].algebraic_mul(*inv_rms);
            normed[i] = gamma[i].algebraic_mul(x_hat[i]);
        }
    }

    pub fn from_loaded(size: usize, gamma: Box<[f32]>) -> Self {
        Self {
            gamma,
            grads_gamma: GradVec::zeros(size),
            norm_size: size,
        }
    }

    /// Allokiert einen passenden Cache ohne Boxing.
    pub fn alloc_cache(&self) -> RMSNormCache {
        let n = self.norm_size;
        RMSNormCache {
            input: vec![0.0; n].into(),
            x_hat: vec![0.0; n].into(),
            inv_rms: 0.0,
            output: vec![0.0; n].into(),
            dx: vec![0.0; n].into(),
        }
    }

    /// Forward mit konkretem Cache — kein dyn-Overhead.
    pub fn forward_into(&mut self, input: &[f32], cache: &mut RMSNormCache) {
        cache.input.copy_from_slice(input);
        Self::rms_norm(
            input,
            &self.gamma,
            &mut cache.x_hat,
            &mut cache.output,
            &mut cache.inv_rms,
            self.norm_size,
        );
    }

    /// Backward mit konkretem Cache.
    pub fn backward_into(&mut self, delta: &[f32], cache: &mut RMSNormCache) {
        let n = self.norm_size;
        let irms = cache.inv_rms;
        let mut s: f32 = 0.0;

        let gamma_grads = self.grads_gamma.vec();
        for i in 0..n {
            gamma_grads[i] = gamma_grads[i].algebraic_add(delta[i].algebraic_mul(cache.x_hat[i]));
            s = s.algebraic_add(self.gamma[i].algebraic_mul(delta[i]).algebraic_mul(cache.x_hat[i]));
        }
        let s_n = s / n as f32;
        for i in 0..n {
            cache.dx[i] = self.gamma[i]
                .algebraic_mul(delta[i])
                .algebraic_sub(cache.x_hat[i].algebraic_mul(s_n))
                .algebraic_mul(irms);
        }
    }

}

impl NnLayer for RMSNorm {
    fn params_mut(&mut self) -> Vec<&mut [f32]> {
        vec![&mut self.gamma]
    }

    //type Cache = RMSNormCache;
    fn forward(&mut self, input: &[f32], cache: &mut dyn DynCache) {
        let c = cache.as_any_mut().downcast_mut::<RMSNormCache>().unwrap();

        c.input.copy_from_slice(input);

        Self::rms_norm(
            input,
            &self.gamma,
            &mut c.x_hat,
            &mut c.output,
            &mut c.inv_rms,
            self.norm_size,
        );
    }

    fn forward_sample(&mut self, input: &[f32], cache: &mut dyn DynCache) {
        self.forward(input, cache);
    }

    fn backward(&mut self, delta: &mut [f32], cache: &mut dyn DynCache) {
        let c = cache.as_any_mut().downcast_mut::<RMSNormCache>().unwrap();

        c.dx.copy_from_slice(delta);
        let d_normed = &mut c.dx;

        let n = self.norm_size;
        let inv_rms = c.inv_rms;

        // Steps 3+4: accumulate S and gamma gradient in one pass.
        let gg = self.grads_gamma.vec();
        let mut s: f32 = 0.0;
        for i in 0..n {
            gg[i] = gg[i].algebraic_add(d_normed[i].algebraic_mul(c.x_hat[i]));
            s = s.algebraic_add(self.gamma[i].algebraic_mul(d_normed[i]).algebraic_mul(c.x_hat[i]));
        }
        let s_over_n = s / n as f32;

        for i in 0..n {
            d_normed[i] = self.gamma[i]
                .algebraic_mul(d_normed[i])
                .algebraic_sub(c.x_hat[i].algebraic_mul(s_over_n))
                .algebraic_mul(inv_rms);
        }
    }

    fn layer_tag(&self) -> u8 {
        9
    }

    fn save(&self, w: &mut dyn io::Write) -> io::Result<()> {
        w.write_f32_slice(&self.gamma)
    }

    fn make_cache(&self) -> Box<dyn DynCache> {
        let n = self.norm_size;
        Box::new(RMSNormCache {
            input: vec![0.0; n].into(),
            x_hat: vec![0.0; n].into(),
            inv_rms: 0.0,
            output: vec![0.0; n].into(),
            dx: vec![0.0; n].into(),
        })
    }

    fn input_size(&self) -> usize {
        self.norm_size
    }
    fn output_size(&self) -> usize {
        self.norm_size
    }

    fn apply_grads(&mut self, cfg: &AdamCfg) {
        // Norm scale (gamma): never weight-decayed.
        self.grads_gamma.apply_to(&mut self.gamma, cfg);
    }
    fn clear_grads(&mut self) {
        self.grads_gamma.clear();
    }

}
