use std::any::Any;

use iron_oxide::collections::Matrix;

use crate::data::bytes::WriteLe;
use crate::tensor::activation::Activation;
use crate::{
    cpu::optim::AdamCfg,
    sequential::grad::{GradMatrix, GradVec},
    sequential::layer::{DynCache, NnLayer},
    sequential::layers::{MatrixOps, SliceOps},
    tensor::FloatSlice,
};

/// `y = silu(Wg·x + bg) ⊙ (Wv·x + bv)` (Shazeer, arXiv 2002.05202) without the
/// down projection: the next layer's input weights already are one.
pub struct SwiGluLayer {
    /// `[input, 2·hidden]`: the gate's columns, then the value's, so one
    /// matvec computes both.
    pub weights: Matrix,
    /// The gate's biases, then the value's.
    pub biases: Box<[f32]>,
    pub grads: SwiGluGrads,
    /// dL/d(gate | value) of the step being back-propagated.
    d_pre: Box<[f32]>,
}

pub struct SwiGluCache {
    pub input: Box<[f32]>,
    /// Gate then value pre-activations.
    pub pre: Box<[f32]>,
    pub output: Box<[f32]>,
    pub dx: Box<[f32]>,
}

pub struct SwiGluGrads {
    pub weights: GradMatrix,
    pub biases: GradVec,
}

impl SwiGluCache {
    pub fn new(input_size: usize, hidden: usize) -> Self {
        Self {
            input: vec![0.0; input_size].into(),
            pre: vec![0.0; 2 * hidden].into(),
            output: vec![0.0; hidden].into(),
            dx: vec![0.0; input_size].into(),
        }
    }
}

impl DynCache for SwiGluCache {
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

impl SwiGluLayer {
    pub fn new(input_size: usize, hidden: usize) -> Self {
        let scale = (6.0 / (input_size + hidden) as f32).sqrt();
        Self::from_loaded(
            input_size,
            hidden,
            Matrix::random(input_size, 2 * hidden, scale),
            vec![0.0; 2 * hidden].into(),
        )
    }

    pub fn from_loaded(input_size: usize, hidden: usize, weights: Matrix, biases: Box<[f32]>) -> Self {
        assert_eq!(weights.rows(), input_size, "SwiGLU weight rows");
        assert_eq!(weights.cols(), 2 * hidden, "SwiGLU weight cols");
        assert_eq!(biases.len(), 2 * hidden, "SwiGLU bias length");
        Self {
            weights,
            biases,
            grads: SwiGluGrads {
                weights: GradMatrix::zeros(input_size, 2 * hidden),
                biases: GradVec::zeros(2 * hidden),
            },
            d_pre: vec![0.0; 2 * hidden].into(),
        }
    }

    fn hidden(&self) -> usize {
        self.biases.len() / 2
    }

    pub fn forward(&self, input: &[f32], cache: &mut SwiGluCache) {
        cache.input.copy_from_slice(input);
        cache.pre.copy_from_slice(&self.biases);
        self.weights.matvec_acc(input, &mut cache.pre);
        let (gate, value) = cache.pre.split_at(self.hidden());
        for ((y, &g), &v) in cache.output.iter_mut().zip(gate).zip(value) {
            *y = g.silu_fast().algebraic_mul(v);
        }
    }

    /// dg = δ·v·silu'(g), dv = δ·silu(g).
    pub fn backward(&mut self, delta: &[f32], cache: &mut SwiGluCache) {
        let h = self.hidden();
        let (gate, value) = cache.pre.split_at(h);
        let (dg, dv) = self.d_pre.split_at_mut(h);
        for ((((dg, dv), &d), &g), &v) in dg.iter_mut().zip(dv).zip(delta).zip(gate).zip(value) {
            *dg = d.algebraic_mul(v).algebraic_mul(g.silu_prime_fast());
            *dv = d.algebraic_mul(g.silu_fast());
        }

        self.grads.weights.matrix().add_outer(&cache.input, &self.d_pre);
        self.grads.biases.vec().add_in_place(&self.d_pre);
        for (i, dx) in cache.dx.iter_mut().enumerate() {
            *dx = self.d_pre.dot(&self.weights[i]);
        }
    }
}

impl NnLayer for SwiGluLayer {
    fn forward(&mut self, input: &[f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<SwiGluCache>()
            .expect("SwiGluLayer::forward — expected SwiGluCache");
        SwiGluLayer::forward(self, input, c);
    }

    fn backward(&mut self, delta: &mut [f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<SwiGluCache>()
            .expect("SwiGluLayer::backward — expected SwiGluCache");
        SwiGluLayer::backward(self, delta, c);
    }

    fn layer_tag(&self) -> u8 {
        18
    }

    fn save(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_matrix(&self.weights)?;
        w.write_f32_slice(&self.biases)
    }

    fn make_cache(&self) -> Box<dyn DynCache> {
        Box::new(SwiGluCache::new(self.input_size(), self.hidden()))
    }

    fn input_size(&self) -> usize {
        self.weights.rows()
    }
    fn output_size(&self) -> usize {
        self.hidden()
    }

    fn apply_grads(&mut self, cfg: &AdamCfg) {
        self.grads.weights.apply_to(&mut self.weights, cfg, true);
        self.grads.biases.apply_to(&mut self.biases, cfg);
    }

    /// The biases as two `hidden`-long tensors, so per-output code (the i8
    /// round trip) sees them as vectors, not as a matrix.
    fn params_mut(&mut self) -> Vec<&mut [f32]> {
        let h = self.hidden();
        let (bg, bv) = self.biases.split_at_mut(h);
        vec![self.weights.as_slice_mut(), bg, bv]
    }

    fn clear_grads(&mut self) {
        self.grads.weights.clear();
        self.grads.biases.clear();
    }
}

#[cfg(test)]
#[path = "../../tests/sequential/layers/swiglu.rs"]
mod tests;
