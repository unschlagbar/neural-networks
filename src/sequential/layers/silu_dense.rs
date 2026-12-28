use std::any::Any;

use iron_oxide::collections::Matrix;
use rand::random_range;

use crate::data::bytes::WriteLe;
use crate::{
    cpu::optim::AdamCfg,
    sequential::layer::{DynCache, NnLayer},
    sequential::layers::{MatrixOps, SliceOps},
    sequential::grad::{GradMatrix, GradVec},
    tensor::FloatSlice,
};
use crate::tensor::activation::Activation;

pub struct SiluDenseCache {
    /// Saved input (for ∂L/∂W = x · δᵀ).
    pub input: Box<[f32]>,
    /// Pre-activation z = Wx + b — needed in backward for silu'(z).
    pub pre_activation: Box<[f32]>,
    /// Post-activation output y = silu(z) = z · σ(z).
    pub output: Box<[f32]>,
    /// dL/d(input).
    pub dx: Box<[f32]>,
}

impl SiluDenseCache {
    pub fn new(input_size: usize, output_size: usize) -> Self {
        Self {
            input: vec![0.0; input_size].into(),
            pre_activation: vec![0.0; output_size].into(),
            output: vec![0.0; output_size].into(),
            dx: vec![0.0; input_size].into(),
        }
    }
}

impl DynCache for SiluDenseCache {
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

pub struct SiluDenseGrads {
    pub weights: GradMatrix,
    pub biases: GradVec,
}

impl SiluDenseGrads {
    pub fn zeros(input_size: usize, output_size: usize) -> Self {
        Self {
            weights: GradMatrix::zeros(input_size, output_size),
            biases: GradVec::zeros(output_size),
        }
    }
}

pub struct SiluDenseLayer {
    pub weights: Matrix,
    pub biases: Box<[f32]>,
    /// Gradient accumulators — cleared per batch, applied in `apply_grads`.
    pub grads: SiluDenseGrads,
}

impl SiluDenseLayer {
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        // Glorot-like initialisation (identical to DenseLayer::new)
        let scale = (6.0 / (input_size as f32 + hidden_size as f32)).sqrt();
        let weights = Matrix::random(input_size, hidden_size, scale);
        let biases = (0..hidden_size).map(|_| random_range(-0.5..0.5)).collect();
        Self {
            weights,
            biases,
            grads: SiluDenseGrads::zeros(input_size, hidden_size),
        }
    }

    pub fn from_loaded(
        input_size: usize,
        output_size: usize,
        weights: Matrix,
        biases: Box<[f32]>,
    ) -> Self {
        debug_assert_eq!(weights.rows(), input_size);
        debug_assert_eq!(weights.cols(), output_size);
        debug_assert_eq!(biases.len(), output_size);

        Self {
            weights,
            biases,
            grads: SiluDenseGrads::zeros(input_size, output_size),
        }
    }

    /// matmul + bias into a pre-allocated buffer.
    #[inline]
    fn matmul_add_bias(&self, input: &[f32], out: &mut [f32]) {
        out.copy_from_slice(&self.biases);
        self.weights.matvec_acc(input, out);
    }

    /// Forward: z = Wx + b → y = silu(z).
    pub fn forward(&self, input: &[f32], cache: &mut SiluDenseCache) {
        cache.input.copy_from_slice(input);
        self.matmul_add_bias(input, &mut cache.pre_activation);

        // y = z · σ(z)
        for (y, &z) in cache.output.iter_mut().zip(&cache.pre_activation) {
            *y = z.silu_fast();
        }
    }

    /// `delta` (dL/d output) is multiplied in place by silu'(z):
    ///     silu'(z) = σ(z) · (1 + z · (1 − σ(z)))
    pub fn backward(&mut self, delta: &mut [f32], cache: &mut SiluDenseCache) {
        for (d, &z) in delta.iter_mut().zip(cache.pre_activation.iter()) {
            *d = d.algebraic_mul(z.silu_prime_fast());
        }

        self.grads.weights.matrix().add_outer(&cache.input, delta);
        self.grads.biases.vec().add_in_place(delta);

        for (i, dx) in cache.dx.iter_mut().enumerate() {
            *dx = delta.dot(&self.weights[i]);
        }
    }

    pub fn input_size(&self) -> usize {
        self.weights.rows()
    }
    pub fn output_size(&self) -> usize {
        self.weights.cols()
    }
}

impl NnLayer for SiluDenseLayer {
    fn params_mut(&mut self) -> Vec<&mut [f32]> {
        vec![self.weights.as_slice_mut(), &mut self.biases]
    }

    //type Cache = SiluDenseCache;
    fn forward(&mut self, input: &[f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<SiluDenseCache>()
            .expect("SiluDenseLayer::forward — expected SiluDenseCache");
        SiluDenseLayer::forward(self, input, c);
    }

    fn backward(&mut self, delta: &mut [f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<SiluDenseCache>()
            .expect("SiluDenseLayer::backward — expected SiluDenseCache");
        SiluDenseLayer::backward(self, delta, c);
    }

    fn layer_tag(&self) -> u8 {
        10
    }

    fn save(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_matrix(&self.weights)?;
        w.write_f32_slice(&self.biases)?;
        Ok(())
    }

    fn make_cache(&self) -> Box<dyn DynCache> {
        Box::new(SiluDenseCache::new(self.input_size(), self.output_size()))
    }

    fn input_size(&self) -> usize {
        self.weights.rows()
    }
    fn output_size(&self) -> usize {
        self.weights.cols()
    }

    fn apply_grads(&mut self, cfg: &AdamCfg) {
        self.grads
            .weights
            .apply_to(&mut self.weights, cfg, true);
        self.grads.biases.apply_to(&mut self.biases, cfg);
    }

    fn clear_grads(&mut self) {
        self.grads.weights.clear();
        self.grads.biases.clear();
    }
}

#[cfg(test)]
#[path = "../../tests/sequential/layers/silu_dense.rs"]
mod tests;
