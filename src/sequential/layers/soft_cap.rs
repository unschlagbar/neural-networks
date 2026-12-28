// Logit soft-capping (xLSTM-7B / Gemma-2 style): `cap · tanh(z / cap)`.

use std::{any::Any, io};

use crate::{
    cpu::optim::AdamCfg,
    sequential::layer::{DynCache, NnLayer},
    data::bytes::WriteLe,
    tensor::activation::Activation,
};

pub struct SoftCapCache {
    /// Capped output fed to the next layer / the softmax.
    pub output: Vec<f32>,
    /// dL/d(input) = delta · (1 − (output/cap)²) — written during backward.
    pub dx: Vec<f32>,
}

impl SoftCapCache {
    pub fn new(size: usize) -> Self {
        Self {
            output: vec![0.0; size],
            dx: vec![0.0; size],
        }
    }
}

impl DynCache for SoftCapCache {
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

pub struct SoftCapLayer {
    pub size: usize,
    pub cap: f32,
}

impl SoftCapLayer {
    pub fn new(size: usize, cap: f32) -> Self {
        assert!(cap > 0.0, "SoftCap cap must be positive");
        Self { size, cap }
    }
}

impl NnLayer for SoftCapLayer {
    fn params_mut(&mut self) -> Vec<&mut [f32]> {
        Vec::new()
    }

    fn forward(&mut self, input: &[f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<SoftCapCache>()
            .expect("SoftCapLayer::forward — expected SoftCapCache");
        for i in 0..self.size {
            c.output[i] = self.cap.algebraic_mul(input[i].algebraic_div(self.cap).tanh());
        }
    }

    fn backward(&mut self, delta: &mut [f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<SoftCapCache>()
            .expect("SoftCapLayer::backward — expected SoftCapCache");
        // d/dx (cap · tanh(x/cap)) = 1 − tanh²(x/cap) = 1 − (y/cap)²
        for i in 0..self.size {
            let t = c.output[i].algebraic_div(self.cap);
            c.dx[i] = delta[i].algebraic_mul(t.tanh_prime_at());
        }
    }

    fn layer_tag(&self) -> u8 {
        17
    }

    fn save(&self, w: &mut dyn io::Write) -> io::Result<()> {
        w.write_f32(self.cap)?;
        Ok(())
    }

    fn make_cache(&self) -> Box<dyn DynCache> {
        Box::new(SoftCapCache::new(self.size))
    }

    fn input_size(&self) -> usize {
        self.size
    }
    fn output_size(&self) -> usize {
        self.size
    }

    // No learnable parameters — all gradient ops are no-ops.
    fn apply_grads(&mut self, _cfg: &AdamCfg) {}
    fn clear_grads(&mut self) {}
}

#[cfg(test)]
#[path = "../../tests/sequential/layers/soft_cap.rs"]
mod tests;
