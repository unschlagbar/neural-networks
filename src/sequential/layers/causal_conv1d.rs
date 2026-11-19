// Causal depthwise conv1d with Swish activation, as used in the xLSTM paper.

use std::{any::Any, io};

use iron_oxide::collections::Matrix;

use super::add_vec_in_place;
use crate::{
    sequential::layer::{DynCache, NnLayer},
    sequential::optim::{GradMatrix, GradVec},
    bytes,
};

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub struct CausalConv1dCache {
    /// Snapshot of the K inputs used this timestep: slot 0 = x[t], slot k = x[t-k].
    /// Layout: inputs[k * channels + c].
    pub inputs: Box<[f32]>, // kernel_size * channels
    pub pre_swish: Box<[f32]>, // channels
    pub output: Box<[f32]>,    // channels
    pub dx: Box<[f32]>,        // channels
}

impl DynCache for CausalConv1dCache {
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

pub struct CausalConv1dLayer {
    pub channels: usize,
    pub kernel_size: usize,

    /// weights[k, c]: kernel offset k (0 = current step, 1 = one step back, …),
    /// channel c. Row k lines up with `CausalConv1dCache::inputs` slot k, so
    /// every loop runs over contiguous channels and vectorizes. Saved files use
    /// the transposed `[channels, kernel_size]` layout.
    pub weights: Matrix,
    pub bias: Box<[f32]>, // channels

    /// Causal ring buffer.  ring[pos * channels + c] = input[c] at ring slot pos.
    ring: Box<[f32]>,
    ring_pos: usize,

    /// BPTT gradient buffer.  dx_bptt[k * channels + c] = gradient contribution
    /// for the input that is (k+1) timesteps back, accumulated from future backward steps.
    /// Size: (kernel_size - 1) * channels.
    dx_bptt: Box<[f32]>,

    pub dw: GradMatrix,
    pub db: GradVec,
    d_pre: Box<[f32]>, // scratch — pre-swish gradient for the current backward step
}

impl CausalConv1dLayer {
    pub fn new(channels: usize, kernel_size: usize) -> Self {
        assert!(kernel_size >= 1, "kernel_size must be >= 1");
        let scale = (1.0 / kernel_size as f32).sqrt();
        let bptt_slots = kernel_size.saturating_sub(1);
        Self {
            channels,
            kernel_size,
            weights: Matrix::random(kernel_size, channels, scale),
            bias: vec![0.0; channels].into(),
            ring: vec![0.0; kernel_size * channels].into(),
            ring_pos: 0,
            dx_bptt: vec![0.0; bptt_slots * channels].into(),
            dw: GradMatrix::zeros(kernel_size, channels),
            db: GradVec::zeros(channels),
            d_pre: vec![0.0; channels].into(),
        }
    }

    /// `weights` in the saved `[channels, kernel_size]` layout.
    pub fn from_loaded(
        channels: usize,
        kernel_size: usize,
        weights: Matrix,
        bias: Box<[f32]>,
    ) -> Self {
        let bptt_slots = kernel_size.saturating_sub(1);
        assert_eq!(
            (weights.rows(), weights.cols()),
            (channels, kernel_size),
            "conv weights must be [channels, kernel_size]"
        );
        Self {
            channels,
            kernel_size,
            weights: weights.transpose(),
            bias,
            ring: vec![0.0; kernel_size * channels].into(),
            ring_pos: 0,
            dx_bptt: vec![0.0; bptt_slots * channels].into(),
            dw: GradMatrix::zeros(kernel_size, channels),
            db: GradVec::zeros(channels),
            d_pre: vec![0.0; channels].into(),
        }
    }

    pub fn forward(&mut self, input: &[f32], cache: &mut CausalConv1dCache) {
        let c = self.channels;
        let k = self.kernel_size;
        let pos = self.ring_pos;

        // Write current input into ring buffer.
        self.ring[pos * c..pos * c + c].copy_from_slice(input);

        // Snapshot K most-recent inputs into the cache (k=0 = most recent, k=K-1 = oldest).
        for ki in 0..k {
            let ring_idx = (pos + k - ki) % k;
            cache.inputs[ki * c..ki * c + c]
                .copy_from_slice(&self.ring[ring_idx * c..ring_idx * c + c]);
        }

        // Depthwise conv: pre = bias + Σ_k w[k] ⊙ x[t-k], one contiguous
        // channel sweep per tap.
        let pre = &mut cache.pre_swish;
        pre.copy_from_slice(&self.bias);
        for (w_k, x_k) in self.weights.as_slice().chunks_exact(c).zip(cache.inputs.chunks_exact(c)) {
            for ((p, &wv), &xv) in pre.iter_mut().zip(w_k).zip(x_k) {
                *p = p.algebraic_add(wv.algebraic_mul(xv));
            }
        }
        for (y, &z) in cache.output.iter_mut().zip(pre.iter()) {
            *y = z * sigmoid(z);
        }

        self.ring_pos = (pos + 1) % k;
    }

    pub fn backward(&mut self, delta: &mut [f32], cache: &mut CausalConv1dCache) {
        let c = self.channels;
        let w = self.weights.as_slice();
        let d_pre = &mut self.d_pre;

        // Swish gradient: d/dz [z·σ(z)] = σ(z)·(1 + z·(1 − σ(z)))
        for ((dp, &d), &z) in d_pre.iter_mut().zip(delta.iter()).zip(cache.pre_swish.iter()) {
            let s = sigmoid(z);
            *dp = d * s * (1.0 + z * (1.0 - s));
        }

        // db += d_pre;  dw[k] += d_pre ⊙ x[t-k].
        add_vec_in_place(self.db.vec(), d_pre);
        let dw = self.dw.matrix().as_slice_mut();
        for (dw_k, x_k) in dw.chunks_exact_mut(c).zip(cache.inputs.chunks_exact(c)) {
            for ((g, &dp), &xv) in dw_k.iter_mut().zip(d_pre.iter()).zip(x_k) {
                *g = g.algebraic_add(dp.algebraic_mul(xv));
            }
        }

        // x[t] feeds this step through tap 0 and the K−1 later steps through
        // taps 1.., whose share is waiting in dx_bptt slot 0.
        let (w0, w_rest) = w.split_at(c);
        let bptt = &mut self.dx_bptt;
        if bptt.is_empty() {
            for ((dx, &dp), &wv) in cache.dx.iter_mut().zip(d_pre.iter()).zip(w0) {
                *dx = dp.algebraic_mul(wv);
            }
            return;
        }
        for (((dx, &dp), &wv), &b) in cache.dx.iter_mut().zip(d_pre.iter()).zip(w0).zip(&bptt[..c]) {
            *dx = dp.algebraic_mul(wv).algebraic_add(b);
        }

        // Shift every slot one step closer, then add this step's share for the
        // inputs 1..K−1 steps back: slot j gets d_pre ⊙ w[j+1].
        bptt.copy_within(c.., 0);
        let last = bptt.len() - c;
        bptt[last..].fill(0.0);
        for (b_j, w_j) in bptt.chunks_exact_mut(c).zip(w_rest.chunks_exact(c)) {
            for ((b, &dp), &wv) in b_j.iter_mut().zip(d_pre.iter()).zip(w_j) {
                *b = b.algebraic_add(dp.algebraic_mul(wv));
            }
        }
    }
}

impl NnLayer for CausalConv1dLayer {
    fn params_mut(&mut self) -> Vec<&mut [f32]> {
        vec![self.weights.as_slice_mut(), &mut self.bias]
    }

    fn forward(&mut self, input: &[f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<CausalConv1dCache>()
            .expect("CausalConv1dLayer::forward — expected CausalConv1dCache");
        CausalConv1dLayer::forward(self, input, c);
    }

    fn backward(&mut self, delta: &mut [f32], cache: &mut dyn DynCache) {
        let c = cache
            .as_any_mut()
            .downcast_mut::<CausalConv1dCache>()
            .expect("CausalConv1dLayer::backward — expected CausalConv1dCache");
        CausalConv1dLayer::backward(self, delta, c);
    }

    fn layer_tag(&self) -> u8 {
        15
    }

    fn save(&self, w: &mut dyn io::Write) -> io::Result<()> {
        bytes::write_u32(w, self.kernel_size as u32)?;
        bytes::write_matrix(w, &self.weights.transpose())?;
        bytes::write_f32_slice(w, &self.bias)
    }

    fn make_cache(&self) -> Box<dyn DynCache> {
        Box::new(CausalConv1dCache {
            inputs: vec![0.0; self.kernel_size * self.channels].into(),
            pre_swish: vec![0.0; self.channels].into(),
            output: vec![0.0; self.channels].into(),
            dx: vec![0.0; self.channels].into(),
        })
    }

    fn input_size(&self) -> usize {
        self.channels
    }

    fn output_size(&self) -> usize {
        self.channels
    }

    fn apply_grads(&mut self, lr: f32, weight_decay: f32) {
        self.dw.clip();
        self.db.clip();
        self.dw.apply_to(&mut self.weights, lr, weight_decay);
        self.db.apply_to(&mut self.bias, lr);
    }

    fn clear_grads(&mut self) {
        self.dw.clear();
        self.db.clear();
    }

    fn reset_state(&mut self) {
        self.ring.fill(0.0);
        self.ring_pos = 0;
    }

    fn reset_bptt_state(&mut self) {
        self.dx_bptt.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::random_range;

    fn swish(z: f32) -> f32 {
        z * sigmoid(z)
    }

    fn swish_grad(z: f32) -> f32 {
        let s = sigmoid(z);
        s * (1.0 + z * (1.0 - s))
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-4 * (1.0 + a.abs().max(b.abs()))
    }

    /// Runs T steps forward and back through the layer and checks every
    /// output and gradient against the conv written out from its definition.
    fn check(channels: usize, kernel: usize, steps: usize) {
        let mut layer = CausalConv1dLayer::new(channels, kernel);
        layer.bias.iter_mut().for_each(|b| *b = random_range(-0.5..0.5));
        let w = |k: usize, c: usize, l: &CausalConv1dLayer| l.weights[(k, c)];
        let xs: Vec<Vec<f32>> = (0..steps)
            .map(|_| (0..channels).map(|_| random_range(-1.0..1.0)).collect())
            .collect();
        let deltas: Vec<Vec<f32>> = (0..steps)
            .map(|_| (0..channels).map(|_| random_range(-1.0..1.0)).collect())
            .collect();
        let x = |t: isize, c: usize| if t < 0 { 0.0 } else { xs[t as usize][c] };

        let mut caches: Vec<CausalConv1dCache> = (0..steps)
            .map(|_| CausalConv1dCache {
                inputs: vec![0.0; kernel * channels].into(),
                pre_swish: vec![0.0; channels].into(),
                output: vec![0.0; channels].into(),
                dx: vec![0.0; channels].into(),
            })
            .collect();
        for (t, cache) in caches.iter_mut().enumerate() {
            layer.forward(&xs[t], cache);
        }
        for t in (0..steps).rev() {
            let mut d = deltas[t].clone();
            layer.backward(&mut d, &mut caches[t]);
        }

        let z: Vec<Vec<f32>> = (0..steps)
            .map(|t| {
                (0..channels)
                    .map(|c| {
                        layer.bias[c]
                            + (0..kernel)
                                .map(|k| w(k, c, &layer) * x(t as isize - k as isize, c))
                                .sum::<f32>()
                    })
                    .collect()
            })
            .collect();
        let d_pre = |t: usize, c: usize| deltas[t][c] * swish_grad(z[t][c]);

        for t in 0..steps {
            for c in 0..channels {
                assert!(close(caches[t].output[c], swish(z[t][c])), "y[{t}][{c}]");
                let dx: f32 = (0..kernel)
                    .filter(|k| t + k < steps)
                    .map(|k| d_pre(t + k, c) * w(k, c, &layer))
                    .sum();
                assert!(close(caches[t].dx[c], dx), "dx[{t}][{c}]: {} vs {dx}", caches[t].dx[c]);
            }
        }
        for c in 0..channels {
            let db: f32 = (0..steps).map(|t| d_pre(t, c)).sum();
            assert!(close(layer.db.vec()[c], db), "db[{c}]");
            for k in 0..kernel {
                let dw: f32 = (0..steps).map(|t| d_pre(t, c) * x(t as isize - k as isize, c)).sum();
                assert!(close(layer.dw.matrix()[(k, c)], dw), "dw[{k}][{c}]");
            }
        }
    }

    #[test]
    fn matches_the_definition() {
        for (channels, kernel) in [(1, 1), (7, 1), (7, 2), (13, 5), (128, 5)] {
            check(channels, kernel, 11);
        }
    }

    #[test]
    fn save_load_keeps_weights_and_file_layout() {
        let layer = CausalConv1dLayer::new(6, 3);
        let mut buf = Vec::new();
        NnLayer::save(&layer, &mut buf).unwrap();
        let mut r = buf.as_slice();
        assert_eq!(bytes::read_u32(&mut r).unwrap(), 3);
        let saved = bytes::read_matrix(&mut r).unwrap();
        assert_eq!((saved.rows(), saved.cols()), (6, 3), "file stays [channels, kernel]");
        assert_eq!(saved[(4, 2)], layer.weights[(2, 4)]);
        let loaded = CausalConv1dLayer::from_loaded(6, 3, saved, bytes::read_f32_vec(&mut r).unwrap().into());
        assert_eq!(loaded.weights.as_slice(), layer.weights.as_slice());
    }
}
