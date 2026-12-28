//! The per-step generator: a residual SwiGLU MLP that predicts the
//! flow-matching velocity of one patch from the noisy patch `x_t`, the flow
//! time `t` and the stack's output `c` (rectified flow, `x_t = (1 − t)·x₀ +
//! t·x₁`, target `x₁ − x₀`).

use crate::gpu::arena::{ParamSlot, TrainingCache};
use crate::gpu::{GTensor, Gpu, linear::Linear, rms_norm::RmsNorm};

struct Layer {
    norm: RmsNorm,
    gate: Linear,
    value: Linear,
    down: Linear,
}

/// What a layer's forward keeps for its backward.
struct LayerSaved {
    normed: GTensor<f32>,
    gate_pre: GTensor<f32>,
    value: GTensor<f32>,
}

pub struct FlowHead {
    pub patch: usize,
    pub width: usize,
    pub up: usize,
    pub time_feats: usize,
    lin_x: Linear,
    lin_c: Linear,
    lin_t: Linear,
    layers: Vec<Layer>,
    out_norm: RmsNorm,
    out: Linear,
    saved: Vec<LayerSaved>,
    out_normed: Option<GTensor<f32>>,
}

impl FlowHead {
    pub fn new(gpu: &Gpu, cond: usize, patch: usize, width: usize, up: usize, layers: usize, time_feats: usize) -> Self {
        let mut out = Linear::new_rand(gpu, width, patch);
        // A small first velocity keeps the first steps from swamping the stack.
        let host = out.params_mut()[0].to_host(gpu);
        let scaled: Vec<f32> = host.data.iter().map(|w| w * 0.1).collect();
        out.params_mut()[0].copy_from_host(gpu, &scaled);
        out.restage(gpu);
        Self {
            patch,
            width,
            up,
            time_feats,
            lin_x: Linear::new_rand(gpu, patch, width),
            lin_c: Linear::new_rand(gpu, cond, width),
            lin_t: Linear::new_rand(gpu, time_feats, width),
            layers: (0..layers)
                .map(|_| Layer {
                    norm: RmsNorm::new(gpu, width),
                    gate: Linear::new_rand(gpu, width, up),
                    value: Linear::new_rand(gpu, width, up),
                    down: Linear::new_rand(gpu, up, width),
                })
                .collect(),
            out_norm: RmsNorm::new(gpu, width),
            out,
            saved: Vec::new(),
            out_normed: None,
        }
    }

    /// The velocity `[n, patch]` at `x_t` `[n, patch]`, time features `time`
    /// `[n, time_feats]` and condition `c` `[n, cond]`. Saves what
    /// [`backward`](Self::backward) reads.
    pub fn forward(&mut self, gpu: &Gpu, c: &GTensor<f32>, x_t: &GTensor<f32>, time: &GTensor<f32>) -> GTensor<f32> {
        let n = c.rows();
        let w = self.width;
        let mut u = GTensor::uninit(gpu, &[n, w]);
        self.lin_c.forward(gpu, c, &mut u);
        let mut part = GTensor::uninit(gpu, &[n, w]);
        self.lin_x.forward(gpu, x_t, &mut part);
        gpu.elem().add_assign(&mut u, &part);
        self.lin_t.forward(gpu, time, &mut part);
        gpu.elem().add_assign(&mut u, &part);

        self.saved.clear();
        for layer in self.layers.iter_mut() {
            let mut normed = GTensor::uninit(gpu, &[n, w]);
            layer.norm.forward(gpu, &u, &mut normed);
            let mut gate_pre = GTensor::uninit(gpu, &[n, self.up]);
            layer.gate.forward(gpu, &normed, &mut gate_pre);
            let mut value = GTensor::uninit(gpu, &[n, self.up]);
            layer.value.forward(gpu, &normed, &mut value);
            let mixed = gpu.swiglu().forward(&gate_pre, &value);
            layer.down.forward(gpu, &mixed, &mut part);
            gpu.elem().add_assign(&mut u, &part);
            self.saved.push(LayerSaved {
                normed,
                gate_pre,
                value,
            });
        }
        let mut normed = GTensor::uninit(gpu, &[n, w]);
        self.out_norm.forward(gpu, &u, &mut normed);
        let mut v = GTensor::uninit(gpu, &[n, self.patch]);
        self.out.forward(gpu, &normed, &mut v);
        self.out_normed = Some(normed);
        v
    }

    /// Backward of the last forward from `dv` `[n, patch]`: accumulates every
    /// gradient and returns the condition's, `[n, cond]`. The noisy patch and
    /// the time are data; their gradients are dropped.
    pub fn backward(&mut self, gpu: &Gpu, dv: &GTensor<f32>, cache: &TrainingCache) -> GTensor<f32> {
        let n = dv.rows();
        let w = self.width;
        let normed = self.out_normed.take().expect("FlowHead::backward without a forward");
        let mut d_normed = GTensor::uninit(gpu, &[n, w]);
        self.out.backward(gpu, dv, &mut d_normed, cache);
        let mut du = GTensor::uninit(gpu, &[n, w]);
        self.out_norm.backward(gpu, &d_normed, &normed, &mut du, cache);

        let saved = std::mem::take(&mut self.saved);
        for (layer, s) in self.layers.iter_mut().zip(saved).rev() {
            let mut d_mixed = GTensor::uninit(gpu, &[n, self.up]);
            layer.down.backward(gpu, &du, &mut d_mixed, cache);
            let (d_gate, d_value) = gpu.swiglu().backward(&d_mixed, &s.value, &s.gate_pre);
            let mut d_n = GTensor::uninit(gpu, &[n, w]);
            layer.gate.backward(gpu, &d_gate, &mut d_n, cache);
            let mut d_n2 = GTensor::uninit(gpu, &[n, w]);
            layer.value.backward(gpu, &d_value, &mut d_n2, cache);
            gpu.elem().add_assign(&mut d_n, &d_n2);
            layer.norm.backward(gpu, &d_n, &s.normed, &mut d_n2, cache);
            gpu.elem().add_assign(&mut du, &d_n2);
        }
        let mut dc = GTensor::uninit(gpu, &[n, self.lin_c.input_size()]);
        self.lin_c.backward(gpu, &du, &mut dc, cache);
        let mut d_data = GTensor::uninit(gpu, &[n, self.patch]);
        self.lin_x.backward(gpu, &du, &mut d_data, cache);
        let mut d_time = GTensor::uninit(gpu, &[n, self.time_feats]);
        self.lin_t.backward(gpu, &du, &mut d_time, cache);
        dc
    }

    /// Drop what the last forward saved, for a forward that gets no backward.
    pub fn discard(&mut self) {
        self.saved.clear();
        self.out_normed = None;
    }

    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let mut v = Vec::new();
        v.extend(self.lin_x.param_slots());
        v.extend(self.lin_c.param_slots());
        v.extend(self.lin_t.param_slots());
        for l in self.layers.iter_mut() {
            v.extend(l.norm.param_slots());
            v.extend(l.gate.param_slots());
            v.extend(l.value.param_slots());
            v.extend(l.down.param_slots());
        }
        v.extend(self.out_norm.param_slots());
        v.extend(self.out.param_slots());
        v
    }
}
