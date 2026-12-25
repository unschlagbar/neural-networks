//! Device-resident KronLSTM cell (NX-AI, arXiv 2610.26834): a per-head matrix
//! memory written by the gated Kronecker delta rule, with no normalizer and no
//! stabilizer. See `cuda/kron.cu` for the recurrence.
//!
//! Projections, after the reference layer (`fla/layers/kronlstm.py`): `q ‖ k ‖ v ‖ o`
//! in one GEMM (q, k, v through SiLU and an L2 norm, `o` gating the output), the
//! erase and write gates `β ‖ c` per head, and the per-key decay through a rank-`dh` pair, `g = -exp(a_log) · softplus(f2(f1(x)))`
//! with the reference's `dt_bias` as `f2`'s bias. The readout goes through a head-wise
//! RMSNorm and `σ(o)`, then `lin_out`. The reference's short convolution is left out,
//! as in this crate's mLSTM.
//!
//! Training runs chunkwise (see `cuda/kron.cu`): within a [`KRON_CHUNK`]-step chunk
//! everything is a triangular solve and products of chunk matrices, and only the
//! hand-over of the state between chunks is sequential. The forward keeps the state
//! entering every chunk, the backward rebuilds the rest.
//!
//! - [`shape`]: the call shape and its launch geometry
//! - [`launch`]: [`KronKernels`], one method per chunk kernel
//! - [`args`]: the buffers each launch takes, named
//! - [`saved`]: what a forward keeps for its backward
//! - `forward`, `backward`: the cell's passes
//! - `state`: carried state, resets, graph keys
//! - `cell`: the [`Cell`](crate::gpu::block::Cell) impl

pub mod args;
mod backward;
mod cell;
mod forward;
pub mod launch;
pub mod saved;
pub mod shape;
mod state;

pub use args::HcBuf;
pub use launch::KronKernels;
pub use saved::KronSaved;
pub use shape::KronShape;

use crate::cpu::optim::AdamCfg;
use crate::gpu::arena::{ParamKind, ParamSlot};
use crate::gpu::offload::ResidentFrames;
use crate::gpu::{GTensor, Gpu, linear::Linear, rms_norm::RmsNorm};
use crate::tensor::Tensor;

/// Steps per chunk of the chunkwise kernels; a sequence's only serial work is the
/// hand-over between its chunks.
pub const KRON_CHUNK: usize = 64;
/// Widest head the kernels take: the scan holds a `dh x dh` state and a chunk of
/// keys in shared memory.
pub const KRON_MAX_DH: usize = 128;
/// The log decay marking a document's first row (`KRON_RESET` in `kron.cu` is the
/// test): the kernels cut the chunk into segments there.
const DOC_RESET_LOGDECAY: f32 = -1e30;
/// Output gate bias at init, `σ(3) ≈ 0.95` (`OUT_GATE_BIAS_INIT` in the reference).
const OUT_GATE_BIAS: f32 = 3.0;

pub struct KronLstm {
    pub input_size: usize,
    pub d: usize,
    pub heads: usize,
    pub dh: usize,
    /// SiLU on q, k, v before their L2 norm, as the reference layer; off for
    /// checkpoints trained without it (see `BlockKind::KronLstm`).
    pub silu: bool,
    pub(in crate::gpu) lin_qkvo: Linear,
    pub(in crate::gpu) lin_bc: Linear,
    pub(in crate::gpu) lin_f1: Linear,
    pub(in crate::gpu) lin_f2: Linear,
    pub(in crate::gpu) lin_out: Linear,
    /// Head-wise norm scale; only its `γ` is used, the kernels do the norm.
    pub(in crate::gpu) headnorm: RmsNorm,
    /// Per-head decay rate, `log a`, `[H]`.
    pub a_log: GTensor<f32>,
    da_log: GTensor<f32>,
    m_a: GTensor<f32>,
    v_a: GTensor<f32>,
    /// Frames of a cell used on its own.
    frames: ResidentFrames,
    carry: bool,
    /// The state the previous call ended with, `[BH, dh, dh]`.
    carry_state: Option<GTensor<f32>>,
    state_spare: Option<GTensor<f32>>,
    /// Gradients wrt a call's entering state, `[BH, dh, dh]` each: `dstate[dcur]`
    /// holds the one from the call to the right when `dlive`, the other is written.
    /// Both stay allocated, so a captured backward keeps its addresses.
    dstate: [Option<GTensor<f32>>; 2],
    dcur: usize,
    dlive: bool,
    resets: Vec<usize>,
    reset_mask: u64,
    /// Leave `xh`, `fpre`, the pair matrices and the inverses out of the frame and
    /// rebuild them in backward from the cell's input and the saved gate
    /// projections: a GEMM and two chunk kernels for the frame's largest tensors. The
    /// chunk states and `ytil` stay, as rebuilding them takes the whole recurrence.
    /// On for an offloaded block, whose forward is PCIe-bound.
    recompute: bool,
}

impl KronLstm {
    /// A freshly initialized cell, after `reset_gate_parameters` in the reference:
    /// `a ~ U(0, 16)`, `dt_bias = softplus⁻¹(dt)` with `dt` log-uniform in
    /// `[1e-3, 1e-1]`, and an output gate starting open (zero weight, bias 3).
    /// `out_scale` multiplies `lin_out`'s init (the backbone's depth scaling); `silu`
    /// is [`KronLstm::silu`].
    pub fn new_rand(
        gpu: &Gpu,
        input_size: usize,
        d: usize,
        heads: usize,
        out_scale: f32,
        silu: bool,
    ) -> Self {
        assert!(
            d.is_multiple_of(heads),
            "KronLSTM: width {d} not divisible by {heads} heads"
        );
        let dh = d / heads;
        assert!(
            dh <= KRON_MAX_DH,
            "KronLSTM: head width {dh} past {KRON_MAX_DH}"
        );

        // q, k, v Xavier each; the o columns start at zero.
        let mut wqkvo = Tensor::zeros(&[input_size, 4 * d]);
        for p in 0..3 {
            let w = Tensor::xavier(input_size, d);
            for r in 0..input_size {
                wqkvo.data[r * 4 * d + p * d..r * 4 * d + (p + 1) * d]
                    .copy_from_slice(&w.data[r * d..(r + 1) * d]);
            }
        }
        let mut bqkvo = Tensor::zeros(&[4 * d]);
        bqkvo.data[3 * d..]
            .iter_mut()
            .for_each(|b| *b = OUT_GATE_BIAS);

        let uniform = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
            (0..n).map(|_| rand::random_range(lo..hi)).collect()
        };
        let dt_bias: Vec<f32> = uniform(d, 0.0, 1.0)
            .into_iter()
            .map(|u| {
                let (lo, hi) = (1e-3f32.ln(), 1e-1f32.ln());
                let dt = (u * (hi - lo) + lo).exp().max(1e-4);
                dt + (-(-dt).exp_m1()).ln()
            })
            .collect();
        let a_log: Vec<f32> = uniform(heads, 0.0, 16.0)
            .into_iter()
            .map(|a| a.max(1e-4).ln())
            .collect();
        let mut w_out = Tensor::xavier(d, d);
        w_out.data.iter_mut().for_each(|w| *w *= out_scale);

        Self {
            input_size,
            d,
            heads,
            dh,
            silu,
            lin_qkvo: Linear::from_parts(gpu, &wqkvo, &bqkvo),
            lin_bc: Linear::from_parts(
                gpu,
                &Tensor::xavier(input_size, 2 * heads),
                &Tensor::zeros(&[2 * heads]),
            ),
            lin_f1: Linear::from_parts(gpu, &Tensor::xavier(input_size, dh), &Tensor::zeros(&[dh])),
            lin_f2: Linear::from_parts(gpu, &Tensor::xavier(dh, d), &Tensor::new(&[d], dt_bias)),
            lin_out: Linear::from_parts(gpu, &w_out, &Tensor::zeros(&[d])),
            headnorm: RmsNorm::from_parts_grouped(gpu, &Tensor::new(&[d], vec![1.0; d]), dh),
            a_log: GTensor::from_host(gpu, &Tensor::new(&[heads], a_log)),
            da_log: GTensor::zeros(gpu, &[heads]),
            m_a: GTensor::unbacked(gpu),
            v_a: GTensor::unbacked(gpu),
            frames: ResidentFrames::default(),
            carry: false,
            carry_state: None,
            state_spare: None,
            dstate: [None, None],
            dcur: 0,
            dlive: false,
            resets: Vec::new(),
            reset_mask: 0,
            recompute: false,
        }
    }

    /// See [`recompute`](Self::recompute).
    pub fn set_recompute(&mut self, on: bool) {
        self.recompute = on;
    }

    fn shape(&self, batch: usize, t: usize) -> KronShape {
        KronShape {
            batch,
            t,
            heads: self.heads,
            dh: self.dh,
        }
    }

    fn linears(&mut self) -> [&mut Linear; 5] {
        [
            &mut self.lin_qkvo,
            &mut self.lin_bc,
            &mut self.lin_f1,
            &mut self.lin_f2,
            &mut self.lin_out,
        ]
    }

    /// Every parameter with its gradient and AdamW moments. Projection matrices
    /// decay; biases (`dt_bias` among them), `γ` and `a_log` do not.
    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let mut v = Vec::new();
        for l in [
            &mut self.lin_qkvo,
            &mut self.lin_bc,
            &mut self.lin_f1,
            &mut self.lin_f2,
            &mut self.lin_out,
        ] {
            v.extend(l.param_slots());
        }
        v.extend(self.headnorm.param_slots());
        v.push(ParamSlot::new(
            &mut self.a_log,
            &mut self.da_log,
            &mut self.m_a,
            &mut self.v_a,
            ParamKind::NoDecay,
        ));
        v
    }

    pub fn zero_grad(&mut self, gpu: &Gpu) {
        for l in self.linears() {
            l.zero_grad(gpu);
        }
        self.headnorm.zero_grad(gpu);
        self.da_log.zero_(gpu);
    }

    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        ParamSlot::step_all(gpu, &mut self.param_slots(), cfg);
    }

    pub fn retained_bytes(&self) -> (usize, usize) {
        let (mut params, mut act) = (0, 0);
        for l in [
            &self.lin_qkvo,
            &self.lin_bc,
            &self.lin_f1,
            &self.lin_f2,
            &self.lin_out,
        ] {
            let (p, a) = l.retained_bytes();
            params += p;
            act += a;
        }
        let (hp, ha) = self.headnorm.retained_bytes();
        params += hp + 4 * self.a_log.len();
        act += ha + self.frames.device_bytes();
        (params, act)
    }
}

#[cfg(test)]
#[path = "../../tests/gpu/kron.rs"]
mod tests;
