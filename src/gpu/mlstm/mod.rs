//! Device-resident multi-head mLSTM cell, GPU counterpart of
//! [`cpu::mlstm::MLstm`](crate::cpu::mlstm::MLstm) — in the **parallel /
//! chunkwise** formulation, not the scalar per-head recurrence (the CPU's sub-1×
//! path; see PLAN-gpu.md Phase C).

mod backward;
mod cell;
pub mod chunk;
mod forward;
pub mod fused;
pub mod fused_bw;
pub mod fused_fw;
pub mod fused_state;
pub mod kernels;
pub mod ogate;
mod saved;
mod state;

use super::arena::ParamSlot;
use super::offload::ResidentFrames;
use super::{GTensor, Gpu, linear::Linear, rms_norm::RmsNorm};
use crate::cpu::optim::AdamCfg;
use crate::tensor::Tensor;

pub use fused::{FUSED_MAX_L, MlstmFused, MlstmShape};
pub use fused_state::{MlstmDState, MlstmState};
pub use kernels::MlstmKernels;
pub use ogate::DqnOut;
pub use saved::MlstmSaved;

pub struct MLstm {
    pub input_size: usize,
    pub d: usize,
    pub heads: usize,
    pub dqk: usize,
    pub dhv: usize,
    /// Chunk length (0 = single-chunk). Defaults to [`MLSTM_CHUNK`](crate::config::MLSTM_CHUNK).
    chunk: usize,

    pub(super) lin_qkvo: Linear,
    pub(super) lin_gates: Linear,
    pub(super) lin_out: Linear,
    pub(super) headnorm: RmsNorm, // head-wise (group == dhv)
    /// Frames of a cell used on its own. Inside a [`Block`](super::block::Block) the
    /// block's frame holds this cell's cache and this stays empty.
    frames: ResidentFrames,
    /// Continue the previous call's recurrence instead of starting at zero — set for a
    /// chunked sweep. See [`MLstm::set_carry`].
    carry: bool,
    /// The state the previous chunk ended with, seeded into the next chunk's kernel.
    /// `None` before the first chunk of a sweep (and whenever `carry` is off).
    carry_state: Option<MlstmState>,
    /// Buffers of a dropped `carry_state`, which the next forward that starts at zero
    /// writes its final state into: the carried state keeps its device addresses for
    /// the whole run, which the graph keys depend on.
    state_spare: Option<MlstmState>,
    /// BPTT state from the chunk to the right, for a chunked backward.
    carry_dstate: Option<MlstmDState>,
    /// Buffers of a dropped `carry_dstate`, reused by the next backward that starts
    /// without one, so a steady-state backward allocates nothing.
    dstate_spare: Option<MlstmDState>,
    /// Rows of the next call where a document starts. See [`set_resets`](Self::set_resets).
    resets: Vec<usize>,
    /// Device `i32[T]` reset mask of the next call, 0 when the caller keeps none.
    reset_mask: u64,
    /// Leave `xh`, `yhat` and the chunk states out of the frame and rebuild them in
    /// backward: one GEMM from `x`, the head norm of `ytil`, and the state launches
    /// from the saved entering state, all bit-exact. On for an offloaded block, whose
    /// forward is PCIe-bound.
    recompute: bool,
}

/// The forget-gate logit forced onto a document's first row, which makes the state
/// arriving from the row before decay by `σ(-100) ≈ e^-100` — a restart, done inside
/// the chunkwise kernels instead of by cutting the sequence there (`reset_fgate_value`
/// in NX-AI's xlstm-jax, `blocks/mlstm/cell.py`).
pub const DOC_RESET_FGATE: f32 = -100.0;

impl MLstm {
    /// Build from a CPU cell's host weights (all 15 parameter tensors uploaded).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        gpu: &Gpu,
        input_size: usize,
        d: usize,
        heads: usize,
        dqk: usize,
        wq: &Tensor,
        wk: &Tensor,
        wv: &Tensor,
        wo: &Tensor,
        wi: &Tensor,
        wf: &Tensor,
        bq: &Tensor,
        bk: &Tensor,
        bv: &Tensor,
        bo: &Tensor,
        bi: &Tensor,
        bf: &Tensor,
        w_out: &Tensor,
        b_out: &Tensor,
        gamma: &Tensor,
    ) -> Self {
        let dhv = d / heads;
        let inv_sqrt_dqk = 1.0 / (dqk as f32).sqrt();
        let scaled =
            |t: &Tensor| Tensor::new(t.dims(), t.data.iter().map(|v| v * inv_sqrt_dqk).collect());
        let (wk, bk) = (&scaled(wk), &scaled(bk));
        Self {
            input_size,
            d,
            heads,
            dqk,
            dhv,
            chunk: crate::config::MLSTM_CHUNK,
            lin_qkvo: Linear::from_parts(
                gpu,
                &Tensor::concat_cols(&[wq, wk, wv, wo]),
                &Tensor::concat_cols(&[bq, bk, bv, bo]),
            ),
            lin_gates: Linear::from_parts(
                gpu,
                &Tensor::concat_cols(&[wi, wf]),
                &Tensor::concat_cols(&[bi, bf]),
            ),
            lin_out: Linear::from_parts(gpu, w_out, b_out),
            headnorm: RmsNorm::from_parts_grouped(gpu, gamma, dhv),
            frames: ResidentFrames::default(),
            carry: false,
            carry_state: None,
            state_spare: None,
            carry_dstate: None,
            dstate_spare: None,
            resets: Vec::new(),
            reset_mask: 0,
            recompute: false,
        }
    }

    /// Freshly-initialised cell, matching `cpu::MLstm::new`'s init exactly.
    pub fn new_rand(gpu: &Gpu, input_size: usize, d: usize, heads: usize, dqk: usize) -> Self {
        Self::from_cpu(gpu, &crate::cpu::MLstm::new(input_size, d, heads, dqk))
    }

    /// Column where `o` starts in the fused `q ‖ k ‖ v ‖ o` projection.
    fn o_off(&self) -> usize {
        2 * self.heads * self.dqk + self.d
    }

    /// Upload a CPU cell (weights are copied; grads/moments start at zero).
    pub fn from_cpu(gpu: &Gpu, c: &crate::cpu::MLstm) -> Self {
        Self::from_parts(
            gpu,
            c.input_size,
            c.d,
            c.heads,
            c.dqk,
            &c.wq,
            &c.wk,
            &c.wv,
            &c.wo,
            &c.wi,
            &c.wf,
            &c.bq,
            &c.bk,
            &c.bv,
            &c.bo,
            &c.bi,
            &c.bf,
            &c.w_out,
            &c.b_out,
            &c.gamma,
        )
    }

    /// Override the chunk length. Lets a caller — or a test — pick a length per cell
    /// instead of taking the `config`/env default; `fused_chunk` clamps it into what
    /// the kernels support.
    pub fn set_chunk(&mut self, chunk: usize) {
        self.chunk = chunk;
    }

    /// The chunk length the fused kernels run this sequence at.
    fn fused_chunk(&self, gpu: &Gpu, t: usize) -> usize {
        let l = self.chunk.min(FUSED_MAX_L).min(t).max(1);
        debug_assert!(
            MlstmKernels::fused_smem_bytes(l, self.dqk, self.dhv) <= gpu.max_shared_optin,
            "fused mLSTM shared memory exceeds this device's opt-in limit",
        );
        l
    }

    /// Whether `MlstmKernels::ogate_fwd` writes `lin_out`'s input narrow: only when that GEMM reads
    /// bf16 and the kernels can store it.
    fn hconcat_narrow(&self, gpu: &Gpu) -> bool {
        gpu.kernels.slab_bf16 && self.lin_out.is_bf16()
    }

    fn shape(&self, batch: usize, t: usize) -> MlstmShape {
        MlstmShape {
            batch,
            heads: self.heads,
            t,
            dqk: self.dqk,
            dhv: self.dhv,
        }
    }

    fn xh_dims(&self, rows: usize) -> [usize; 2] {
        [rows, self.lin_qkvo.output_size()]
    }

    /// Leave out of the frame what backward can rebuild — see [`recompute`](Self::recompute).
    /// Fixed between a forward and its backward, which carve the same layout.
    pub fn set_recompute(&mut self, on: bool) {
        self.recompute = on;
    }

    /// Device bytes held, split `(params, activations)`. Diagnostic — see
    /// [`Hierarchical::retained_report`](super::hierarchical::Hierarchical::retained_report).
    pub fn retained_bytes(&self) -> (usize, usize) {
        let (mut params, mut act) = (0, 0);
        for l in [&self.lin_qkvo, &self.lin_gates, &self.lin_out] {
            let (p, a) = l.retained_bytes();
            params += p;
            act += a;
        }
        let (hn_p, hn_a) = self.headnorm.retained_bytes();
        params += hn_p;
        act += hn_a;
        act += self.frames.device_bytes();
        (params, act)
    }

    /// Bring every projection's bf16 weight cache up to date.
    pub fn restage(&mut self, gpu: &Gpu) {
        for l in [&mut self.lin_qkvo, &mut self.lin_gates, &mut self.lin_out] {
            l.restage(gpu);
        }
    }

    /// Every parameter with its gradient and AdamW moments. The projection and
    /// output matrices decay, biases and the head-norm γ do not — all decided by
    /// the sub-layers.
    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let mut v = Vec::new();
        for l in [&mut self.lin_qkvo, &mut self.lin_gates, &mut self.lin_out] {
            v.extend(l.param_slots());
        }
        v.extend(self.headnorm.param_slots());
        v
    }

    /// Every learnable tensor, in a fixed order (used by checkpoint save/load).
    pub fn params_mut(&mut self) -> Vec<&mut GTensor<f32>> {
        self.param_slots().into_iter().map(|s| s.param).collect()
    }

    /// Gradient accumulators, in the same order as `params_mut`. Diagnostic.
    pub fn grads(&mut self) -> Vec<&GTensor<f32>> {
        self.param_slots().into_iter().map(|s| &*s.grad).collect()
    }

    pub fn zero_grad(&mut self, gpu: &Gpu) {
        for l in [&mut self.lin_qkvo, &mut self.lin_gates, &mut self.lin_out] {
            l.zero_grad(gpu);
        }
        self.headnorm.zero_grad(gpu);
    }

    /// AdamW over this cell's own parameters, then clear the grads. A model steps
    /// its whole `ParamArena` in one launch instead.
    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        ParamSlot::step_all(gpu, &mut self.param_slots(), cfg);
    }
}

#[cfg(test)]
#[path = "../../tests/gpu/mlstm.rs"]
mod tests;
