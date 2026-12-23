//! Device-resident xLSTM-style residual block, the GPU counterpart of
//! [`cpu::block::Block`](crate::cpu::block::Block).

mod backward;
mod cell;
mod forward;
mod frame;
mod like;
mod memory;
pub mod phase;

use super::{
    GTensor, Gpu, arena::ParamSlot, linear::Linear, mlstm::MLstm, offload::FrameStack, ops,
    rms_norm::RmsNorm, slstm::SLstm,
};
use crate::{
    cpu::{self},
    tensor::Tensor,
};
pub use cell::Cell;
pub use like::BlockLike;

/// Rows of one `[1, T, ·]` call at which a packed document begins.
#[derive(Clone, Default)]
pub struct Resets {
    /// Ascending, local to the call. Never 0 of a sweep's first call: a sequence that
    /// starts fresh is the cell's own zero state.
    pub rows: Vec<usize>,
    /// Device address of an `i32[T]` that is 1 at `rows` and 0 elsewhere, for kernels
    /// that test each row inside their loop. 0 when the caller keeps no mask; a mask
    /// may be all zeros.
    pub mask: u64,
}

impl Resets {
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// A recurrent cell operating on `[B, T, H]` device sequences (H in == H out).
pub enum CarriedState {
    None,
    Mlstm(Option<super::mlstm::MlstmState>),
    Slstm([GTensor<f32>; 4]),
    Kron(Option<GTensor<f32>>),
}

pub struct Block<C: Cell> {
    pub hidden: usize,
    pub up: usize,
    pub pre_norm1: RmsNorm,
    pub cell: C,
    pub pre_norm2: RmsNorm,
    pub lin_gate: Linear,
    pub lin_value: Linear,
    pub lin_down: Linear,

    /// Where each forward's frame lives until its backward — see [`BlockSaved`].
    frames: FrameStack,
    /// Whether `norm2_out` and `mixed` are stored bf16. Both switches must allow it:
    /// either one off means these values have an fp32 reader (the norm kernels, or
    /// the GEMMs). Fixed for the block's life, because a forward and its backward have
    /// to agree on the layout of what was written.
    narrow: bool,
    /// Whether this block is part of a chunked sweep, i.e. whether its frame must
    /// survive the next chunk's forward. Set alongside the cell's own carry.
    carry: bool,
    /// No backward follows the forward, so a chunk's frame is scratch for that chunk
    /// alone and the next chunk reuses it.
    forward_only: bool,
    /// Rebuild the FFN's `mixed` from the saved `gate_pre` and `value` in backward
    /// instead of saving it. On for an offloaded block, whose frame crosses PCIe; one
    /// elementwise pass is cheaper than the copy.
    recompute_mixed: bool,
    /// Rebuild `gate_pre` and `value` in backward from `norm2_out` (two GEMMs) instead
    /// of saving them: 14 MB less frame per 1024 rows at width 1280, for an offloaded
    /// block whose forward waits on PCIe.
    recompute_ffn: bool,
    /// `(B, T)` of the last forward, for [`state_extremes`](Self::state_extremes).
    last_shape: (usize, usize),
}

/// What a block's forward saves for its backward, carved from one frame.
struct BlockSaved<S> {
    norm1_out: ops::SlabBuf,        // [B, T, H], at the width the cell's GEMMs read
    cell_out: Option<GTensor<f32>>, // [B, T, H], only when `C::NEEDS_Y`
    norm2_out: ops::SlabBuf,        // [N, H], kept once for both projections
    ffn: FfnSaved,
    norm1: ops::GpuRmsForward,
    norm2: ops::GpuRmsForward,
    cell: S,
}

/// The FFN's activations, at the slab width: the projections' GEMM epilogue writes
/// `gate_pre` and `value` narrow, and every reader takes them that way.
struct FfnSaved {
    gate_pre: Option<ops::SlabBuf>, // [N, U], unless rebuilt in backward
    value: Option<ops::SlabBuf>,    // [N, U], unless rebuilt in backward
    mixed: Option<ops::SlabBuf>, // [N, U], unless rebuilt in backward
}

impl<C: Cell> Block<C> {
    fn assemble(
        gpu: &Gpu,
        hidden: usize,
        up: usize,
        pre_norm1: RmsNorm,
        cell: C,
        pre_norm2: RmsNorm,
        [lin_gate, lin_value, lin_down]: [Linear; 3],
    ) -> Self {
        Self {
            hidden,
            up,
            pre_norm1,
            cell,
            pre_norm2,
            lin_gate,
            lin_value,
            lin_down,
            frames: FrameStack::default(),
            narrow: gpu.kernels.slab_bf16 && gpu.matmul().bf16_enabled(),
            carry: false,
            forward_only: false,
            recompute_mixed: false,
            recompute_ffn: false,
            last_shape: (0, 0),
        }
    }
}

impl<C: Cell> Block<C> {
    /// Assemble a block around a cell, with fresh norms (γ=1) and Xavier `Linear`
    /// weights. `hidden` is the model width, `up` the SwiGLU inner width.
    pub fn from_cell(gpu: &Gpu, hidden: usize, up: usize, cell: C) -> Self {
        Self::from_cell_scaled(gpu, hidden, up, cell, 1.0)
    }

    /// [`Block::from_cell`] with `lin_down`'s Xavier init multiplied by `down_scale`.
    pub fn from_cell_scaled(gpu: &Gpu, hidden: usize, up: usize, cell: C, down_scale: f32) -> Self {
        let mut down = Tensor::xavier(up, hidden);
        down.data.iter_mut().for_each(|w| *w *= down_scale);
        Self::assemble(
            gpu,
            hidden,
            up,
            RmsNorm::new(gpu, hidden),
            cell,
            RmsNorm::new(gpu, hidden),
            [
                Linear::from_parts(gpu, &Tensor::xavier(hidden, up), &Tensor::zeros(&[up])),
                Linear::from_parts(gpu, &Tensor::xavier(hidden, up), &Tensor::zeros(&[up])),
                Linear::from_parts(gpu, &down, &Tensor::zeros(&[hidden])),
            ],
        )
    }

    /// Assemble around a cell, with the surrounding norms/projections from a CPU block
    /// (the caller uploads the cell). Shared by the `from_cpu` constructors.
    fn from_cpu_parts<D: cpu::block::Cell>(gpu: &Gpu, cpu: &cpu::Block<D>, cell: C) -> Self {
        Self::assemble(
            gpu,
            cpu.hidden,
            cpu.up,
            RmsNorm::from_parts(gpu, &cpu.pre_norm1.gamma),
            cell,
            RmsNorm::from_parts(gpu, &cpu.pre_norm2.gamma),
            [
                Linear::from_parts(gpu, &cpu.lin_gate.w, &cpu.lin_gate.b),
                Linear::from_parts(gpu, &cpu.lin_value.w, &cpu.lin_value.b),
                Linear::from_parts(gpu, &cpu.lin_down.w, &cpu.lin_down.b),
            ],
        )
    }

    /// Every parameter with its gradient and AdamW moments, in a fixed order.
    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let mut v = Vec::new();
        v.extend(self.pre_norm1.param_slots());
        v.extend(self.cell.param_slots());
        v.extend(self.pre_norm2.param_slots());
        v.extend(self.lin_gate.param_slots());
        v.extend(self.lin_value.param_slots());
        v.extend(self.lin_down.param_slots());
        v
    }

    pub fn zero_grad(&mut self, gpu: &Gpu) {
        self.pre_norm1.zero_grad(gpu);
        self.cell.zero_grad(gpu);
        self.pre_norm2.zero_grad(gpu);
        self.lin_gate.zero_grad(gpu);
        self.lin_value.zero_grad(gpu);
        self.lin_down.zero_grad(gpu);
    }
}

impl Block<SLstm> {
    /// Upload a whole CPU sLSTM block (norms, SwiGLU projections and the cell).
    pub fn from_cpu(gpu: &Gpu, cpu: &crate::cpu::SLstmBlock) -> Self {
        // The CPU block keeps the post-cell norm; the GPU cell owns it.
        let post = cpu.post_cell_norm.as_ref().map(|n| &n.gamma);
        Self::from_cpu_parts(gpu, cpu, SLstm::from_cpu(gpu, &cpu.cell, post))
    }
}

impl Block<MLstm> {
    /// Upload a whole CPU mLSTM block (norms, SwiGLU projections and the cell).
    pub fn from_cpu(gpu: &Gpu, cpu: &crate::cpu::MLstmBlock) -> Self {
        Self::from_cpu_parts(gpu, cpu, MLstm::from_cpu(gpu, &cpu.cell))
    }
}

#[cfg(test)]
#[path = "../../tests/gpu/block.rs"]
mod tests;
