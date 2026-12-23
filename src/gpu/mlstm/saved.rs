//! What an mLSTM forward saves for its backward, carved from a frame.

use super::{MLstm, fused};
use crate::gpu::offload::Frame;
use crate::gpu::ops::GpuRmsForward;
use crate::gpu::{GTensor, Gpu, ops};
pub use fused::MlstmFused;

/// What a forward saves for its backward, carved from a frame — see [`MLstm::carve`].
pub struct MlstmSaved {
    /// `q ‖ k ‖ v ‖ o`; `None` when the cell recomputes it (see [`MLstm::recompute`]).
    pub(super) xh: Option<ops::SlabBuf>,
    pub(super) gates: GTensor<f32>,
    pub(super) fused: MlstmFused,
    /// The head norm's output: read by `MlstmKernels::ogate_bwd`, what the norm's backward rebuilds
    /// `x̂` from, and — with `o` — what `lin_out`'s input `σ(o) ⊙ yhat` is rebuilt from.
    /// `None` when the cell recomputes it from `ytil`.
    pub(super) yhat: Option<GTensor<f32>>,
    pub(super) headnorm: GpuRmsForward,
}

impl MLstm {
    /// This cell's saved tensors for a `[B, T, ·]` call, carved from `f` in the one order
    /// its forward and backward share.
    pub fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> MlstmSaved {
        let rows = b * t;
        MlstmSaved {
            xh: (!self.recompute).then(|| f.slab(gpu, &self.xh_dims(rows), gpu.kernels.slab_bf16)),
            gates: f.f32(gpu, &[rows, self.lin_gates.output_size()]),
            fused: MlstmFused::carve(
                gpu,
                f,
                self.shape(b, t),
                self.fused_chunk(gpu, t),
                !self.recompute,
                !self.carry,
            ),
            yhat: (!self.recompute).then(|| f.f32(gpu, &[rows, self.d])),
            headnorm: self.headnorm.carve(gpu, f, rows),
        }
    }

    /// Drop the forward caches, leaving the pool and the weight staging alone —
    /// for a caller that forwards repeatedly and never backwards.
    pub fn drop_saved(&mut self) {
        self.frames.reset();
    }
}
