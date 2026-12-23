//! The [`Cell`] trait: what a recurrent cell gives the block around it.

use super::{CarriedState, Resets, phase};
use crate::gpu::{
    GTensor, Gpu,
    arena::ParamSlot,
    offload::Frame,
    ops,
};
use crate::{cpu::optim::AdamCfg, gpu::arena::TrainingCache};

pub trait Cell {
    /// What this cell's forward saves for its backward.
    type Saved;
    /// Whether the backward reads the cell's own output `y`. A cell that does not lets
    /// the block keep that output in scratch instead of in its frame.
    const NEEDS_Y: bool;
    /// This cell's saved tensors for a `[B, T, ·]` call, carved from `f`.
    fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> Self::Saved;
    /// `x` is the block's `norm1_out`, a slab that lives in the block's frame until
    /// the matching backward, which hands it back.
    fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        out: &mut GTensor<f32>,
        sv: &mut Self::Saved,
        cache: &TrainingCache,
    );
    /// `x` is the forward input and `y` the cell's own output (`Some` exactly when
    /// [`NEEDS_Y`](Self::NEEDS_Y)), handed back so a cell that needs them for `dW` or
    /// `x̂` keeps no copy.
    #[allow(clippy::too_many_arguments)]
    fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        y: Option<&GTensor<f32>>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut Self::Saved,
        cache: &TrainingCache,
    );
    fn zero_grad(&mut self, gpu: &Gpu);
    /// Leave out of the frame what backward can rebuild cheaply. Set for an
    /// offloaded block, where every frame byte is PCIe time.
    fn set_recompute(&mut self, _on: bool) {}
    /// Every parameter with its gradient and AdamW moments, in a fixed order.
    /// A model binds these into its [`ParamArena`](crate::gpu::arena::ParamArena).
    fn param_slots(&mut self) -> Vec<ParamSlot<'_>>;
    /// AdamW over this cell alone, for a standalone cell and the parity tests.
    fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        ParamSlot::step_all(gpu, &mut self.param_slots(), cfg);
    }
    /// Learnable tensors in a fixed order (checkpoint save/load).
    fn params_mut(&mut self) -> Vec<&mut GTensor<f32>> {
        self.param_slots().into_iter().map(|s| s.param).collect()
    }
    /// Gradient accumulators, matching `params_mut`'s order. Diagnostic.
    fn grads(&mut self) -> Vec<&GTensor<f32>> {
        self.param_slots().into_iter().map(|s| &*s.grad).collect()
    }
    /// Extremes of a saved forward cache, for cells that carry a stabilized
    /// normalizer. `None` when the cell has nothing of the sort. Diagnostic.
    fn state_extremes(&self, _gpu: &Gpu, _sv: &Self::Saved) -> Option<(f32, f32, f32)> {
        None
    }
    /// Which phase buckets this cell's forward/backward count toward, so a mixed
    /// stack can be attributed per cell kind. See [`phase`].
    fn phase_buckets(&self) -> (phase::Bucket, phase::Bucket);
    /// Drop pooled scratch far larger than a `rows`-row window needs.
    /// See [`Block::trim_to`].
    fn trim_to(&mut self, _rows: usize) {}
    /// Continue the previous call's recurrence instead of starting from zero, for a
    /// sweep chunked across calls. Default: ignore — no cross-call state to carry.
    fn set_carry(&mut self, _carry: bool) {}
    /// Zero the carried forward state (before the first chunk of a sweep).
    fn reset_state(&mut self, _gpu: &Gpu) {}
    /// Drop the caches an unwound sweep left behind while keeping the carried forward
    /// state — [`reset_state`](Self::reset_state) minus the zeroing, for a sweep that
    /// continues the previous one. Default: nothing cached, nothing carried.
    fn reset_caches(&mut self, _gpu: &Gpu) {}
    /// Zero the carried BPTT state (before the last chunk's backward — backward
    /// unwinds chunks right to left).
    fn reset_bptt(&mut self, _gpu: &Gpu) {}
    /// Move the carried forward state out, leaving a cell that starts from zero.
    fn take_carried(&mut self, _gpu: &Gpu) -> CarriedState {
        CarriedState::None
    }
    /// Put back what [`take_carried`](Self::take_carried) moved out.
    fn put_carried(&mut self, _state: CarriedState) {}
    /// Where documents start inside the next call, forward or backward. Holds until
    /// replaced; a caller that never sets it runs every call as one sequence.
    fn set_resets(&mut self, r: &Resets);
    /// Device bytes this cell holds, split `(params, activations)`. Diagnostic.
    fn retained_bytes(&self) -> (usize, usize);
    /// Retained activation bytes split `(saved_cache, other)`. Diagnostic.
    fn act_split(&self) -> (usize, usize);
    /// Release every activation this cell holds (its projections and norms keep their
    /// own staging).
    fn drop_all_act(&mut self, gpu: &Gpu);
    /// Whether this cell's calls may be replayed from a captured graph (see
    /// [`graph`](crate::gpu::graph)): its host side leaves nothing behind but what
    /// [`replayed`](Self::replayed) redoes.
    fn graphable(&self) -> bool {
        false
    }
    /// What the next call's launches depend on besides the block's buffers: flags and
    /// the addresses of carried state.
    fn graph_parts(&self, _gpu: &Gpu, _backward: bool, _out: &mut Vec<u64>) {}
    /// The host-side state change of a call that was replayed instead of run.
    fn replayed(&mut self, _backward: bool) {}
    /// Combined weight-cache generation of the cell's projections.
    fn weight_gen(&self) -> u64 {
        0
    }
    /// Bring every bf16 weight cache the cell's GEMMs read up to date.
    fn restage(&mut self, _gpu: &Gpu) {}
}
