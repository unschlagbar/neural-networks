//! [`BlockLike`]: a block of any cell behind one object-safe interface.

use super::cell::Cell;
use super::{Block, CarriedState, Resets};
use crate::gpu::{
    GTensor, Gpu,
    arena::ParamSlot,
    offload::SharedOffload,
};
use crate::{cpu::optim::AdamCfg, gpu::arena::TrainingCache};

/// Type-erased `Block`: `Block<C>` is generic over its cell, so an alternating
/// sLSTM/mLSTM stack needs this to be one `Vec`.
pub trait BlockLike {
    fn forward(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        out: &mut GTensor<f32>,
        cache: &TrainingCache,
    );
    fn backward(
        &mut self,
        gpu: &Gpu,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        cache: &TrainingCache,
    );
    /// Forward into a fresh `[B, T, H]` (H in == H out). For one-shot call sites; a
    /// training loop passes its own buffer to [`forward`](Self::forward).
    fn forward_alloc(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        cache: &TrainingCache,
    ) -> GTensor<f32> {
        let mut y = GTensor::uninit(gpu, x.dims());
        self.forward(gpu, x, &mut y, cache);
        y
    }
    /// Backward into a freshly allocated `dx`, shaped like `dy`.
    fn backward_alloc(
        &mut self,
        gpu: &Gpu,
        dy: &GTensor<f32>,
        cache: &TrainingCache,
    ) -> GTensor<f32> {
        let mut dx = GTensor::uninit(gpu, dy.dims());
        self.backward(gpu, dy, &mut dx, cache);
        dx
    }
    fn zero_grad(&mut self, gpu: &Gpu);
    /// Every parameter with its gradient and AdamW moments, in a fixed order.
    /// A model binds these into its [`ParamArena`](crate::gpu::arena::ParamArena).
    fn param_slots(&mut self) -> Vec<ParamSlot<'_>>;
    /// AdamW over this block alone, for a standalone block and the parity tests.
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
    /// The cell's forward-cache extremes of the last forward. See
    /// [`Cell::state_extremes`].
    fn state_extremes(&self, gpu: &Gpu) -> Option<(f32, f32, f32)>;
    /// Keep this block's frames in `off` rather than on the device. See
    /// [`Block::set_offload`].
    fn set_offload(&mut self, off: Option<SharedOffload>);
    /// See [`Block::set_recompute_ffn`].
    fn set_recompute_ffn(&mut self, on: bool);
    /// See [`Block::share_frames`].
    fn share_frames(&mut self, frames: crate::gpu::SharedFrames);
    /// See [`Block::restage`].
    fn restage(&mut self, gpu: &Gpu);
    /// See [`Block::graphable`].
    fn graphable(&self) -> bool;
    /// See [`Block::sweep_parts`].
    fn sweep_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>);
    /// See [`Block::weight_gen`].
    fn weight_gen(&self) -> u64;
    /// Bytes of one frame for a `[B, T, H]` forward. See [`Block::frame_bytes`].
    fn frame_bytes(&self, gpu: &Gpu, b: usize, t: usize) -> usize;
    /// Release the saved forward activations without reading them, for a stack that
    /// re-forwards rather than unwinding. See [`Block::drop_saved_act`].
    fn drop_saved_act(&mut self);
    /// Drop pooled scratch far larger than a `rows`-row window needs, at a window
    /// boundary. See [`Block::trim_to`].
    fn trim_to(&mut self, rows: usize);
    /// Device bytes held, split `(params, activations)`. See
    /// [`Block::retained_bytes`].
    fn retained_bytes(&self) -> (usize, usize);
    /// Release every activation, including what `drop_saved_act` keeps. See
    /// [`Block::drop_all_act`].
    fn drop_all_act(&mut self, gpu: &Gpu);
    /// Retained activation bytes by owner. See [`Block::act_breakdown`].
    fn act_breakdown(&self) -> [usize; 4];

    /// Carry the cell's recurrence across calls, for a chunked sweep.
    fn set_carry(&mut self, carry: bool);
    /// No backward will follow: a chunked sweep reuses one frame instead of
    /// keeping every chunk's. See [`Block::forward_only`].
    fn set_forward_only(&mut self, on: bool);
    /// Zero the carried forward state (before a sweep's first chunk).
    fn reset_state(&mut self, gpu: &Gpu);
    /// Drop the block's caches but keep the carried forward state, for a sweep that
    /// continues the previous one. See [`Cell::reset_caches`].
    fn reset_caches(&mut self, gpu: &Gpu);
    /// Zero the carried BPTT state (before a sweep's last chunk backward).
    fn reset_bptt(&mut self, gpu: &Gpu);
    /// See [`Cell::take_carried`].
    fn take_carried(&mut self, gpu: &Gpu) -> CarriedState;
    /// See [`Cell::put_carried`].
    fn put_carried(&mut self, state: CarriedState);
    /// Where documents start inside the next call. See [`Cell::set_resets`].
    fn set_resets(&mut self, r: &Resets);
    /// The cell's `(saved_cache, other)` activation split. See [`Cell::act_split`].
    fn cell_act_split(&self) -> (usize, usize);
}

impl<C: Cell> BlockLike for Block<C> {
    fn forward(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        out: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        Block::forward(self, gpu, x, out, cache)
    }
    fn backward(
        &mut self,
        gpu: &Gpu,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        Block::backward(self, gpu, dy, dx, cache)
    }
    fn zero_grad(&mut self, gpu: &Gpu) {
        Block::zero_grad(self, gpu)
    }
    fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        Block::param_slots(self)
    }
    fn state_extremes(&self, gpu: &Gpu) -> Option<(f32, f32, f32)> {
        Block::state_extremes(self, gpu)
    }
    fn set_offload(&mut self, off: Option<SharedOffload>) {
        Block::set_offload(self, off)
    }
    fn set_recompute_ffn(&mut self, on: bool) {
        Block::set_recompute_ffn(self, on)
    }
    fn share_frames(&mut self, frames: crate::gpu::SharedFrames) {
        Block::share_frames(self, frames)
    }
    fn restage(&mut self, gpu: &Gpu) {
        Block::restage(self, gpu)
    }
    fn graphable(&self) -> bool {
        Block::graphable(self)
    }
    fn sweep_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        Block::sweep_parts(self, gpu, backward, out)
    }
    fn weight_gen(&self) -> u64 {
        Block::weight_gen(self)
    }
    fn frame_bytes(&self, gpu: &Gpu, b: usize, t: usize) -> usize {
        Block::frame_bytes(self, gpu, b, t)
    }
    fn drop_saved_act(&mut self) {
        Block::drop_saved_act(self)
    }
    fn trim_to(&mut self, rows: usize) {
        Block::trim_to(self, rows)
    }
    fn retained_bytes(&self) -> (usize, usize) {
        Block::retained_bytes(self)
    }
    fn drop_all_act(&mut self, gpu: &Gpu) {
        Block::drop_all_act(self, gpu)
    }
    fn act_breakdown(&self) -> [usize; 4] {
        Block::act_breakdown(self)
    }

    fn set_carry(&mut self, carry: bool) {
        self.carry = carry;
        self.cell.set_carry(carry)
    }
    fn set_forward_only(&mut self, on: bool) {
        self.forward_only = on;
    }
    fn reset_state(&mut self, gpu: &Gpu) {
        self.frames.reset();
        self.cell.reset_state(gpu)
    }
    fn reset_caches(&mut self, gpu: &Gpu) {
        self.frames.reset();
        self.cell.reset_caches(gpu)
    }
    fn reset_bptt(&mut self, gpu: &Gpu) {
        self.cell.reset_bptt(gpu)
    }
    fn take_carried(&mut self, gpu: &Gpu) -> CarriedState {
        self.cell.take_carried(gpu)
    }
    fn put_carried(&mut self, state: CarriedState) {
        self.cell.put_carried(state)
    }
    fn set_resets(&mut self, r: &Resets) {
        self.cell.set_resets(r)
    }
    fn cell_act_split(&self) -> (usize, usize) {
        self.cell.act_split()
    }
}
