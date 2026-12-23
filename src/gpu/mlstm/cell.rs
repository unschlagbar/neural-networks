//! The [`Cell`] impl of [`MLstm`].

use super::{MLstm, MlstmSaved};
use crate::gpu::arena::ParamSlot;
use crate::gpu::arena::TrainingCache;
use crate::gpu::block::{Cell, Resets};
use crate::gpu::offload::Frame;
use crate::gpu::ops::SlabBuf;
use crate::gpu::{GTensor, Gpu};

impl Cell for MLstm {
    type Saved = MlstmSaved;
    /// The head norm keeps its own output (`yhat`, for the o-gate), so this cell has
    /// no use for the block's copy.
    const NEEDS_Y: bool = false;
    fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> MlstmSaved {
        MLstm::carve(self, gpu, f, b, t)
    }
    fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        out: &mut GTensor<f32>,
        sv: &mut MlstmSaved,
        cache: &TrainingCache,
    ) {
        MLstm::forward_saved(self, gpu, x, out, sv, cache)
    }
    fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        _y: Option<&GTensor<f32>>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut MlstmSaved,
        cache: &TrainingCache,
    ) {
        MLstm::backward_saved(self, gpu, x, dy, dx, sv, cache)
    }
    fn zero_grad(&mut self, gpu: &Gpu) {
        MLstm::zero_grad(self, gpu)
    }
    fn set_recompute(&mut self, on: bool) {
        MLstm::set_recompute(self, on)
    }
    fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        MLstm::param_slots(self)
    }
    fn phase_buckets(
        &self,
    ) -> (
        crate::gpu::block::phase::Bucket,
        crate::gpu::block::phase::Bucket,
    ) {
        use crate::gpu::block::phase::Bucket;
        (Bucket::MlstmCellFwd, Bucket::MlstmCellBwd)
    }
    fn trim_to(&mut self, _rows: usize) {}
    fn retained_bytes(&self) -> (usize, usize) {
        MLstm::retained_bytes(self)
    }
    fn drop_all_act(&mut self, gpu: &Gpu) {
        MLstm::drop_all_act(self, gpu)
    }
    fn act_split(&self) -> (usize, usize) {
        MLstm::act_split(self)
    }
    fn set_carry(&mut self, carry: bool) {
        MLstm::set_carry(self, carry)
    }
    fn reset_state(&mut self, gpu: &Gpu) {
        MLstm::reset_state(self, gpu)
    }
    fn reset_caches(&mut self, gpu: &Gpu) {
        MLstm::reset_caches(self, gpu)
    }
    fn reset_bptt(&mut self, gpu: &Gpu) {
        MLstm::reset_bptt(self, gpu)
    }
    fn take_carried(&mut self, _gpu: &Gpu) -> crate::gpu::block::CarriedState {
        crate::gpu::block::CarriedState::Mlstm(self.carry_state.take())
    }
    fn put_carried(&mut self, state: crate::gpu::block::CarriedState) {
        if let crate::gpu::block::CarriedState::Mlstm(s) = state {
            self.carry_state = s;
        }
    }
    fn set_resets(&mut self, r: &Resets) {
        MLstm::set_resets(self, r)
    }
    fn graphable(&self) -> bool {
        true
    }
    fn graph_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        MLstm::graph_parts(self, gpu, backward, out)
    }
    fn replayed(&mut self, backward: bool) {
        MLstm::replayed(self, backward)
    }
    fn restage(&mut self, gpu: &Gpu) {
        MLstm::restage(self, gpu)
    }
    fn weight_gen(&self) -> u64 {
        [&self.lin_qkvo, &self.lin_gates, &self.lin_out]
            .iter()
            .map(|l| l.weight_gen())
            .sum()
    }
}
