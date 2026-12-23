//! The [`Cell`] impl of [`SLstm`].

use crate::gpu::{
    GTensor, Gpu,
    arena::ParamSlot,
    offload::Frame,
    ops,
    slstm::{SLstm, SlstmSaved},
};
use crate::gpu::arena::TrainingCache;
use crate::gpu::block::{CarriedState, Cell, Resets, phase};

impl Cell for SLstm {
    type Saved = SlstmSaved;
    /// The post-cell norm's backward rebuilds `x̂` from it.
    const NEEDS_Y: bool = true;
    fn take_carried(&mut self, gpu: &Gpu) -> CarriedState {
        CarriedState::Slstm(SLstm::take_carried(self, gpu))
    }
    fn put_carried(&mut self, state: CarriedState) {
        if let CarriedState::Slstm(s) = state {
            SLstm::put_carried(self, s)
        }
    }
    fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> SlstmSaved {
        SLstm::carve(self, gpu, f, b, t)
    }
    fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        out: &mut GTensor<f32>,
        sv: &mut SlstmSaved,
        cache: &TrainingCache,
    ) {
        SLstm::forward_saved(self, gpu, x, out, sv, cache)
    }
    fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        y: Option<&GTensor<f32>>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut SlstmSaved,
        cache: &TrainingCache,
    ) {
        let y = y.expect("sLSTM backward reads its output");
        SLstm::backward_saved(self, gpu, x, y, dy, dx, sv, cache)
    }
    fn zero_grad(&mut self, gpu: &Gpu) {
        SLstm::zero_grad(self, gpu)
    }
    fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        SLstm::param_slots(self)
    }
    fn state_extremes(&self, gpu: &Gpu, sv: &SlstmSaved) -> Option<(f32, f32, f32)> {
        Some(SLstm::extremes_of(gpu, sv))
    }
    fn phase_buckets(&self) -> (phase::Bucket, phase::Bucket) {
        (phase::Bucket::SlstmCellFwd, phase::Bucket::SlstmCellBwd)
    }
    fn retained_bytes(&self) -> (usize, usize) {
        SLstm::retained_bytes(self)
    }
    fn drop_all_act(&mut self, _gpu: &Gpu) {
        SLstm::drop_all_act(self)
    }
    fn act_split(&self) -> (usize, usize) {
        SLstm::act_split(self)
    }
    fn set_carry(&mut self, carry: bool) {
        SLstm::set_carry(self, carry)
    }
    fn reset_state(&mut self, gpu: &Gpu) {
        SLstm::reset_state(self, gpu)
    }
    fn reset_caches(&mut self, gpu: &Gpu) {
        SLstm::reset_caches(self, gpu)
    }
    fn reset_bptt(&mut self, gpu: &Gpu) {
        SLstm::reset_bptt(self, gpu)
    }
    fn set_resets(&mut self, r: &Resets) {
        SLstm::set_resets(self, r)
    }
    fn weight_gen(&self) -> u64 {
        SLstm::weight_gen(self)
    }
    fn restage(&mut self, gpu: &Gpu) {
        SLstm::restage(self, gpu)
    }
}
