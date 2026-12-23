use super::KronLstm;
use super::saved::KronSaved;
use crate::gpu::arena::{ParamSlot, TrainingCache};
use crate::gpu::block::phase::Bucket;
use crate::gpu::block::{CarriedState, Cell, Resets};
use crate::gpu::offload::Frame;
use crate::gpu::ops::SlabBuf;
use crate::gpu::{GTensor, Gpu};

impl Cell for KronLstm {
    type Saved = KronSaved;
    const NEEDS_Y: bool = false;
    fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> KronSaved {
        KronLstm::carve(self, gpu, f, b, t)
    }
    fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        out: &mut GTensor<f32>,
        sv: &mut KronSaved,
        cache: &TrainingCache,
    ) {
        KronLstm::forward_saved(self, gpu, x, out, sv, cache)
    }
    fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        _y: Option<&GTensor<f32>>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut KronSaved,
        cache: &TrainingCache,
    ) {
        KronLstm::backward_saved(self, gpu, x, dy, dx, sv, cache)
    }
    fn zero_grad(&mut self, gpu: &Gpu) {
        KronLstm::zero_grad(self, gpu)
    }
    fn set_recompute(&mut self, on: bool) {
        KronLstm::set_recompute(self, on)
    }
    fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        KronLstm::param_slots(self)
    }
    fn phase_buckets(&self) -> (Bucket, Bucket) {
        (Bucket::KronCellFwd, Bucket::KronCellBwd)
    }
    fn retained_bytes(&self) -> (usize, usize) {
        KronLstm::retained_bytes(self)
    }
    fn act_split(&self) -> (usize, usize) {
        let saved = self.frames.device_bytes();
        let (_, all) = self.retained_bytes();
        (saved, all - saved)
    }
    fn drop_all_act(&mut self, gpu: &Gpu) {
        self.frames.release();
        for l in self.linears() {
            l.drop_saved_act(gpu);
        }
        self.headnorm.drop_saved_act();
    }
    fn set_carry(&mut self, carry: bool) {
        KronLstm::set_carry(self, carry)
    }
    fn reset_state(&mut self, _gpu: &Gpu) {
        KronLstm::reset_state(self)
    }
    fn reset_caches(&mut self, _gpu: &Gpu) {
        self.frames.reset();
    }
    fn reset_bptt(&mut self, _gpu: &Gpu) {
        KronLstm::reset_bptt(self)
    }
    fn take_carried(&mut self, _gpu: &Gpu) -> CarriedState {
        CarriedState::Kron(self.carry_state.take())
    }
    fn put_carried(&mut self, state: CarriedState) {
        if let CarriedState::Kron(s) = state {
            self.carry_state = s;
        }
    }
    fn set_resets(&mut self, r: &Resets) {
        KronLstm::set_resets(self, r)
    }
    fn graphable(&self) -> bool {
        true
    }
    fn graph_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        KronLstm::graph_parts(self, gpu, backward, out)
    }
    fn replayed(&mut self, backward: bool) {
        KronLstm::replayed(self, backward)
    }
    fn weight_gen(&self) -> u64 {
        [
            &self.lin_qkvo,
            &self.lin_bc,
            &self.lin_f1,
            &self.lin_f2,
            &self.lin_out,
        ]
        .iter()
        .map(|l| l.weight_gen())
        .sum()
    }
    fn restage(&mut self, gpu: &Gpu) {
        for l in self.linears() {
            l.restage(gpu);
        }
    }
}
