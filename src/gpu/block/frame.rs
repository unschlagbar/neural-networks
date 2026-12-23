//! The block's frame: what its forward saves, carved from one allocation, offloaded and captured into graphs.

use super::cell::Cell;
use super::{Block, BlockSaved, FfnSaved, phase};
use crate::gpu::{
    Gpu,
    offload::{Frame, FrameStack, SharedOffload},
};

impl<C: Cell> Block<C> {
    /// Keep this block's frames in the shared `off` instead of on the device, or back
    /// on the device with `None`.
    pub fn set_offload(&mut self, off: Option<SharedOffload>) {
        self.recompute_mixed = off.is_some();
        self.recompute_ffn &= off.is_some();
        self.cell.set_recompute(off.is_some());
        self.frames = match off {
            Some(o) => FrameStack::Offload(o),
            None => FrameStack::default(),
        };
    }

    /// Keep this block's frames in `frames`, which a block of another stack uses too.
    /// Only for stacks that never run interleaved, and not for an offloaded block.
    pub fn share_frames(&mut self, frames: crate::gpu::SharedFrames) {
        assert!(!matches!(self.frames, FrameStack::Offload(_)), "share_frames on an offloaded block");
        self.frames = FrameStack::Shared(frames);
    }

    /// Whether this block's calls can run inside a backbone sweep graph.
    pub fn graphable(&self) -> bool {
        self.cell.graphable()
            && matches!(self.frames, FrameStack::Offload(_) | FrameStack::Resident(_))
            && !self.forward_only
            && !phase::Bucket::enabled()
    }

    /// Everything a call's launches depend on besides its buffers and the temps: the
    /// block's flags and its cell's (see [`Cell::graph_parts`]).
    pub fn sweep_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        out.extend([u64::from(self.recompute_ffn), u64::from(self.recompute_mixed), u64::from(self.narrow)]);
        self.frames.graph_parts(gpu, out);
        self.cell.graph_parts(gpu, backward, out);
    }

    /// Bring every bf16 weight cache of the block up to date, so a replayed call finds
    /// none stale whichever path it takes.
    pub fn restage(&mut self, gpu: &Gpu) {
        for l in [&mut self.lin_gate, &mut self.lin_value, &mut self.lin_down] {
            l.restage(gpu);
        }
        self.cell.restage(gpu);
    }

    /// Sum of the weight-cache generations of every projection the block stages.
    pub fn weight_gen(&self) -> u64 {
        self.cell.weight_gen()
            + [&self.lin_gate, &self.lin_value, &self.lin_down]
                .iter()
                .map(|l| l.weight_gen())
                .sum::<u64>()
    }

    /// Rebuild the FFN projections in backward instead of saving them. Only for an
    /// offloaded block: see [`recompute_ffn`](Self::recompute_ffn).
    pub fn set_recompute_ffn(&mut self, on: bool) {
        self.recompute_ffn = on && matches!(self.frames, FrameStack::Offload(_));
    }

    /// Every tensor a `[B, T, H]` forward saves, carved from `f` — the block's own, its
    /// norms' and its cell's, in the one order forward and backward share.
    pub(super) fn carve(
        &self,
        gpu: &Gpu,
        f: &mut Frame,
        b: usize,
        t: usize,
    ) -> BlockSaved<C::Saved> {
        let (h, u, n) = (self.hidden, self.up, b * t);
        BlockSaved {
            norm1_out: f.slab(gpu, &[b, t, h], self.narrow),
            cell_out: C::NEEDS_Y.then(|| f.f32(gpu, &[b, t, h])),
            norm2_out: f.slab(gpu, &[n, h], self.narrow),
            ffn: FfnSaved {
                gate_pre: (!self.recompute_ffn).then(|| f.slab(gpu, &[n, u], self.narrow)),
                value: (!self.recompute_ffn).then(|| f.slab(gpu, &[n, u], self.narrow)),
                mixed: (!self.recompute_mixed).then(|| f.slab(gpu, &[n, u], self.narrow)),
            },
            norm1: self.pre_norm1.carve(gpu, f, n),
            norm2: self.pre_norm2.carve(gpu, f, n),
            cell: self.cell.carve(gpu, f, b, t),
        }
    }

    /// Bytes of one frame for a `[B, T, H]` forward.
    pub fn frame_bytes(&self, gpu: &Gpu, b: usize, t: usize) -> usize {
        let mut m = Frame::measure();
        self.carve(gpu, &mut m, b, t);
        m.bytes()
    }
}
