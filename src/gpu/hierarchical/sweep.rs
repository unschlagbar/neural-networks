//! The backbone sweep as one graph, and the offload stack sized for it.

use super::Hierarchical;
use super::backbone::BbSpan;
use crate::gpu::arena::TrainingCache;
/// Backbone blocks that rebuild their FFN projections in backward (two GEMMs) instead
/// of offloading them. The forward waits on frame D2H; this many blocks' worth of
/// `gate_pre` + `value` is about what it exceeds its kernels by at s12.
use crate::gpu::graph;
use crate::gpu::offload::Frame;
use crate::gpu::{Buf, Gpu};
use std::mem;

impl Hierarchical {
    /// Whether this window's forward (or backward) sweep runs as one graph. `ends` are
    /// the sweep's input and output, `hb` the pair between the blocks. Only the
    /// widest sweep seen is graphed; anything else (a window cut short at the end of a
    /// file) runs as it always did.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sweep_plan(
        &mut self,
        gpu: &Gpu,
        backward: bool,
        ends: [u64; 2],
        [hb_a, hb_b]: [&mut Buf; 2],
        spans: &[BbSpan],
        rows_max: usize,
        cache: &TrainingCache,
    ) -> graph::Plan {
        let lens: Vec<usize> = spans.iter().map(|s| s.len).collect();
        if !backward && lens.iter().sum::<usize>() > self.sweep_shape.iter().sum::<usize>() {
            self.sweep_shape.clone_from(&lens);
        }
        if lens != self.sweep_shape || !self.bb_blocks.iter().all(|b| b.graphable()) {
            return graph::Plan::Eager;
        }
        // A replay restages nothing, so every cache is brought up to date here
        // whenever a weight changed since (an optimizer step, a load).
        let weights = self
            .bb_blocks
            .iter()
            .fold(0u64, |s, b| s.wrapping_add(b.weight_gen()));
        if self.bb_restaged != Some(weights) {
            for blk in self.bb_blocks.iter_mut() {
                blk.restage(gpu);
            }
            self.bb_restaged = Some(weights);
        }
        let wh = self.cfg.wh;
        let mut parts = vec![u64::from(backward)];
        parts.extend(ends);
        parts.push(hb_a.get(gpu, &[1, rows_max, wh]).dev_addr(gpu));
        parts.push(hb_b.get(gpu, &[1, rows_max, wh]).dev_addr(gpu));
        parts.extend(spans.iter().flat_map(|s| [s.c0 as u64, s.len as u64]));
        parts.push(self.reset_mask.as_ref().map_or(0, |m| m.1));
        parts.extend(cache.temps.signature());
        if let Some(off) = &self.offload {
            off.borrow().graph_parts(&mut parts);
        }
        for b in &self.bb_blocks {
            b.sweep_parts(gpu, backward, &mut parts);
        }
        self.sweep_graphs.plan(&parts)
    }

    /// Run `body`, one backbone sweep, as `plan` says: as it is, under capture into
    /// one graph, or as that graph's launch with the blocks only advancing their
    /// host-side state.
    pub(super) fn run_sweep(&mut self, gpu: &Gpu, plan: graph::Plan, body: impl FnOnce(&mut Self)) {
        if matches!(plan, graph::Plan::Eager) {
            return body(self);
        }
        let Some(off) = self.offload.clone() else {
            let mut graphs = mem::take(&mut self.sweep_graphs);
            graphs.run(gpu, plan, || body(self));
            self.sweep_graphs = graphs;
            return;
        };
        off.borrow_mut().sweep_begin(gpu);
        off.borrow_mut()
            .set_dry(matches!(plan, graph::Plan::Replay(_)));
        let mut graphs = mem::take(&mut self.sweep_graphs);
        graphs.run(gpu, plan, || {
            body(self);
            off.borrow_mut().sweep_end(gpu);
        });
        self.sweep_graphs = graphs;
        off.borrow_mut().set_dry(false);
    }

    /// Clear the shared offload stack and size it for this window's sweep: one frame per
    /// block per span. After this neither the ring nor the host stack grows inside the
    /// sweep. A no-op with offload off.
    pub(super) fn reserve_offload(&self, gpu: &Gpu, spans: &[BbSpan]) {
        let Some(off) = &self.offload else { return };
        let mut lens: Vec<usize> = spans.iter().map(|s| s.len).collect();
        lens.sort_unstable();
        lens.dedup();
        // `(len, bytes of every block's frame at len, the largest of them)`.
        let per_len: Vec<(usize, usize, usize)> = lens
            .iter()
            .map(|&len| {
                let sizes = self.bb_blocks.iter().map(|b| b.frame_bytes(gpu, 1, len));
                let (sum, max) = sizes.fold((0, 0), |(s, m), b| (s + Frame::align_up(b), m.max(b)));
                (len, sum, max)
            })
            .collect();
        let at = |len: usize| per_len.iter().find(|p| p.0 == len).expect("span length");
        let total = spans.iter().map(|s| at(s.len).1).sum();
        let largest = per_len.iter().map(|p| p.2).max().unwrap_or(0);
        let mut off = off.borrow_mut();
        off.reset();
        off.reserve(gpu, spans.len() * self.bb_blocks.len(), total, largest);
    }
}
