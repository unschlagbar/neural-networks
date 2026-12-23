//! Device memory a block holds: retained activations, pooled scratch, and releasing them.

use super::Block;
use super::cell::Cell;
use crate::gpu::Gpu;

impl<C: Cell> Block<C> {
    /// Drop pooled scratch far larger than a `rows`-row window needs. Call at a window
    /// boundary: [`Buf`](super::Buf) reuses by capacity, so otherwise every buffer
    /// ratchets to the largest window ever seen (10.4, 13.4, 15.9, 16.6 GB, then abort).
    pub fn trim_to(&mut self, rows: usize) {
        self.cell.trim_to(rows);
    }

    /// Release the saved activations unread, for a stack that re-forwards instead of
    /// unwinding: the encoder rebuilds each group's cache in backward.
    pub fn drop_saved_act(&mut self) {
        self.frames.release();
    }

    /// Device bytes this block holds, split `(params, activations)`. Diagnostic — see
    /// [`Hierarchical::retained_report`](super::hierarchical::Hierarchical::retained_report).
    pub fn retained_bytes(&self) -> (usize, usize) {
        let (mut params, mut act) = self.cell.retained_bytes();
        for n in [&self.pre_norm1, &self.pre_norm2] {
            let (p, a) = n.retained_bytes();
            params += p;
            act += a;
        }
        for l in [&self.lin_gate, &self.lin_value, &self.lin_down] {
            let (p, a) = l.retained_bytes();
            params += p;
            act += a;
        }
        act += self.frames.device_bytes();
        (params, act)
    }

    /// Retained activation bytes by owner: `(frames, norms, projections, cell)`.
    /// Only the first is reachable from `drop_saved_act` + `trim_to`.
    pub fn act_breakdown(&self) -> [usize; 4] {
        let norms: usize = [&self.pre_norm1, &self.pre_norm2]
            .iter()
            .map(|n| n.retained_bytes().1)
            .sum();
        let proj: usize = [&self.lin_gate, &self.lin_value, &self.lin_down]
            .iter()
            .map(|l| l.retained_bytes().1)
            .sum();
        [
            self.frames.device_bytes(),
            norms,
            proj,
            self.cell.retained_bytes().1,
        ]
    }

    /// Release every activation
    pub fn drop_all_act(&mut self, gpu: &Gpu) {
        self.drop_saved_act();
        self.pre_norm1.drop_saved_act();
        self.pre_norm2.drop_saved_act();
        for l in [&mut self.lin_gate, &mut self.lin_value, &mut self.lin_down] {
            l.drop_saved_act(gpu);
        }
        self.cell.drop_all_act(gpu);
    }

    /// The cell's forward-cache extremes of the last forward, read back out of its
    /// frame. `None` for an offloaded block, whose frames are not on the device.
    pub fn state_extremes(&self, gpu: &Gpu) -> Option<(f32, f32, f32)> {
        let mut f = self.frames.recent(gpu)?;
        let (b, t) = self.last_shape;
        let sv = self.carve(gpu, &mut f, b, t);
        self.cell.state_extremes(gpu, &sv.cell)
    }
}
