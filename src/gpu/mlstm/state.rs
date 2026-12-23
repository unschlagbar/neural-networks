//! The state an mLSTM keeps between calls: carried state and its gradient, document resets, graph keys and activation bookkeeping.

use super::MLstm;
use crate::gpu::block::Resets;
use crate::gpu::{GTensor, Gpu};

impl MLstm {
    /// Continue the previous call's recurrence rather than starting from zero.
    pub fn set_carry(&mut self, carry: bool) {
        self.carry = carry;
        if !carry {
            self.zero_state_keep();
            self.carry_dstate = None;
        }
    }

    /// Drop the carried state, so the next forward starts the recurrence at zero
    /// whatever `carry` says.
    pub fn reset_state(&mut self, gpu: &Gpu) {
        self.zero_state(gpu);
        self.reset_caches(gpu);
    }

    /// Start the recurrence over at the next forward, keeping everything already
    /// cached.
    pub fn zero_state(&mut self, _gpu: &Gpu) {
        self.zero_state_keep();
    }

    pub(super) fn zero_state_keep(&mut self) {
        if let Some(st) = self.carry_state.take() {
            self.state_spare = Some(st);
        }
    }

    /// Drop the caches of an already-unwound sweep, keeping `C`/`n`/`m` — so the next
    /// forward continues this recurrence. See [`Cell::reset_caches`].
    pub fn reset_caches(&mut self, _gpu: &Gpu) {
        self.frames.reset();
    }

    /// Drop the carried BPTT state, so the next backward starts with no incoming
    /// gradient from the right. Call before the rightmost chunk's backward.
    pub fn reset_bptt(&mut self, _gpu: &Gpu) {
        if let Some(d) = self.carry_dstate.take() {
            self.dstate_spare = Some(d);
        }
    }

    /// See [`Cell::graph_parts`]: the flags that pick the launches, and the carried
    /// state the call reads or writes in place.
    pub fn graph_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        use cudarc::driver::DevicePtr;
        let addr = |t: &GTensor<f32>| t.buf.device_ptr(&gpu.stream).0;
        out.extend([
            u64::from(self.carry),
            u64::from(self.recompute),
            self.chunk as u64,
            self.reset_mask,
        ]);
        // Without a mask the reset rows are launch arguments.
        if self.reset_mask == 0 {
            out.extend(self.resets.iter().map(|&r| r as u64 + 1));
        }
        // A forward from zero writes its final state into the spare.
        match (&self.carry_state, &self.state_spare) {
            (Some(st), _) => out.extend([1, addr(&st.c), addr(&st.n), addr(&st.m)]),
            (None, Some(st)) => out.extend([2, addr(&st.c), addr(&st.n), addr(&st.m)]),
            (None, None) => out.push(0),
        }
        if backward {
            for d in [&self.carry_dstate, &self.dstate_spare] {
                match d {
                    Some(d) => out.extend([1, addr(&d.dc), addr(&d.dn)]),
                    None => out.push(0),
                }
            }
        }
    }

    /// See [`Cell::replayed`]. A forward leaves `carry_state` in its own buffers; a
    /// backward moves the BPTT state the way [`backward_saved`](Self::backward_saved)
    /// does.
    pub fn replayed(&mut self, backward: bool) {
        if !backward && self.carry && self.carry_state.is_none() {
            self.carry_state = self.state_spare.take();
        }
        if backward {
            let carried = if self.carry {
                self.carry_dstate.take()
            } else {
                None
            };
            let d = carried.or_else(|| self.dstate_spare.take());
            if self.carry {
                self.carry_dstate = d;
            } else {
                self.dstate_spare = d;
            }
        }
    }

    /// Where documents start inside the next call. See [`Cell::set_resets`].
    pub fn set_resets(&mut self, r: &Resets) {
        self.resets.clone_from(&r.rows);
        self.reset_mask = r.mask;
    }

    /// Retained activation bytes split `(saved_cache, other)`.
    pub fn act_split(&self) -> (usize, usize) {
        let saved = self.frames.device_bytes();
        let (_, all) = self.retained_bytes();
        (saved, all - saved)
    }

    /// Release everything a forward left behind that no backward will read: the
    /// frames, and each projection's saved input and bf16 staging.
    pub fn drop_all_act(&mut self, gpu: &Gpu) {
        self.frames.release();
        for l in [&mut self.lin_qkvo, &mut self.lin_gates, &mut self.lin_out] {
            l.drop_saved_act(gpu);
        }
        self.headnorm.drop_saved_act();
    }
}
