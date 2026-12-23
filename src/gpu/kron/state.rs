//! The state a [`KronLstm`] keeps between calls: the carried recurrent state, the
//! state gradient handed between backward calls, and document resets.

use super::KronLstm;
use crate::gpu::block::Resets;
use crate::gpu::{GTensor, Gpu};

impl KronLstm {
    pub fn set_carry(&mut self, carry: bool) {
        self.carry = carry;
        if !carry {
            if let Some(st) = self.carry_state.take() {
                self.state_spare = Some(st);
            }
            self.dlive = false;
        }
    }

    /// The backward's hand-over of the state gradient to the call on its left.
    pub(super) fn advance_dstate(&mut self) {
        if self.carry {
            self.dcur = 1 - self.dcur;
            self.dlive = true;
        }
    }

    /// See [`Cell::graph_parts`](crate::gpu::block::Cell::graph_parts): the flags that
    /// pick the launches, the reset rows, and the carried state and scratch the call
    /// reads or writes in place.
    pub fn graph_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        let addr = |t: &Option<GTensor<f32>>| t.as_ref().map_or(0, |t| t.dev_addr(gpu));
        out.extend([
            u64::from(self.carry),
            u64::from(self.recompute),
            self.reset_mask,
        ]);
        if self.reset_mask == 0 {
            out.push(self.resets.len() as u64);
            out.extend(self.resets.iter().map(|&r| r as u64));
        }
        // A forward from zero writes its final state into the spare.
        match (&self.carry_state, &self.state_spare) {
            (Some(_), _) => out.extend([1, addr(&self.carry_state)]),
            (None, Some(_)) => out.extend([2, addr(&self.state_spare)]),
            (None, None) => out.push(0),
        }
        if backward {
            out.extend([u64::from(self.dlive), self.dcur as u64]);
            out.extend([addr(&self.dstate[0]), addr(&self.dstate[1])]);
        }
    }

    /// See [`Cell::replayed`](crate::gpu::block::Cell::replayed): the host-side state a
    /// call leaves behind.
    pub fn replayed(&mut self, backward: bool) {
        if backward {
            self.advance_dstate();
        } else if self.carry && self.carry_state.is_none() {
            self.carry_state = self.state_spare.take();
        }
    }

    pub fn reset_state(&mut self) {
        if let Some(st) = self.carry_state.take() {
            self.state_spare = Some(st);
        }
        self.frames.reset();
    }

    /// Every backward sweep starts on the same buffer, so its graph's key does not
    /// alternate with the parity of the previous sweep's calls.
    pub fn reset_bptt(&mut self) {
        self.dlive = false;
        self.dcur = 0;
    }

    pub fn set_resets(&mut self, r: &Resets) {
        self.resets.clone_from(&r.rows);
        self.reset_mask = r.mask;
    }
}
