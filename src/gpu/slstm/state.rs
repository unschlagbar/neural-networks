//! The state an sLSTM keeps between calls: carried `h/c/n/m`, the BPTT channels, document resets, and the activation bookkeeping.

use crate::gpu::block::Resets;
use crate::gpu::{GTensor, Gpu};
use super::{SLstm, SlstmSaved};

impl SLstm {
    /// Forward-cache extremes of the last standalone sweep: `(min |n|, max |c|,
    /// max |c/n|)`. See [`extremes_of`](Self::extremes_of).
    pub fn state_extremes(&self, gpu: &Gpu) -> Option<(f32, f32, f32)> {
        let mut f = self.frames.recent(gpu)?;
        let (b, t) = self.last_shape;
        Some(Self::extremes_of(gpu, &self.carve(gpu, &mut f, b, t)))
    }

    /// `(min |n|, max |c|, max |c/n|)` over a saved sweep.
    pub fn extremes_of(gpu: &Gpu, sv: &SlstmSaved) -> (f32, f32, f32) {
        let slabs = &sv.slabs;
        let mut scratch = GTensor::uninit(gpu, slabs.n.dims());
        let n = slabs.n.as_f32(gpu, &mut scratch).to_host(gpu).data.to_vec();
        let mut scratch = GTensor::uninit(gpu, slabs.c.dims());
        let c = slabs.c.as_f32(gpu, &mut scratch).to_host(gpu).data.to_vec();
        let min_n = n.iter().map(|v| v.abs()).fold(f32::INFINITY, f32::min);
        let max_c = c.iter().map(|v| v.abs()).fold(0.0, f32::max);
        let max_ratio = c
            .iter()
            .zip(&n)
            .map(|(a, b)| (a / b).abs())
            .fold(0.0, f32::max);
        (min_n, max_c, max_ratio)
    }

    pub fn set_carry(&mut self, carry: bool) {
        self.carry = carry;
    }

    /// Zero the carried **forward** state, so the next `forward` starts the recurrence
    /// from scratch whatever `carry` says.
    pub fn reset_state(&mut self, gpu: &Gpu) {
        self.zero_state(gpu);
        self.reset_caches(gpu);
    }

    /// The carried `h`, `c`, `n`, `m`, moved out; the cell is left with none,
    /// as before its first forward.
    pub fn take_carried(&mut self, gpu: &Gpu) -> [GTensor<f32>; 4] {
        [
            &mut self.h_state,
            &mut self.c_state,
            &mut self.n_state,
            &mut self.m_state,
        ]
        .map(|s| std::mem::replace(s, GTensor::zeros(gpu, &[0, 0])))
    }

    pub fn put_carried(&mut self, [h, c, n, m]: [GTensor<f32>; 4]) {
        (self.h_state, self.c_state, self.n_state, self.m_state) = (h, c, n, m);
    }

    /// Start the recurrence over at the next forward, keeping everything already
    /// cached.
    pub fn zero_state(&mut self, gpu: &Gpu) {
        for s in [
            &mut self.h_state,
            &mut self.c_state,
            &mut self.n_state,
            &mut self.m_state,
        ] {
            if !s.is_empty() {
                s.zero_(gpu);
            }
        }
    }

    /// Drop the caches of an already-unwound sweep, keeping `h`/`c`/`n`/`m` — so the
    /// next forward continues this recurrence. See [`Cell::reset_caches`].
    pub fn reset_caches(&mut self, _gpu: &Gpu) {
        self.frames.reset();
    }

    /// Zero the carried **BPTT** channels, so the next `backward` starts with no
    /// incoming gradient from the right. Call before the rightmost chunk's backward.
    pub fn reset_bptt(&mut self, gpu: &Gpu) {
        for s in [&mut self.dh_bptt, &mut self.dc_bptt, &mut self.dn_bptt] {
            if !s.is_empty() {
                s.zero_(gpu);
            }
        }
    }

    /// Where documents start inside the next call. See [`Cell::set_resets`](super::block::Cell::set_resets).
    pub fn set_resets(&mut self, r: &Resets) {
        self.resets.clone_from(r);
    }

    /// Retained activation bytes split `(saved_cache, other)`.
    pub fn act_split(&self) -> (usize, usize) {
        let saved = self.frames.device_bytes();
        let (_, all) = self.retained_bytes();
        (saved, all - saved)
    }

    /// Release this cell's frames and its post-norm's slot.
    pub fn drop_all_act(&mut self) {
        self.frames.release();
        self.post_norm.drop_saved_act();
    }
}
