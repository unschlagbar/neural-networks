//! The block forward: norm, cell, residual, norm, SwiGLU FFN, residual.

use super::cell::Cell;
use super::{Block, FfnSaved, phase};
use crate::gpu::arena::TrainingCache;
use crate::gpu::graph;
use crate::gpu::offload::OrScratch;
use crate::gpu::{GTensor, Gpu, ops};

impl<C: Cell> Block<C> {
    /// Forward over `[B, T, H]` → `out` `[B, T, H]`. They must not alias: `input` is
    /// read from the caller's buffer, so writing `out` over it corrupts the residual.
    pub fn forward(
        &mut self,
        gpu: &Gpu,
        input: &GTensor<f32>,
        out: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        assert_eq!(input.rank, 3, "Block::forward expects [B, T, H]");
        let (b, t, h) = (input.shape[0], input.shape[1], input.shape[2]);
        assert_eq!(h, self.hidden, "Block::forward — hidden mismatch");
        assert_eq!(out.dims(), input.dims(), "Block::forward — output shape");

        let n = b * t;
        self.last_shape = (b, t);
        let bytes = self.frame_bytes(gpu, b, t);
        let mut f = self.frames.push(gpu, bytes, self.carry && !self.forward_only);
        if graph::Sweep::current() == graph::Sweep::Dry {
            self.cell.replayed(false);
            self.frames.pushed(gpu);
            return;
        }
        let mut sv = self.carve(gpu, &mut f, b, t);

        let x_flat = GTensor::view(gpu, &input.buf, 0, &[n, h]);

        self.pre_norm1
            .forward_slab_saved(gpu, input, None, &mut sv.norm1_out, &mut sv.norm1);
        let mut cell_tmp = (!C::NEEDS_Y).then(|| cache.temps.get::<f32>(gpu, &[b, t, h]));
        let cell_out: &mut GTensor<f32> = match (&mut sv.cell_out, &mut cell_tmp) {
            (Some(saved), _) => saved,
            (None, Some(tmp)) => tmp,
            (None, None) => unreachable!("carve keeps cell_out exactly when NEEDS_Y"),
        };
        let (cf, _cb) = self.cell.phase_buckets();
        cf.timed(gpu, || {
            self.cell
                .forward_saved(gpu, &sv.norm1_out, cell_out, &mut sv.cell, cache)
        });

        let cell_flat = GTensor::view(gpu, &cell_out.buf, 0, &[n, h]);
        let mut z = cache.temps.get::<f32>(gpu, &[n, h]);

        self.pre_norm2.forward_slab_saved(
            gpu,
            &x_flat,
            Some((&cell_flat, &mut z)),
            &mut sv.norm2_out,
            &mut sv.norm2,
        );
        drop((cell_flat, cell_tmp));
        let ffn_tmp = |saved: &Option<ops::SlabBuf>| {
            saved
                .is_none()
                .then(|| ops::SlabAt::temp(gpu, &cache.temps, &[n, self.up], self.narrow))
        };
        let mut gate_tmp = ffn_tmp(&sv.ffn.gate_pre);
        let mut value_tmp = ffn_tmp(&sv.ffn.value);
        let mut mixed_tmp = ffn_tmp(&sv.ffn.mixed);
        let FfnSaved { gate_pre, value, mixed } = &mut sv.ffn;
        let gate_pre = gate_pre.or_scratch(gate_tmp.as_mut().map(|t| &mut t.x));
        let value = value.or_scratch(value_tmp.as_mut().map(|t| &mut t.x));
        let mixed = mixed.or_scratch(mixed_tmp.as_mut().map(|t| &mut t.x));
        let norm2_out = &sv.norm2_out;
        phase::Bucket::FfnFwd.timed(gpu, || {
            self.lin_gate.forward_slab_slab(gpu, norm2_out, gate_pre);
            self.lin_value.forward_slab_slab(gpu, norm2_out, value);
            gpu.swiglu().forward_slab(gate_pre, value, mixed);
            out.reshape_to(&[n, h]);
            self.lin_down.forward_slab_lhs_resid(gpu, mixed, &z, out);
        });
        out.reshape_to(&[b, t, h]);
        drop((z, mixed_tmp, gate_tmp, value_tmp, sv));
        self.frames.pushed(gpu);
    }
}
