//! The block backward.

use super::cell::Cell;
use super::{Block, FfnSaved, phase};
use crate::gpu::arena::TrainingCache;
use crate::gpu::graph;
use crate::gpu::offload::OrScratch;
use crate::gpu::{GTensor, Gpu, ops};

impl<C: Cell> Block<C> {
    /// Backward over `[B, T, H]` → `dx` `[B, T, H]`.
    /// `dy` and `dx` must not alias, for the reason given on [`forward`](Self::forward).
    pub fn backward(
        &mut self,
        gpu: &Gpu,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        let (b, t) = (dy.shape[0], dy.shape[1]);
        let (h, u) = (self.hidden, self.up);
        let n = b * t;
        assert_eq!(dx.dims(), [b, t, h], "Block::backward — dx shape");
        let mut f = self.frames.pop(gpu);
        if graph::Sweep::current() == graph::Sweep::Dry {
            self.cell.replayed(true);
            self.frames.popped(gpu);
            return;
        }
        let mut sv = self.carve(gpu, &mut f, b, t);

        let dy_flat = GTensor::view(gpu, &dy.buf, 0, &[n, h]);

        // Residual 2.
        let ffn_t0 = phase::Bucket::enabled().then(|| {
            gpu.stream.synchronize().expect("sync");
            std::time::Instant::now()
        });
        let ffn_tmp = |saved: &Option<ops::SlabBuf>| {
            saved
                .is_none()
                .then(|| ops::SlabAt::temp(gpu, &cache.temps, &[n, u], self.narrow))
        };
        let mut gate_tmp = ffn_tmp(&sv.ffn.gate_pre);
        let mut value_tmp = ffn_tmp(&sv.ffn.value);
        let mut mixed_tmp = ffn_tmp(&sv.ffn.mixed);
        let FfnSaved { gate_pre, value, mixed } = &mut sv.ffn;
        if gate_pre.is_none() {
            // Same GEMMs and bias epilogue as the forward, so the same bits.
            let gate_pre = gate_pre.or_scratch(gate_tmp.as_mut().map(|t| &mut t.x));
            self.lin_gate.forward_slab_slab(gpu, &sv.norm2_out, gate_pre);
            let value = value.or_scratch(value_tmp.as_mut().map(|t| &mut t.x));
            self.lin_value.forward_slab_slab(gpu, &sv.norm2_out, value);
        }
        let gate_pre: &ops::SlabBuf = gate_pre.or_scratch(gate_tmp.as_mut().map(|t| &mut t.x));
        let value: &ops::SlabBuf = value.or_scratch(value_tmp.as_mut().map(|t| &mut t.x));
        let mixed = match (mixed.as_ref(), &mut mixed_tmp) {
            (Some(m), _) => m,
            (None, Some(t)) => {
                gpu.swiglu().forward_slab(gate_pre, value, &mut t.x);
                &t.x
            }
            (None, None) => unreachable!("carve keeps `mixed` unless it is rebuilt"),
        };
        // bf16 `d_mixed` when every FFN slab is narrow, so the fused SwiGLU backward
        // reads it; otherwise fp32 for the unfused one.
        let narrow_dm = self.narrow
            && gpu.kernels.slab_bf16
            && [mixed, value, gate_pre]
                .iter()
                .all(|s| matches!(s, ops::SlabBuf::Bf16(_)));
        let mut d_mixed = ops::SlabAt::temp(gpu, &cache.temps, &[n, u], narrow_dm);
        self.lin_down
            .backward_slab_x_slab(gpu, mixed, &dy_flat, &mut d_mixed.x, cache);
        let mut d_gate = ops::SlabAt::temp(gpu, &cache.temps, &[n, u], self.narrow);
        let mut d_value = ops::SlabAt::temp(gpu, &cache.temps, &[n, u], self.narrow);
        let db_done = gpu.swiglu().backward_colsum(
            &d_mixed.x,
            value,
            gate_pre,
            &mut d_gate.x,
            &mut d_value.x,
            &mut self.lin_gate.db,
            &mut self.lin_value.db,
            &cache.temps,
        )
        .is_some();
        if !db_done {
            let ops::SlabBuf::F32(dm) = &d_mixed.x else {
                unreachable!("a bf16 d_mixed always takes the fused backward")
            };
            gpu.swiglu().backward_into_slab(dm, value, gate_pre, &mut d_gate.x, &mut d_value.x);
        }
        drop((d_mixed, mixed_tmp, gate_tmp, value_tmp));
        let mut d_norm2_out = cache.temps.get::<f32>(gpu, &[n, h]);
        if db_done && matches!(sv.norm2_out, ops::SlabBuf::Bf16(_)) {
            self.lin_gate
                .backward_slab_xy_db_done(gpu, &sv.norm2_out, &d_gate.x, &mut d_norm2_out, 0.0);
            self.lin_value
                .backward_slab_xy_db_done(gpu, &sv.norm2_out, &d_value.x, &mut d_norm2_out, 1.0);
        } else {
            assert!(!db_done, "Block::backward — bf16 FFN deltas against an fp32 norm2_out");
            self.lin_gate
                .backward_slab_xy(gpu, &sv.norm2_out, &d_gate.x, &mut d_norm2_out, 0.0, cache);
            self.lin_value
                .backward_slab_xy(gpu, &sv.norm2_out, &d_value.x, &mut d_norm2_out, 1.0, cache);
        }
        if let Some(t0) = ffn_t0 {
            gpu.stream.synchronize().expect("sync");
            phase::Bucket::FfnBwd.add(t0.elapsed().as_nanos() as u64);
        }
        drop((d_gate, d_value));

        let mut d_z = cache.temps.get::<f32>(gpu, &[n, h]);
        self.pre_norm2.backward_slab_saved(
            gpu,
            &d_norm2_out,
            &sv.norm2_out,
            &sv.norm2,
            Some(&dy_flat),
            &mut d_z,
            cache,
        );
        drop(d_norm2_out);

        let d_cell_out = GTensor::view(gpu, &d_z.buf, 0, &[b, t, h]);
        let mut d_cell_in = cache.temps.get::<f32>(gpu, &[b, t, h]);
        let (_cf, cb) = self.cell.phase_buckets();
        cb.timed(gpu, || {
            self.cell.backward_saved(
                gpu,
                &sv.norm1_out,
                sv.cell_out.as_ref(),
                &d_cell_out,
                &mut d_cell_in,
                &mut sv.cell,
                cache,
            )
        });
        drop(d_cell_out);
        d_cell_in.reshape_to(&[n, h]);
        // x feeds pre_norm1 (cell path) and the z = x + cn residual.
        dx.reshape_to(&[n, h]);
        self.pre_norm1.backward_slab_saved(
            gpu,
            &d_cell_in,
            &sv.norm1_out,
            &sv.norm1,
            Some(&d_z),
            dx,
            cache,
        );
        dx.reshape_to(&[b, t, h]);
        drop((d_cell_in, d_z, sv));
        self.frames.popped(gpu);
    }
}
