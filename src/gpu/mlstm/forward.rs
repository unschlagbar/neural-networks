//! The mLSTM forward: projections, gates, the chunkwise or fused recurrence, the head norm and output gate.

use super::{DOC_RESET_FGATE, MLstm, MlstmSaved};
use crate::gpu::arena::TrainingCache;
use crate::gpu::offload::Frame;
use crate::gpu::offload::OrScratch;
use crate::gpu::ops::SlabBuf;
use crate::gpu::{GTensor, Gpu, ops};

impl MLstm {
    /// Forward over `[B, T, in]` → `[B, T, d]`, saving into a frame of this cell's own.
    /// See [`forward_saved`](Self::forward_saved).
    pub fn forward(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        out: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        let (b, t) = (x.shape[0], x.shape[1]);
        let mut m = Frame::measure();
        self.carve(gpu, &mut m, b, t);
        if !self.carry {
            self.frames.reset();
        }
        let mut f = self.frames.push(gpu, m.bytes());
        let mut sv = self.carve(gpu, &mut f, b, t);
        let xs = SlabBuf::F32(GTensor::view(gpu, &x.buf, 0, x.dims()));
        self.forward_saved(gpu, &xs, out, &mut sv, cache);
    }

    /// Forward over `[B, T, in]` → `[B, T, d]`, saving into `sv`.
    pub fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        out: &mut GTensor<f32>,
        sv: &mut MlstmSaved,
        cache: &TrainingCache,
    ) {
        let xd = x.dims();
        assert_eq!(xd.len(), 3, "MLstm::forward expects [B, T, in]");
        let (batch, t, inp) = (xd[0], xd[1], xd[2]);
        assert_eq!(
            inp, self.input_size,
            "MLstm::forward — input width mismatch"
        );
        let dim = self.d;
        assert_eq!(out.dims(), [batch, t, dim], "MLstm::forward — output shape");
        let rows = batch * t;
        let shape = self.shape(batch, t);

        let xv = x.view(gpu, &[rows, inp]);

        let mut xh_tmp = sv.xh.is_none().then(|| {
            ops::SlabAt::temp(
                gpu,
                &cache.temps,
                &self.xh_dims(rows),
                gpu.kernels.slab_bf16,
            )
        });
        let xh = sv.xh.or_scratch(xh_tmp.as_mut().map(|t| &mut t.x));

        let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
        self.lin_qkvo.forward_slab_slab(gpu, &xf.x, xh);
        self.lin_gates.forward_slab_lhs(gpu, &xf.x, &mut sv.gates);
        drop(xf);
        // The frame keeps the forced logits, so backward's recompute sees the same gates.
        self.force_forget(gpu, &mut sv.gates, batch);

        let cst_tmp = (!sv.fused.stateless()).then(|| {
            let tmp = cache.temps.get_chunk::<f32>(gpu, &[sv.fused.states_len()]);
            sv.fused.bind_states(gpu, &tmp);
            tmp
        });
        let mut avec = cache
            .temps
            .get_small::<f32>(gpu, &[shape.bh(), sv.fused.nc, sv.fused.l]);
        gpu.mlstm().fused_fw_into(
            xh,
            &sv.gates,
            if self.carry {
                self.carry_state.as_ref()
            } else {
                None
            },
            shape,
            &mut sv.fused,
            &mut avec,
        );
        drop(avec);
        if self.carry {
            if self.carry_state.is_none() {
                self.carry_state = self.state_spare.take();
            }
            sv.fused
                .final_state_into(gpu, shape.bh(), self.dhv, self.dqk, &mut self.carry_state);
        }
        sv.fused.unbind_states();
        drop(cst_tmp);
        // Narrow when `lin_out`'s GEMM reads bf16: it is the only reader.
        let mut hconcat =
            ops::SlabAt::temp(gpu, &cache.temps, &[rows, dim], self.hconcat_narrow(gpu));
        if gpu
            .mlstm()
            .headnorm_ogate_fits(self.dhv, &sv.fused.ytil, xh, &hconcat.x)
        {
            gpu.mlstm().headnorm_ogate_fwd(
                &sv.fused.ytil,
                &self.headnorm.gamma,
                xh,
                self.o_off(),
                self.heads,
                crate::gpu::rms_norm::EPS,
                &mut sv.headnorm.inv_rms,
                sv.yhat.as_mut(),
                &mut hconcat.x,
            );
        } else {
            let mut yhat_tmp = sv
                .yhat
                .is_none()
                .then(|| cache.temps.get::<f32>(gpu, &[rows, dim]));
            let yhat = sv.yhat.or_scratch(yhat_tmp.as_deref_mut());
            // `ytil` comes out `[rows, d]` already; the head norm only needs it widened.
            let mut h_tilde = cache.temps.get::<f32>(gpu, &[rows, dim]);
            self.headnorm.forward_saved(
                gpu,
                sv.fused.ytil.as_f32(gpu, &mut h_tilde),
                yhat,
                &mut sv.headnorm,
            );
            drop(h_tilde);
            gpu.mlstm()
                .ogate_fwd(xh, yhat, &mut hconcat.x, self.o_off());
        }
        out.reshape_to(&[rows, dim]);
        self.lin_out.forward_slab_lhs(gpu, &hconcat.x, out);
        out.reshape_to(&[batch, t, dim]);
    }

    /// Overwrite the forget-gate logit of every reset row with [`DOC_RESET_FGATE`].
    pub(super) fn force_forget(&self, gpu: &Gpu, gates: &mut GTensor<f32>, batch: usize) {
        self.fill_reset_rows(gpu, gates, batch, DOC_RESET_FGATE);
    }

    /// Set the forget-gate columns of `g` (`[rows, 2·heads]`) at the reset rows to `v`.
    /// With a device mask the launch is the same whichever rows those are.
    pub(super) fn fill_reset_rows(&self, gpu: &Gpu, g: &mut GTensor<f32>, batch: usize, v: f32) {
        let h = self.heads;
        if self.reset_mask != 0 {
            assert_eq!(batch, 1, "MLstm: document resets on a batched call");
            gpu.elem()
                .fill_rows_mask(g, self.reset_mask, g.rows(), 2 * h, h, h, v);
        } else if !self.resets.is_empty() {
            assert_eq!(batch, 1, "MLstm: document resets on a batched call");
            gpu.elem().fill_rows(g, &self.resets, 2 * h, h, h, v);
        }
    }
}
