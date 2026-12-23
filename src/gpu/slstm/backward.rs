//! The sLSTM backward.

use super::{SLstm, SlstmSaved, step};
use crate::gpu::arena::TrainingCache;
use crate::gpu::block::phase;
use crate::gpu::ops::{self, SlabBuf};
use crate::gpu::{GTensor, Gpu};
pub use step::SlstmSlabs;

impl SLstm {
    /// Backward into a freshly allocated `dx` `[B, T, in]`. `y` is the forward output,
    /// as for [`backward`](Self::backward).
    pub fn backward_alloc(
        &mut self,
        gpu: &Gpu,
        y: &GTensor<f32>,
        dy: &GTensor<f32>,
        cache: &TrainingCache,
    ) -> GTensor<f32> {
        let mut dx = GTensor::uninit(gpu, &[dy.shape[0], dy.shape[1], self.input]);
        self.backward(gpu, y, dy, &mut dx, cache);
        dx
    }

    /// Backward over the whole sequence, reading the frame the matching
    /// [`forward`](Self::forward) pushed. See [`backward_saved`](Self::backward_saved).
    pub fn backward(
        &mut self,
        gpu: &Gpu,
        y: &GTensor<f32>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        let mut f = self.frames.pop(gpu);
        let (b, t) = (dy.shape[0], dy.shape[1]);
        let mut sv = self.carve(gpu, &mut f, b, t);
        let xs = self.carve_x(gpu, &mut f, b, t);
        self.backward_saved(gpu, &xs, y, dy, dx, &mut sv, cache);
    }

    /// Backward over the whole sequence. `dy` is `[B, T, H]`, `dx` is the caller's
    /// `[B, T, in]` output. Accumulates weight/bias grads.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        y: &GTensor<f32>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut SlstmSaved,
        cache: &TrainingCache,
    ) {
        assert_eq!(dy.rank, 3, "SLstm::backward expects [B, T, H]");
        let (b, t, h) = (dy.shape[0], dy.shape[1], dy.shape[2]);
        assert_eq!(h, self.hidden, "SLstm::backward — hidden mismatch");
        assert_eq!(dx.dims(), [b, t, self.input], "SLstm::backward — dx shape");
        assert_eq!(x.dims(), [b, t, self.input], "SLstm::backward — x shape");
        let inp = self.input;
        let h4 = 4 * h;
        let n = b * t;
        let SlstmSaved { g, slabs, post } = sv;

        let carry = self.carry && self.dh_bptt.dims() == [b, h];
        for buf in [&mut self.dh_bptt, &mut self.dc_bptt, &mut self.dn_bptt] {
            if !carry {
                buf.fit_zeros(gpu, &[b, h]);
            }
        }

        let mut dy_buf = std::mem::take(&mut self.dy_buf);
        let d_out = dy_buf.get_grown(gpu, &[b, t, h]);
        phase::Bucket::SlstmCopyBwd.timed(gpu, || {
            self.post_norm
                .backward_saved(gpu, dy, y, post, None, d_out, cache);
        });

        phase::Bucket::SlstmLoopBwd.timed(gpu, || {
            self.bwd_loop(gpu, d_out, g, slabs, t, cache);
        });
        self.dy_buf = dy_buf;

        g.reshape_to(&[n, h4]);
        let dg = &*g;
        dx.reshape_to(&[n, inp]);
        slabs.h_prev.shrink_to(&[n, h]);
        let wx = &self.wx;
        let dwx = &mut self.dwx;
        let dwhr = &mut self.dwhr;
        let gemm_dx = &mut self.gemm_dx;
        let xv = x.view(gpu, &[n, inp]);
        let xs = xv.at_width(gpu, self.bf16, &cache.temps);
        phase::Bucket::SlstmGemmBwd.timed(gpu, || {
            match (&xs.x, &slabs.h_prev) {
                (SlabBuf::Bf16(xb), SlabBuf::Bf16(hb)) => {
                    gemm_dx.run_slstm_backward(gpu, xb, hb, dg, wx, dwx, dwhr, dx)
                }
                (x, hp) => {
                    match x {
                        SlabBuf::Bf16(xb) => {
                            gemm_dx.run_backward_staged_x(gpu, xb, dg, wx, dwx, dx, 0.0)
                        }
                        SlabBuf::F32(xf) => {
                            gpu.matmul().nt_into(dg, wx, dx, 0.0);
                            gpu.matmul().tn_into(xf, dg, dwx, 1.0);
                        }
                    }
                    let mut scratch = cache.temps.get::<f32>(gpu, &[n, h]);
                    let hf = hp.as_f32(gpu, &mut scratch);
                    gpu.matmul().tn_into(hf, dg, dwhr, 1.0);
                }
            }
        });

        let dbcat = &mut self.dbcat;
        phase::Bucket::SlstmGemmBwd.timed(gpu, || {
            gpu.reduce().add_col_sum(dbcat, dg, &cache.temps);
        });

        dx.reshape_to(&[b, t, inp]);
    }

    /// The backward time loop — time-fused on the same terms as [`Self::fwd_loop`].
    pub(super) fn bwd_loop(
        &mut self,
        gpu: &Gpu,
        dy: &GTensor<f32>,
        g: &mut GTensor<f32>,
        slabs: &SlstmSlabs,
        t: usize,
        cache: &TrainingCache,
    ) {
        let b = dy.shape[0];
        if self.fuses_at(b, t)
            && gpu.slstm().fused_time_bwd(
                &self.whr,
                dy,
                g,
                &mut self.dh_bptt,
                &mut self.dc_bptt,
                &mut self.dn_bptt,
                slabs,
                t,
                self.resets.mask,
            )
        {
            return;
        }
        if self.resets.is_empty()
            && self.batches_at(gpu, b)
            && gpu.slstm().batched_bwd(
                &self.whr,
                dy,
                g,
                &mut self.dh_bptt,
                &mut self.dc_bptt,
                &mut self.dn_bptt,
                slabs,
                t,
                &cache.temps,
            )
        {
            return;
        }
        self.bwd_steps(gpu, dy, g, slabs, t);
    }

    pub(super) fn bwd_steps(
        &mut self,
        gpu: &Gpu,
        dy: &GTensor<f32>,
        g: &mut GTensor<f32>,
        slabs: &SlstmSlabs,
        t: usize,
    ) {
        let (b, h) = (self.dc_bptt.rows(), self.dc_bptt.cols());
        self.dgh.fit(gpu, &[b, 4 * h]);
        let mut resets = self.resets.rows.iter().rev().copied().peekable();
        for step in (0..t).rev() {
            let reset = resets.next_if_eq(&step).is_some();
            gpu.slstm().step_fused_bwd(
                dy,
                g,
                &mut self.dgh,
                &self.dh_bptt,
                slabs,
                &mut self.dc_bptt,
                &mut self.dn_bptt,
                step,
                reset,
            );
            // A reset step read no `h_{t-1}`, so nothing reaches it through `Wh`.
            if reset {
                self.dh_bptt.zero_(gpu);
                continue;
            }
            let Self {
                gemm_h,
                dgh,
                whr,
                dh_bptt,
                ..
            } = self;
            match dgh {
                ops::SlabBuf::Bf16(d) => {
                    gemm_h.run_staged_lhs(gpu, ops::MmForm::Nt, d, whr, dh_bptt, 0.0)
                }
                ops::SlabBuf::F32(d) => gpu.matmul().nt_into(d, whr, dh_bptt, 0.0),
            }
        }
    }
}
