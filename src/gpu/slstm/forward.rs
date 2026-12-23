//! The sLSTM forward, and which kernel path a call shape takes: per-step, time-fused or batch-parallel.

use super::{FUSED_MAX_B, FUSED_MIN_T, SB_MIN_B, SLstm, SlstmSaved, step};
use crate::gpu::arena::TrainingCache;
use crate::gpu::block::phase;
use crate::gpu::offload::Frame;
use crate::gpu::ops::{self, SlabBuf};
use crate::gpu::{GTensor, Gpu};
pub use step::SlstmSlabs;

impl SLstm {
    /// Forward over a whole `[B, T, in]` sequence into `y` `[B, T, H]`, saving into a
    /// frame of this cell's own. See [`forward_saved`](Self::forward_saved).
    pub fn forward(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        y: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        let (b, t) = (x.shape[0], x.shape[1]);
        let mut m = Frame::measure();
        self.carve(gpu, &mut m, b, t);
        self.carve_x(gpu, &mut m, b, t);
        if !self.carry {
            self.frames.reset();
        }
        let mut f = self.frames.push(gpu, m.bytes());
        let mut sv = self.carve(gpu, &mut f, b, t);
        let mut xs = self.carve_x(gpu, &mut f, b, t);
        xs.store(gpu, x);
        self.forward_saved(gpu, &xs, y, &mut sv, cache);
    }

    /// Forward over a whole `[B, T, in]` sequence into `y` `[B, T, H]`, saving into `sv`.
    pub fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        y: &mut GTensor<f32>,
        sv: &mut SlstmSaved,
        cache: &TrainingCache,
    ) {
        let xd = x.dims();
        assert_eq!(xd.len(), 3, "SLstm::forward expects [B, T, in]");
        let (b, t, inp) = (xd[0], xd[1], xd[2]);
        assert_eq!(inp, self.input, "SLstm::forward — input width mismatch");
        assert_eq!(
            y.dims(),
            [b, t, self.hidden],
            "SLstm::forward — output shape"
        );
        let h = self.hidden;
        let h4 = 4 * h;
        let n = b * t;
        self.last_shape = (b, t);

        let carry = self.carry && self.h_state.dims() == [b, h];
        for s in [
            &mut self.h_state,
            &mut self.c_state,
            &mut self.n_state,
            &mut self.m_state,
        ] {
            s.fit_uninit(gpu, &[b, h]);
        }

        let SlstmSaved { g, slabs, post } = sv;

        g.reshape_to(&[n, h4]);
        let (gemm_x, wx_w) = (&mut self.gemm_x, &self.wx);
        let xv = x.view(gpu, &[n, inp]);
        let xs = xv.at_width(gpu, self.bf16, &cache.temps);
        phase::Bucket::SlstmGemmFwd.timed(gpu, || match &xs.x {
            SlabBuf::Bf16(xb) => gemm_x.run_staged_lhs(gpu, ops::MmForm::Nn, xb, wx_w, g, 0.0),
            SlabBuf::F32(xf) => gpu.matmul().nn_into(xf, wx_w, g, 0.0),
        });
        drop(xs);
        g.reshape_to(&[b, t, h4]);

        let mut out_buf = std::mem::take(&mut self.out_buf);
        let out = out_buf.get_grown(gpu, &[b, t, h]);
        phase::Bucket::SlstmLoopFwd.timed(gpu, || {
            self.fwd_loop(gpu, g, slabs, out, t, carry, cache);
        });

        phase::Bucket::SlstmCopyFwd.timed(gpu, || {
            self.post_norm.forward_saved(gpu, out, y, post);
        });
        self.out_buf = out_buf;
    }

    /// The forward time loop: one cooperative launch when T is long enough, else
    /// step by step.
    pub(super) fn fwd_loop(
        &mut self,
        gpu: &Gpu,
        g: &mut GTensor<f32>,
        slabs: &mut SlstmSlabs,
        out: &mut GTensor<f32>,
        t: usize,
        carry: bool,
        cache: &TrainingCache,
    ) {
        let b = self.h_state.rows();
        if self.fuses_at(b, t)
            && gpu.slstm().fused_time(
                &self.whr,
                g,
                &self.bcat,
                &mut self.c_state,
                &mut self.n_state,
                &mut self.m_state,
                &mut self.h_state,
                slabs,
                out,
                t,
                carry,
                self.resets.mask,
                &cache.temps,
            )
        {
            return;
        }
        if self.resets.is_empty()
            && self.batches_at(gpu, b)
            && gpu.slstm().batched_fwd(
                &self.whr,
                g,
                &self.bcat,
                &mut self.c_state,
                &mut self.n_state,
                &mut self.m_state,
                &mut self.h_state,
                slabs,
                out,
                t,
                carry,
                &cache.temps,
            )
        {
            return;
        }
        self.fwd_steps(gpu, g, slabs, out, t, carry);
    }

    /// The loop body, one timestep at a time.
    pub(super) fn fwd_steps(
        &mut self,
        gpu: &Gpu,
        g: &mut GTensor<f32>,
        slabs: &mut SlstmSlabs,
        out: &mut GTensor<f32>,
        t: usize,
        carry: bool,
    ) {
        let (b, h) = (self.h_state.rows(), self.h_state.cols());
        self.gh.fit_uninit(gpu, &[b, 4 * h]);
        self.h_narrow.fit(gpu, &[b, h]);
        if carry {
            let (h_narrow, h_state) = (&mut self.h_narrow, &self.h_state);
            h_narrow.store(gpu, h_state);
        }
        let mut resets = self.resets.rows.iter().copied().peekable();
        for step in 0..t {
            let reset = resets.next_if_eq(&step).is_some();
            let first = (step == 0 && !carry) || reset;
            if !first {
                let Self {
                    gemm_h,
                    h_narrow,
                    whr,
                    gh,
                    ..
                } = self;
                match h_narrow {
                    ops::SlabBuf::Bf16(h) => {
                        gemm_h.run_staged_lhs(gpu, ops::MmForm::Nn, h, whr, gh, 0.0)
                    }
                    ops::SlabBuf::F32(h) => gpu.matmul().nn_into(h, whr, gh, 0.0),
                }
            }
            gpu.slstm().step_fused(
                g,
                &self.gh,
                &self.bcat,
                &mut self.c_state,
                &mut self.n_state,
                &mut self.m_state,
                &mut self.h_state,
                &mut self.h_narrow,
                slabs,
                out,
                step,
                first,
            );
        }
    }

    /// Forward into a freshly allocated `[B, T, H]` — the by-value companion to
    /// [`forward`](Self::forward), used by tests and one-shot call sites.
    pub fn forward_alloc(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        cache: &TrainingCache,
    ) -> GTensor<f32> {
        let mut y: GTensor<f32> = GTensor::uninit(gpu, &[x.shape[0], x.shape[1], self.hidden]);
        self.forward(gpu, x, &mut y, cache);
        y
    }

    /// Whether a `[B, T, H]` sweep takes the **time-fused** path.
    pub fn fuses_at(&self, b: usize, t: usize) -> bool {
        t >= FUSED_MIN_T
            && self
                .force_fused_time
                .unwrap_or(b <= FUSED_MAX_B)
    }

    /// Whether a `[B, T, H]` sweep takes the **batch-parallel** fused path.
    pub fn batches_at(&self, gpu: &Gpu, b: usize) -> bool {
        self.force_batched.unwrap_or_else(|| {
            b >= SB_MIN_B && gpu.slstm().batched_pays(self.hidden, b)
        })
    }
}
