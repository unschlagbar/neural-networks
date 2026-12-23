//! bf16 staging of a layer's GEMM operands.

use crate::gpu::ops::*;
use crate::gpu::{GTensor, Gpu};

/// Reusable bf16 staging for a layer's GEMM operands: the layer keeps fp32 master
/// weights and narrows per use into these buffers, without allocating.
#[derive(Default)]
pub struct GemmBf16 {
    pub(crate) lhs: Option<crate::gpu::GTensor<u16>>,
    pub(crate) rhs: Option<crate::gpu::GTensor<u16>>,
    /// Narrowed copy of the layer's weight, reused until [`invalidate_w`](Self::invalidate_w):
    /// only an optimizer step changes it between GEMMs.
    pub(crate) w: Option<crate::gpu::GTensor<u16>>,
    /// Whether [`w`](Self::w) currently matches the fp32 weight.
    pub(crate) w_valid: bool,
    /// Narrowed copy of the layer's bias, for the epilogue path. Invalidated with
    /// `w` — an optimizer step writes both.
    pub(crate) b: Option<crate::gpu::GTensor<u16>>,
    /// `b` holds the current bias (cleared by `invalidate_w`, the buffer kept).
    pub(crate) b_valid: bool,
    pub(crate) generation: u64,
}

impl GemmBf16 {
    /// `slot` presented at `dims`, reallocated only when it is too small.
    fn fit<'s>(
        gpu: &Gpu,
        slot: &'s mut Option<crate::gpu::GTensor<u16>>,
        dims: &[usize],
    ) -> &'s mut crate::gpu::GTensor<u16> {
        let n: usize = dims.iter().product();
        match slot {
            Some(t) if t.capacity() >= n => t.shrink_to(dims),
            _ => *slot = Some(crate::gpu::GTensor::uninit(gpu, dims)),
        }
        slot.as_mut().expect("just filled")
    }

    /// `src` narrowed into `slot`.
    fn stage<'s>(
        gpu: &Gpu,
        slot: &'s mut Option<crate::gpu::GTensor<u16>>,
        src: &GTensor<f32>,
    ) -> &'s crate::gpu::GTensor<u16> {
        let t = Self::fit(gpu, slot, src.dims());
        t.store(gpu, src);
        t
    }

    pub const fn new() -> Self {
        Self {
            lhs: None,
            rhs: None,
            w: None,
            w_valid: false,
            b: None,
            b_valid: false,
            generation: 0,
        }
    }

    /// Mark the cached bf16 weight stale. **Must** be called by anything that writes
    /// the fp32 weight — an optimizer step, a checkpoint load, a manual overwrite.
    pub fn invalidate_w(&mut self) {
        self.w_valid = false;
        self.b_valid = false;
        self.generation += 1;
    }

    /// Bumped by every [`invalidate_w`](Self::invalidate_w): a call made at another
    /// value may restage.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Bring the cached bf16 weight (and bias, if given) up to date now, whichever of
    /// the layer's GEMMs runs next. A replayed graph reads these caches without
    /// restaging them.
    pub fn restage(&mut self, gpu: &Gpu, w: &GTensor<f32>, b: Option<&GTensor<f32>>) {
        if !gpu.matmul().bf16_enabled() {
            return;
        }
        self.stage_w(gpu, w);
        if let Some(b) = b {
            self.stage_b(gpu, b);
        }
    }

    /// Narrow the bias once and reuse it until invalidated, in place, so it keeps its
    /// device address across steps.
    fn stage_b(&mut self, gpu: &Gpu, b: &GTensor<f32>) -> &crate::gpu::GTensor<u16> {
        if !self.b_valid || self.b.as_ref().is_none_or(|t| t.dims() != b.dims()) {
            if self.b.as_ref().is_none_or(|t| t.dims() != b.dims()) {
                self.b = Some(crate::gpu::GTensor::uninit(gpu, b.dims()));
            }
            self.b.as_mut().expect("just filled").store(gpu, b);
            self.b_valid = true;
        }
        self.b.as_ref().expect("staged")
    }

    /// Narrow `w` once and reuse it until invalidated. See [`w`](Self::w).
    fn stage_w(&mut self, gpu: &Gpu, src: &GTensor<f32>) -> &crate::gpu::GTensor<u16> {
        // A shape change means a different tensor: treat it as a miss.
        let same_shape = self.w.as_ref().is_some_and(|t| t.dims() == src.dims());
        if !(self.w_valid && same_shape) {
            Self::stage(gpu, &mut self.w, src);
            self.w_valid = true;
        }
        self.w.as_ref().expect("staged")
    }

    /// Device bytes the staging buffers hold: capacity, which grows to the largest
    /// operand ever narrowed.
    pub fn retained_bytes(&self) -> usize {
        [&self.lhs, &self.rhs, &self.w]
            .iter()
            .filter_map(|s| s.as_ref())
            .map(|t| t.capacity() * 2)
            .sum()
    }

    /// Drop the staging buffers. The next `run` reallocates them.
    pub fn clear(&mut self) {
        self.clear_operands();
        self.w = None;
        self.w_valid = false;
        self.b = None;
        self.b_valid = false;
    }

    /// Drop only the buffers sized to the call (the narrowed activations), not the
    /// weight cache, which the next group needs again.
    pub fn clear_operands(&mut self) {
        self.lhs = None;
        self.rhs = None;
    }

    /// `Y = X·W + b` with a bf16 `Y`, bias in the epilogue. `x_b` is the caller's
    /// shared narrowed input; the weight and bias come from this cache.
    pub fn run_staged_lhs_bias(
        &mut self,
        gpu: &Gpu,
        x_b: &crate::gpu::GTensor<u16>,
        w: &GTensor<f32>,
        b: &GTensor<f32>,
        y: &mut crate::gpu::GTensor<u16>,
    ) {
        self.stage_b(gpu, b);
        self.stage_w(gpu, w);
        let rhs = self.w.as_ref().expect("staged");
        let bias = self.b.as_ref().expect("staged");
        gpu.matmul().bf16_bias_into(x_b, rhs, bias, y);
    }

    /// Narrow `a` and `b` into the owned staging buffers and run the GEMM.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        form: MmForm,
        a: &GTensor<f32>,
        b: &GTensor<f32>,
        c: &mut GTensor<f32>,
        beta: f32,
    ) {
        let lhs = Self::stage(gpu, &mut self.lhs, a);
        let rhs = Self::stage(gpu, &mut self.rhs, b);
        gpu.matmul().bf16_into(form, lhs, rhs, c, beta);
    }

    /// [`run`](Self::run) where the **right** operand is the layer's weight, taken from
    /// the cache instead of being narrowed again.
    pub fn run_wb(
        &mut self,
        gpu: &Gpu,
        form: MmForm,
        a: &GTensor<f32>,
        w: &GTensor<f32>,
        c: &mut GTensor<f32>,
        beta: f32,
    ) {
        Self::stage(gpu, &mut self.lhs, a);
        self.stage_w(gpu, w);
        let lhs = self.lhs.as_ref().expect("staged");
        let rhs = self.w.as_ref().expect("staged");
        gpu.matmul().bf16_into(form, lhs, rhs, c, beta);
    }

    /// `Y = X·W` where `X` is **already narrowed** to bf16 by the caller, so this
    /// launches no cast for it. The weight still comes from the cache.
    pub fn run_staged_lhs(
        &mut self,
        gpu: &Gpu,
        form: MmForm,
        lhs: &crate::gpu::GTensor<u16>,
        w: &GTensor<f32>,
        c: &mut GTensor<f32>,
        beta: f32,
    ) {
        let rhs = self.stage_w(gpu, w);
        gpu.matmul().bf16_into(form, lhs, rhs, c, beta);
    }

    /// `Y = X·W + b` into an fp32 `Y`, `X` already narrowed, the bias added in the
    /// cuBLASLt epilogue instead of seeding `Y` first. Falls back to the seeded form
    /// when Lt has no algorithm for the shape.
    pub fn run_staged_lhs_bias_f32(
        &mut self,
        gpu: &Gpu,
        lhs: &crate::gpu::GTensor<u16>,
        w: &GTensor<f32>,
        b: &GTensor<f32>,
        y: &mut GTensor<f32>,
    ) {
        let rhs = self.stage_w(gpu, w);
        if gpu
            .matmul()
            .bf16_lt(MmForm::Nn, lhs, rhs, None, y, 0.0, LtEpilogue::Bias(b))
        {
            return;
        }
        gpu.reduce().broadcast_row(y, b);
        self.run_staged_lhs(gpu, MmForm::Nn, lhs, w, y, 1.0);
    }

    /// `Y = X·W + b + resid` into an fp32 `Y`, `X` already narrowed: the residual is
    /// the GEMM's `C` and the bias its epilogue, so nothing seeds `Y` first. Falls
    /// back to seeding when Lt has no algorithm for the shape.
    pub fn run_staged_lhs_bias_resid_f32(
        &mut self,
        gpu: &Gpu,
        lhs: &crate::gpu::GTensor<u16>,
        w: &GTensor<f32>,
        b: &GTensor<f32>,
        resid: &GTensor<f32>,
        y: &mut GTensor<f32>,
    ) {
        let rhs = self.stage_w(gpu, w);
        if gpu.matmul().bf16_lt(
            MmForm::Nn,
            lhs,
            rhs,
            Some(resid),
            y,
            1.0,
            LtEpilogue::Bias(b),
        ) {
            return;
        }
        gpu.reduce().broadcast_row_resid(y, resid, b);
        self.run_staged_lhs(gpu, MmForm::Nn, lhs, w, y, 1.0);
    }

    /// [`run_staged_lhs_bias_f32`](Self::run_staged_lhs_bias_f32) narrowing an fp32
    /// `X` into the owned staging buffer first.
    pub fn run_wb_bias_f32(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        w: &GTensor<f32>,
        b: &GTensor<f32>,
        y: &mut GTensor<f32>,
    ) {
        Self::stage(gpu, &mut self.lhs, x);
        let lhs = self.lhs.take().expect("staged");
        self.run_staged_lhs_bias_f32(gpu, &lhs, w, b, y);
        self.lhs = Some(lhs);
    }

    /// [`run_backward`](Self::run_backward) where `x` is already narrowed into a
    /// bf16 by the caller — only `dy` is cast here.
    #[allow(clippy::too_many_arguments)]
    pub fn run_backward_staged_x(
        &mut self,
        gpu: &Gpu,
        x: &crate::gpu::GTensor<u16>,
        dy: &GTensor<f32>,
        w: &GTensor<f32>,
        dw: &mut GTensor<f32>,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
    ) {
        self.run_backward_staged_x_with(gpu, x, dy, w, dw, dx, dx_beta, |g, d, s| s.store(g, d));
    }

    /// [`run_backward_staged_x`](Self::run_backward_staged_x) that also adds `dy`'s
    /// column sums into `db`, in the pass that narrows `dy`. The narrowed `dy` lives
    /// in a `cache` slot for the call, not in this layer's staging.
    #[allow(clippy::too_many_arguments)]
    pub fn run_backward_staged_x_db(
        &mut self,
        gpu: &Gpu,
        x: &crate::gpu::GTensor<u16>,
        dy: &GTensor<f32>,
        w: &GTensor<f32>,
        dw: &mut GTensor<f32>,
        db: &mut GTensor<f32>,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
        cache: &crate::gpu::temp::TempCache,
    ) {
        let mut dy_b = cache.get::<u16>(gpu, dy.dims());
        gpu.reduce().add_col_sum_narrow(db, dy, &mut dy_b, cache);
        gpu.matmul().bf16_into(MmForm::Tn, x, &dy_b, dw, 1.0);
        let w_b = self.stage_w(gpu, w);
        gpu.matmul().bf16_into(MmForm::Nt, &dy_b, w_b, dx, dx_beta);
    }

    /// [`run_backward_staged_x_db`](Self::run_backward_staged_x_db) with a bf16 `dx`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_backward_staged_x_db_narrow(
        &mut self,
        gpu: &Gpu,
        x: &crate::gpu::GTensor<u16>,
        dy: &GTensor<f32>,
        w: &GTensor<f32>,
        dw: &mut GTensor<f32>,
        db: &mut GTensor<f32>,
        dx: &mut crate::gpu::GTensor<u16>,
        cache: &crate::gpu::temp::TempCache,
    ) {
        let mut dy_b = cache.get::<u16>(gpu, dy.dims());
        gpu.reduce().add_col_sum_narrow(db, dy, &mut dy_b, cache);
        gpu.matmul().bf16_into(MmForm::Tn, x, &dy_b, dw, 1.0);
        let w_b = self.stage_w(gpu, w);
        gpu.matmul().bf16_into_narrow(MmForm::Nt, &dy_b, w_b, dx);
    }

    /// The staged backward, with `stage` narrowing `dy` into the GEMM operand.
    #[allow(clippy::too_many_arguments)]
    fn run_backward_staged_x_with(
        &mut self,
        gpu: &Gpu,
        x: &crate::gpu::GTensor<u16>,
        dy: &GTensor<f32>,
        w: &GTensor<f32>,
        dw: &mut GTensor<f32>,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
        narrow: impl FnOnce(&Gpu, &GTensor<f32>, &mut crate::gpu::GTensor<u16>),
    ) {
        narrow(gpu, dy, Self::fit(gpu, &mut self.rhs, dy.dims()));
        gpu.matmul()
            .bf16_into(MmForm::Tn, x, self.rhs.as_ref().expect("staged"), dw, 1.0);
        // `dX = dY·Wᵀ`.
        self.stage_w(gpu, w);
        let dy_b = self.rhs.as_ref().expect("staged");
        let w_b = self.w.as_ref().expect("staged");
        gpu.matmul().bf16_into(MmForm::Nt, dy_b, w_b, dx, dx_beta);
    }

    /// [`run_backward_staged_x`](Self::run_backward_staged_x) where `dy` arrives
    /// narrowed as well, so nothing is cast here but (once per step) the weight.
    #[allow(clippy::too_many_arguments)]
    pub fn run_backward_narrow(
        &mut self,
        gpu: &Gpu,
        x: &crate::gpu::GTensor<u16>,
        dy: &crate::gpu::GTensor<u16>,
        w: &GTensor<f32>,
        dw: &mut GTensor<f32>,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
    ) {
        gpu.matmul().bf16_into(MmForm::Tn, x, dy, dw, 1.0);
        let w_b = self.stage_w(gpu, w);
        gpu.matmul().bf16_into(MmForm::Nt, dy, w_b, dx, dx_beta);
    }

    /// The sLSTM cell's THREE post-loop GEMMs, all driven from one narrowed copy of
    /// the gate deltas: `dWx += xᵀ·dg`, `dx = dg·Wxᵀ` and `dWh += h_prevᵀ·dg`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_slstm_backward(
        &mut self,
        gpu: &Gpu,
        x: &crate::gpu::GTensor<u16>,
        h_prev: &crate::gpu::GTensor<u16>,
        dg: &GTensor<f32>,
        wx: &GTensor<f32>,
        dwx: &mut GTensor<f32>,
        dwhr: &mut GTensor<f32>,
        dx: &mut GTensor<f32>,
    ) {
        self.run_backward_staged_x(gpu, x, dg, wx, dwx, dx, 0.0);
        let dg_b = self.rhs.as_ref().expect("staged by run_backward_staged_x");
        gpu.matmul().bf16_into(MmForm::Tn, h_prev, dg_b, dwhr, 1.0);
    }

    /// A Linear's two backward GEMMs, `dW += Xᵀ·dY` and `dX = dY·Wᵀ`, driven from a
    /// **single** narrowed `dy`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_backward(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        dy: &GTensor<f32>,
        w: &GTensor<f32>,
        dw: &mut GTensor<f32>,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
    ) {
        Self::stage(gpu, &mut self.rhs, dy);
        let lhs = Self::stage(gpu, &mut self.lhs, x);
        gpu.matmul()
            .bf16_into(MmForm::Tn, lhs, self.rhs.as_ref().expect("staged"), dw, 1.0);
        self.stage_w(gpu, w);
        let dy_b = self.rhs.as_ref().expect("staged");
        let w_b = self.w.as_ref().expect("staged");
        gpu.matmul().bf16_into(MmForm::Nt, dy_b, w_b, dx, dx_beta);
    }
}
