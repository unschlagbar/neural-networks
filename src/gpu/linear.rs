//! Device-resident `Linear` (`Y = X · W + b`), the GPU counterpart of
//! [`cpu::linear::Linear`](crate::cpu::linear::Linear).

use super::arena::{ParamKind, ParamSlot, TrainingCache};
use super::{GTensor, Gpu, ops};
use crate::cpu::optim::AdamCfg;
use crate::tensor::Tensor;

pub struct Linear {
    pub w: GTensor<f32>, // [in, out]
    pub b: GTensor<f32>, // [out]
    pub dw: GTensor<f32>,
    pub db: GTensor<f32>,
    /// Saved forward input `[B, in]` (device copy) for the weight gradient.
    x: GTensor<f32>,
    /// AdamW moments for `w` and `b`.
    mw: GTensor<f32>,
    vw: GTensor<f32>,
    mb: GTensor<f32>,
    vb: GTensor<f32>,
    input: usize,
    output: usize,
    /// bf16 staging for this layer's three GEMMs (see `ops::GemmBf16`). Holds the
    /// narrowed operand copies across calls so the cast never allocates.
    gemm: ops::GemmBf16,
    /// Whether this layer's GEMMs go through the bf16 path. Pinned at construction
    /// so forward and backward cannot disagree, and `false` for a layer that must
    /// stay exact (see `set_fp32`).
    bf16: bool,
    /// Whether `w` is weight-decayed. True by default — an interior projection —
    /// and cleared for an embedding-like table or a logit head (`set_no_decay`).
    decay: bool,
    /// Whether `b` is left at its init and never stepped (`freeze_bias`).
    bias_frozen: bool,
}

impl Linear {
    /// Build from host weight `[in, out]` and bias `[out]` tensors (uploads them).
    pub fn from_parts(gpu: &Gpu, w: &Tensor, b: &Tensor) -> Self {
        let (input, output) = (w.rows(), w.cols());
        assert_eq!(b.len(), output, "Linear::from_parts — bias len != out");
        Self {
            w: GTensor::from_host(gpu, w),
            b: GTensor::from_host(gpu, b),
            dw: GTensor::zeros(gpu, &[input, output]),
            db: GTensor::zeros(gpu, &[output]),
            x: GTensor::zeros(gpu, &[0, input]),
            mw: GTensor::unbacked(gpu),
            vw: GTensor::unbacked(gpu),
            mb: GTensor::unbacked(gpu),
            vb: GTensor::unbacked(gpu),
            input,
            output,
            gemm: ops::GemmBf16::new(),
            bf16: gpu.matmul().bf16_enabled(),
            decay: true,
            bias_frozen: false,
        }
    }

    /// Device bytes held, split `(params, activations)`. Diagnostic — see
    /// [`Hierarchical::retained_report`](super::hierarchical::Hierarchical::retained_report).
    pub fn retained_bytes(&self) -> (usize, usize) {
        let params = [
            &self.w, &self.b, &self.dw, &self.db, &self.mw, &self.vw, &self.mb, &self.vb,
        ]
        .iter()
        .map(|t| t.capacity() * 4)
        .sum();
        (params, self.x.capacity() * 4 + self.gemm.retained_bytes())
    }

    /// Release the saved forward input and the bf16 staging of the *activations*.
    pub fn drop_saved_act(&mut self, gpu: &Gpu) {
        self.x = GTensor::zeros(gpu, &[0, self.input]);
        self.gemm.clear_operands();
    }

    /// Force this layer's GEMMs back to fp32.
    pub fn set_fp32(&mut self) {
        self.bf16 = false;
    }

    /// Take `w` off the weight-decay path, for an embedding-like table or a logit
    /// head (the project's optimizer convention — see `gpu::arena::ParamKind`).
    pub fn set_no_decay(&mut self) {
        self.decay = false;
    }

    /// Never step `b`, leaving it at its zero init: a bias-free head.
    pub fn freeze_bias(&mut self) {
        self.bias_frozen = true;
    }

    #[inline]
    pub fn input_size(&self) -> usize {
        self.input
    }
    #[inline]
    pub fn output_size(&self) -> usize {
        self.output
    }
    /// Whether this layer's GEMMs run in bf16 (see [`Self::pin_f32`]).
    #[inline]
    pub fn is_bf16(&self) -> bool {
        self.bf16
    }

    /// Bring the bf16 weight and bias caches up to date. See [`ops::GemmBf16::restage`].
    pub fn restage(&mut self, gpu: &Gpu) {
        if self.bf16 {
            self.gemm.restage(gpu, &self.w, Some(&self.b));
        }
    }

    /// `Y = X · W + b` into the caller's `y` `[B, out]`; `x` is `[B, in]`. Saves
    /// `x` for backward.
    pub fn forward(&mut self, gpu: &Gpu, x: &GTensor<f32>, y: &mut GTensor<f32>) {
        let b = x.rows();
        assert_eq!(
            x.cols(),
            self.input,
            "Linear::forward — input width mismatch"
        );
        assert_eq!(y.dims(), [b, self.output], "Linear::forward — output shape");
        if self.x.len() == b * self.input {
            self.x.reshape_to(&[b, self.input]);
            self.x.copy_from(gpu, x);
        } else {
            self.x = x.dup(gpu);
        }
        self.forward_raw(gpu, x, y);
    }

    /// The input [`forward`](Self::forward) saved, `[B, in]`.
    pub fn saved_x(&self) -> &GTensor<f32> {
        &self.x
    }

    /// `Y = X · W + b` for a caller-owned input, saving **nothing**.
    pub fn forward_shared(&mut self, gpu: &Gpu, x: &GTensor<f32>, y: &mut GTensor<f32>) {
        assert_eq!(
            x.cols(),
            self.input,
            "Linear::forward_shared — input width mismatch"
        );
        assert_eq!(
            y.dims(),
            [x.rows(), self.output],
            "Linear::forward_shared — output shape"
        );
        if !self.x.is_empty() {
            self.x = GTensor::uninit(gpu, &[0, self.input]);
        }
        self.forward_raw(gpu, x, y);
    }

    /// [`forward_shared`](Self::forward_shared) writing `y = resid + b + x·W`, for a
    /// projection whose output feeds a residual add. The add rides along in the bias
    /// seed the GEMM already needs, so it costs no kernel of its own — see
    /// [`Reduce::broadcast_row_resid`](crate::gpu::ops::Reduce::broadcast_row_resid). `resid` and `y` may not alias.
    pub fn forward_shared_resid(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        resid: &GTensor<f32>,
        y: &mut GTensor<f32>,
    ) {
        assert_eq!(
            x.cols(),
            self.input,
            "Linear::forward_shared_resid — input width mismatch"
        );
        assert_eq!(
            y.dims(),
            [x.rows(), self.output],
            "Linear::forward_shared_resid — output shape"
        );
        if !self.x.is_empty() {
            self.x = GTensor::uninit(gpu, &[0, self.input]);
        }
        gpu.reduce().broadcast_row_resid(y, resid, &self.b);
        if self.bf16 {
            self.gemm.run_wb(gpu, ops::MmForm::Nn, x, &self.w, y, 1.0);
        } else {
            gpu.matmul().nn_into(x, &self.w, y, 1.0);
        }
    }

    /// [`forward_shared_resid`](Self::forward_shared_resid) with a slab `x` — the
    /// residual form of [`forward_slab_lhs`](Self::forward_slab_lhs), for the block's
    /// down-projection, whose input is written narrow by the SwiGLU.
    pub fn forward_slab_lhs_resid(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        resid: &GTensor<f32>,
        y: &mut GTensor<f32>,
    ) {
        match x {
            ops::SlabBuf::F32(t) => self.forward_shared_resid(gpu, t, resid, y),
            ops::SlabBuf::Bf16(b) => {
                assert!(
                    self.bf16,
                    "Linear::forward_slab_lhs_resid — layer is fp32-pinned"
                );
                assert_eq!(
                    y.dims(),
                    [b.dims()[0], self.output],
                    "Linear::forward_slab_lhs_resid — output shape"
                );
                if !self.x.is_empty() {
                    self.x = GTensor::uninit(gpu, &[0, self.input]);
                }
                self.gemm
                    .run_staged_lhs_bias_resid_f32(gpu, b, &self.w, &self.b, resid, y);
            }
        }
    }

    /// The GEMM half of forward, without the input-saving policy. Shared by
    /// [`forward`](Self::forward) and [`forward_shared`](Self::forward_shared) so the
    /// two cannot drift apart.
    fn forward_raw(&mut self, gpu: &Gpu, x: &GTensor<f32>, y: &mut GTensor<f32>) {
        if self.bf16 {
            self.gemm.run_wb_bias_f32(gpu, x, &self.w, &self.b, y);
        } else {
            gpu.reduce().broadcast_row(y, &self.b);
            gpu.matmul().nn_into(x, &self.w, y, 1.0);
        }
    }

    /// [`forward_shared`](Self::forward_shared) where `x` has already been narrowed
    /// into bf16 by the caller — saves the per-layer cast when several
    /// layers project the same input. `x` is the fp32 original, used only when this
    /// layer is pinned to fp32.
    pub fn forward_staged(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        x_b: &super::GTensor<u16>,
        out: &mut GTensor<f32>,
    ) {
        assert_eq!(
            x.cols(),
            self.input,
            "Linear::forward_staged — input width mismatch"
        );
        assert_eq!(
            out.dims(),
            [x.rows(), self.output],
            "Linear::forward_staged — output shape"
        );
        if !self.x.is_empty() {
            self.x = GTensor::uninit(gpu, &[0, self.input]);
        }
        if self.bf16 {
            self.gemm
                .run_staged_lhs_bias_f32(gpu, x_b, &self.w, &self.b, out);
        } else {
            gpu.reduce().broadcast_row(out, &self.b);
            gpu.matmul().nn_into(x, &self.w, out, 1.0);
        }
    }

    /// [`forward_shared`](Self::forward_shared) where `x` is a slab — already at the
    /// width the GEMM wants, so nothing is narrowed here at all.
    pub fn forward_slab_lhs(&mut self, gpu: &Gpu, x: &ops::SlabBuf, out: &mut GTensor<f32>) {
        match x {
            ops::SlabBuf::F32(t) => self.forward_shared(gpu, t, out),
            ops::SlabBuf::Bf16(b) => {
                assert!(self.bf16, "Linear::forward_slab_lhs — layer is fp32-pinned");
                assert_eq!(
                    out.dims(),
                    [b.dims()[0], self.output],
                    "Linear::forward_slab_lhs — output shape"
                );
                if !self.x.is_empty() {
                    self.x = GTensor::uninit(gpu, &[0, self.input]);
                }
                self.gemm
                    .run_staged_lhs_bias_f32(gpu, b, &self.w, &self.b, out);
            }
        }
    }

    /// [`backward_with_x`](Self::backward_with_x) where the saved input is a slab.
    /// The backward twin of [`forward_slab_lhs`](Self::forward_slab_lhs).
    pub fn backward_slab_x(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
        cache: &TrainingCache,
    ) {
        match x {
            ops::SlabBuf::F32(t) => self.backward_with_x(gpu, t, dy, dx, dx_beta, cache),
            ops::SlabBuf::Bf16(b) => {
                assert!(self.bf16, "Linear::backward_slab_x — layer is fp32-pinned");
                self.gemm.run_backward_staged_x_db(
                    gpu,
                    b,
                    dy,
                    &self.w,
                    &mut self.dw,
                    &mut self.db,
                    dx,
                    dx_beta,
                    &cache.temps,
                );
            }
        }
    }

    /// [`backward_slab_x`](Self::backward_slab_x) into a slab `dx` (overwritten): a
    /// bf16 one comes straight out of the GEMM.
    pub fn backward_slab_x_slab(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        dy: &GTensor<f32>,
        dx: &mut ops::SlabBuf,
        cache: &TrainingCache,
    ) {
        match (x, dx) {
            (ops::SlabBuf::Bf16(b), ops::SlabBuf::Bf16(d)) => {
                assert!(self.bf16, "Linear::backward_slab_x_slab — layer is fp32-pinned");
                self.gemm.run_backward_staged_x_db_narrow(
                    gpu,
                    b,
                    dy,
                    &self.w,
                    &mut self.dw,
                    &mut self.db,
                    d,
                    &cache.temps,
                );
            }
            (_, ops::SlabBuf::F32(d)) => self.backward_slab_x(gpu, x, dy, d, 0.0, cache),
            (ops::SlabBuf::F32(_), ops::SlabBuf::Bf16(_)) => {
                panic!("Linear::backward_slab_x_slab — fp32 input into a bf16 dx")
            }
        }
    }

    /// [`forward_staged`](Self::forward_staged) writing a **bf16** output with the
    /// bias fused into the GEMM epilogue, for a consumer that reads bf16 anyway.
    pub fn forward_staged_bf16(
        &mut self,
        gpu: &Gpu,
        x_b: &super::GTensor<u16>,
        out: &mut super::GTensor<u16>,
    ) {
        assert!(
            self.bf16,
            "Linear::forward_staged_bf16 — layer is fp32-pinned"
        );
        assert_eq!(
            out.dims(),
            [x_b.dims()[0], self.output],
            "Linear::forward_staged_bf16 — output shape"
        );
        if !self.x.is_empty() {
            self.x = GTensor::uninit(gpu, &[0, self.input]);
        }
        self.gemm
            .run_staged_lhs_bias(gpu, x_b, &self.w, &self.b, out);
    }

    /// [`forward_staged`](Self::forward_staged) into a slab, at whatever width the
    /// kernels were built for: a bf16 slab is written straight out of the GEMM
    /// epilogue, an fp32 one goes through the ordinary staged path.
    pub fn forward_staged_slab(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        x_b: &super::GTensor<u16>,
        out: &mut ops::SlabBuf,
    ) {
        match out {
            ops::SlabBuf::Bf16(o) => self.forward_staged_bf16(gpu, x_b, o),
            ops::SlabBuf::F32(o) => self.forward_staged(gpu, x, x_b, o),
        }
    }

    /// [`backward_slab_x`](Self::backward_slab_x) where `dy` is a slab too. With both
    /// narrow neither GEMM casts, and the bias sum reads the same bf16 `dy` they do.
    pub fn backward_slab_xy(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        dy: &ops::SlabBuf,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
        cache: &TrainingCache,
    ) {
        match (x, dy) {
            (ops::SlabBuf::Bf16(xb), ops::SlabBuf::Bf16(dyb)) => {
                assert!(self.bf16, "Linear::backward_slab_xy — layer is fp32-pinned");
                self.gemm
                    .run_backward_narrow(gpu, xb, dyb, &self.w, &mut self.dw, dx, dx_beta);
                gpu.reduce().add_col_sum_slab(&mut self.db, dy, &cache.temps);
            }
            (_, ops::SlabBuf::F32(d)) => self.backward_slab_x(gpu, x, d, dx, dx_beta, cache),
            (ops::SlabBuf::F32(_), ops::SlabBuf::Bf16(_)) => {
                panic!("Linear::backward_slab_xy — bf16 dy against an fp32 input")
            }
        }
    }

    /// [`backward_slab_xy`](Self::backward_slab_xy) over bf16 `x` and `dy` whose bias
    /// gradient the caller has already added into `db`.
    pub fn backward_slab_xy_db_done(
        &mut self,
        gpu: &Gpu,
        x: &ops::SlabBuf,
        dy: &ops::SlabBuf,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
    ) {
        let (ops::SlabBuf::Bf16(xb), ops::SlabBuf::Bf16(dyb)) = (x, dy) else {
            panic!("Linear::backward_slab_xy_db_done — needs bf16 x and dy");
        };
        assert!(self.bf16, "Linear::backward_slab_xy_db_done — layer is fp32-pinned");
        self.gemm
            .run_backward_narrow(gpu, xb, dyb, &self.w, &mut self.dw, dx, dx_beta);
    }

    /// [`forward_slab_lhs`](Self::forward_slab_lhs) into a slab: a bf16 output takes
    /// the bias in the GEMM epilogue, an fp32 one the ordinary seeded path.
    pub fn forward_slab_slab(&mut self, gpu: &Gpu, x: &ops::SlabBuf, out: &mut ops::SlabBuf) {
        match (x, out) {
            (ops::SlabBuf::Bf16(xb), ops::SlabBuf::Bf16(o)) => self.forward_staged_bf16(gpu, xb, o),
            (_, ops::SlabBuf::F32(o)) => self.forward_slab_lhs(gpu, x, o),
            (ops::SlabBuf::F32(_), ops::SlabBuf::Bf16(_)) => {
                panic!("Linear::forward_slab_slab — fp32 input into a bf16 output")
            }
        }
    }

    /// [`backward_with_x`](Self::backward_with_x) where the saved input is already
    /// narrowed into bf16 by the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_staged_x(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        x_b: &super::GTensor<u16>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
        cache: &TrainingCache,
    ) {
        assert_eq!(
            dy.cols(),
            self.output,
            "Linear::backward_staged_x — grad width mismatch"
        );
        assert_eq!(
            x.rows(),
            dy.rows(),
            "Linear::backward_staged_x — saved input / grad row mismatch"
        );
        if self.bf16 {
            self.gemm
                .run_backward_staged_x(gpu, x_b, dy, &self.w, &mut self.dw, dx, dx_beta);
            gpu.reduce().add_col_sum(&mut self.db, dy, &cache.temps);
        } else {
            Self::grad_w(gpu, &mut self.gemm, self.bf16, x, dy, &mut self.dw);
            gpu.reduce().add_col_sum(&mut self.db, dy, &cache.temps);
            self.grad_x(gpu, dy, dx, dx_beta);
        }
    }

    /// `Y = X · W + b` into a freshly allocated `[B, out]`.
    pub fn forward_alloc(&mut self, gpu: &Gpu, x: &GTensor<f32>) -> GTensor<f32> {
        let mut y = GTensor::uninit(gpu, &[x.rows(), self.output]);
        self.forward(gpu, x, &mut y);
        y
    }

    /// Backward into a freshly allocated `dX` `[B, in]` — the by-value companion
    /// to [`backward`](Self::backward).
    pub fn backward_alloc(&mut self, gpu: &Gpu, dy: &GTensor<f32>, cache: &TrainingCache) -> GTensor<f32> {
        let mut dx = GTensor::uninit(gpu, &[dy.rows(), self.input]);
        self.backward(gpu, dy, &mut dx, cache);
        dx
    }

    /// [`backward_with_x`](Self::backward_with_x) into a freshly allocated `dX`.
    pub fn backward_alloc_with_x(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        dy: &GTensor<f32>,
            cache: &TrainingCache,
) -> GTensor<f32> {
        let mut dx = GTensor::uninit(gpu, &[dy.rows(), self.input]);
        self.backward_with_x(gpu, x, dy, &mut dx, 0.0, cache);
        dx
    }

    /// Given `dY` `[B, out]`, accumulate `dW`/`db` and write `dX = dY · Wᵀ` into
    /// `dx` `[B, in]`.
    pub fn backward(&mut self, gpu: &Gpu, dy: &GTensor<f32>, dx: &mut GTensor<f32>, cache: &TrainingCache) {
        assert_eq!(
            self.x.rows(),
            dy.rows(),
            "Linear::backward — batch mismatch"
        );
        Self::grad_w(gpu, &mut self.gemm, self.bf16, &self.x, dy, &mut self.dw);
        gpu.reduce().add_col_sum(&mut self.db, dy, &cache.temps);
        self.grad_x(gpu, dy, dx, 0.0);
    }

    /// Backward for a caller-owned input: the companion to
    /// [`forward_shared`](Self::forward_shared).
    pub fn backward_with_x(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        dx_beta: f32,
        cache: &TrainingCache,
    ) {
        assert_eq!(
            dy.cols(),
            self.output,
            "Linear::backward — grad width mismatch"
        );
        assert_eq!(
            x.cols(),
            self.input,
            "Linear::backward — saved input width mismatch"
        );
        assert_eq!(
            x.rows(),
            dy.rows(),
            "Linear::backward — saved input / grad row mismatch"
        );
        assert_eq!(
            dx.dims(),
            [dy.rows(), self.input],
            "Linear::backward — dx shape"
        );
        if self.bf16 {
            self.gemm
                .run_backward(gpu, x, dy, &self.w, &mut self.dw, dx, dx_beta);
            gpu.reduce().add_col_sum(&mut self.db, dy, &cache.temps);
        } else {
            Self::grad_w(gpu, &mut self.gemm, self.bf16, x, dy, &mut self.dw);
            gpu.reduce().add_col_sum(&mut self.db, dy, &cache.temps);
            self.grad_x(gpu, dy, dx, dx_beta);
        }
    }

    /// `dW += Xᵀ · dY` (accumulating, `beta = 1`).
    fn grad_w(
        gpu: &Gpu,
        gemm: &mut ops::GemmBf16,
        bf16: bool,
        x: &GTensor<f32>,
        dy: &GTensor<f32>,
        dw: &mut GTensor<f32>,
    ) {
        if bf16 {
            gemm.run(gpu, ops::MmForm::Tn, x, dy, dw, 1.0);
        } else {
            gpu.matmul().tn_into(x, dy, dw, 1.0);
        }
    }

    /// `dX = dY · Wᵀ + beta·dX`. cuBLAS transposes `W(in×out)` internally — no host
    /// transpose.
    fn grad_x(&mut self, gpu: &Gpu, dy: &GTensor<f32>, dx: &mut GTensor<f32>, beta: f32) {
        if self.bf16 {
            self.gemm.run_wb(gpu, ops::MmForm::Nt, dy, &self.w, dx, beta);
        } else {
            gpu.matmul().nt_into(dy, &self.w, dx, beta);
        }
    }

    /// Freshly-initialised layer, matching `cpu::Linear::new`'s init exactly
    /// (built on the host, then uploaded).
    pub fn new_rand(gpu: &Gpu, input: usize, output: usize) -> Self {
        let cpu = crate::cpu::Linear::new(input, output);
        Self::from_parts(gpu, &cpu.w, &cpu.b)
    }

    /// Bumped whenever the bf16 weight cache goes stale; a forward at a new value
    /// restages it.
    pub fn weight_gen(&self) -> u64 {
        self.gemm.generation()
    }

    /// Every parameter with its gradient and AdamW moments.
    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        self.gemm.invalidate_w();
        let w_kind = if self.decay {
            ParamKind::Decay
        } else {
            ParamKind::NoDecay
        };
        let b_kind = if self.bias_frozen {
            ParamKind::Frozen
        } else {
            ParamKind::NoDecay
        };
        vec![
            ParamSlot::new(
                &mut self.w,
                &mut self.dw,
                &mut self.mw,
                &mut self.vw,
                w_kind,
            ),
            ParamSlot::new(
                &mut self.b,
                &mut self.db,
                &mut self.mb,
                &mut self.vb,
                b_kind,
            ),
        ]
    }

    /// Every learnable tensor, in a fixed order (used by checkpoint save/load).
    pub fn params_mut(&mut self) -> Vec<&mut GTensor<f32>> {
        self.param_slots().into_iter().map(|s| s.param).collect()
    }

    /// Gradient accumulators, matching `params_mut`'s order. Diagnostic.
    pub fn grads(&mut self) -> Vec<&GTensor<f32>> {
        self.param_slots().into_iter().map(|s| &*s.grad).collect()
    }

    pub fn zero_grad(&mut self, gpu: &Gpu) {
        // In-place memset — reuse the existing allocations across steps.
        self.dw.zero_(gpu);
        self.db.zero_(gpu);
    }

    /// AdamW over this layer's own parameters, then clear the accumulators. A model
    /// steps its whole `ParamArena` in one launch instead.
    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        ParamSlot::step_all(gpu, &mut self.param_slots(), cfg);
    }
}

#[cfg(test)]
#[path = "../tests/gpu/linear.rs"]
mod tests;
