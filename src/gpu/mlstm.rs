//! Device-resident multi-head mLSTM cell, GPU counterpart of
//! [`cpu::mlstm::MLstm`](crate::cpu::mlstm::MLstm) — in the **parallel /
//! chunkwise** formulation, not the scalar per-head recurrence (the CPU's sub-1×
//! path; see PLAN-gpu.md Phase C).


use super::arena::{self, ParamSlot};
use super::block::{Cell, Resets};
use super::offload::{Frame, ResidentFrames};
use super::ops::{GpuRmsForward, SlabBuf};
use super::{GTensor, Gpu, linear::Linear, ops, rms_norm::RmsNorm};
use crate::gpu::arena::TrainingCache;
use crate::cpu::optim::AdamCfg;
use crate::tensor::Tensor;

/// The frame's copy when it has one, else the scratch the caller rebuilt it into.
fn saved_or<'a, T>(saved: &'a mut Option<T>, scratch: Option<&'a mut T>) -> &'a mut T {
    match saved {
        Some(s) => s,
        None => scratch.expect("a tensor left out of the frame needs scratch"),
    }
}

/// Lay `[rows, ·]` weight (or `[·]` bias) tensors side by side into the one matrix
/// a fused projection holds.
fn concat_cols(parts: &[&Tensor]) -> Tensor {
    let rows = if parts[0].dims().len() == 1 {
        1
    } else {
        parts[0].dims()[0]
    };
    let cols: Vec<usize> = parts.iter().map(|p| p.data.len() / rows).collect();
    let total: usize = cols.iter().sum();
    let mut data = Vec::with_capacity(rows * total);
    for r in 0..rows {
        for (p, c) in parts.iter().zip(&cols) {
            data.extend_from_slice(&p.data[r * c..(r + 1) * c]);
        }
    }
    let dims: &[usize] = if parts[0].dims().len() == 1 {
        &[total]
    } else {
        &[rows, total]
    };
    Tensor::new(dims, data)
}

/// What a forward saves for its backward, carved from a frame — see [`MLstm::carve`].
pub struct MlstmSaved {
    /// `q ‖ k ‖ v ‖ o`; `None` when the cell recomputes it (see [`MLstm::recompute`]).
    xh: Option<ops::SlabBuf>,
    gates: GTensor<f32>,
    fused: ops::MlstmFused,
    /// The head norm's output: read by `ogate_bwd`, what the norm's backward rebuilds
    /// `x̂` from, and — with `o` — what `lin_out`'s input `σ(o) ⊙ yhat` is rebuilt from.
    /// `None` when the cell recomputes it from `ytil`.
    yhat: Option<GTensor<f32>>,
    headnorm: GpuRmsForward,
}

pub struct MLstm {
    pub input_size: usize,
    pub d: usize,
    pub heads: usize,
    pub dqk: usize,
    pub dhv: usize,
    /// Chunk length (0 = single-chunk). Defaults to [`MLSTM_CHUNK`](crate::config::MLSTM_CHUNK).
    chunk: usize,

    pub(super) lin_qkvo: Linear,
    pub(super) lin_gates: Linear,
    pub(super) lin_out: Linear,
    pub(super) headnorm: RmsNorm, // head-wise (group == dhv)
    /// Frames of a cell used on its own. Inside a [`Block`](super::block::Block) the
    /// block's frame holds this cell's cache and this stays empty.
    frames: ResidentFrames,
    /// Continue the previous call's recurrence instead of starting at zero — set for a
    /// chunked sweep. See [`MLstm::set_carry`].
    carry: bool,
    /// The state the previous chunk ended with, seeded into the next chunk's kernel.
    /// `None` before the first chunk of a sweep (and whenever `carry` is off).
    carry_state: Option<ops::MlstmState>,
    /// Buffers of a dropped `carry_state`, which the next forward that starts at zero
    /// writes its final state into: the carried state keeps its device addresses for
    /// the whole run, which the graph keys depend on.
    state_spare: Option<ops::MlstmState>,
    /// BPTT state from the chunk to the right, for a chunked backward.
    carry_dstate: Option<ops::MlstmDState>,
    /// Buffers of a dropped `carry_dstate`, reused by the next backward that starts
    /// without one, so a steady-state backward allocates nothing.
    dstate_spare: Option<ops::MlstmDState>,
    /// Rows of the next call where a document starts. See [`set_resets`](Self::set_resets).
    resets: Vec<usize>,
    /// Device `i32[T]` reset mask of the next call, 0 when the caller keeps none.
    reset_mask: u64,
    /// Leave `xh`, `yhat` and the chunk states out of the frame and rebuild them in
    /// backward: one GEMM from `x`, the head norm of `ytil`, and the state launches
    /// from the saved entering state, all bit-exact. On for an offloaded block, whose
    /// forward is PCIe-bound.
    recompute: bool,
}

/// The forget-gate logit forced onto a document's first row, which makes the state
/// arriving from the row before decay by `σ(-100) ≈ e^-100` — a restart, done inside
/// the chunkwise kernels instead of by cutting the sequence there (`reset_fgate_value`
/// in NX-AI's xlstm-jax, `blocks/mlstm/cell.py`).
pub const DOC_RESET_FGATE: f32 = -100.0;

impl MLstm {
    /// Build from a CPU cell's host weights (all 15 parameter tensors uploaded).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        gpu: &Gpu,
        input_size: usize,
        d: usize,
        heads: usize,
        dqk: usize,
        wq: &Tensor,
        wk: &Tensor,
        wv: &Tensor,
        wo: &Tensor,
        wi: &Tensor,
        wf: &Tensor,
        bq: &Tensor,
        bk: &Tensor,
        bv: &Tensor,
        bo: &Tensor,
        bi: &Tensor,
        bf: &Tensor,
        w_out: &Tensor,
        b_out: &Tensor,
        gamma: &Tensor,
    ) -> Self {
        let dhv = d / heads;
        let inv_sqrt_dqk = 1.0 / (dqk as f32).sqrt();
        let scaled =
            |t: &Tensor| Tensor::new(t.dims(), t.data.iter().map(|v| v * inv_sqrt_dqk).collect());
        let (wk, bk) = (&scaled(wk), &scaled(bk));
        Self {
            input_size,
            d,
            heads,
            dqk,
            dhv,
            chunk: crate::config::MLSTM_CHUNK,
            lin_qkvo: Linear::from_parts(
                gpu,
                &concat_cols(&[wq, wk, wv, wo]),
                &concat_cols(&[bq, bk, bv, bo]),
            ),
            lin_gates: Linear::from_parts(gpu, &concat_cols(&[wi, wf]), &concat_cols(&[bi, bf])),
            lin_out: Linear::from_parts(gpu, w_out, b_out),
            headnorm: RmsNorm::from_parts_grouped(gpu, gamma, dhv),
            frames: ResidentFrames::default(),
            carry: false,
            carry_state: None,
            state_spare: None,
            carry_dstate: None,
            dstate_spare: None,
            resets: Vec::new(),
            reset_mask: 0,
            recompute: false,
        }
    }

    /// Freshly-initialised cell, matching `cpu::MLstm::new`'s init exactly.
    pub fn new_rand(gpu: &Gpu, input_size: usize, d: usize, heads: usize, dqk: usize) -> Self {
        Self::from_cpu(gpu, &crate::cpu::MLstm::new(input_size, d, heads, dqk))
    }

    /// Column where `o` starts in the fused `q ‖ k ‖ v ‖ o` projection.
    fn o_off(&self) -> usize {
        2 * self.heads * self.dqk + self.d
    }

    /// Upload a CPU cell (weights are copied; grads/moments start at zero).
    pub fn from_cpu(gpu: &Gpu, c: &crate::cpu::MLstm) -> Self {
        Self::from_parts(
            gpu,
            c.input_size,
            c.d,
            c.heads,
            c.dqk,
            &c.wq,
            &c.wk,
            &c.wv,
            &c.wo,
            &c.wi,
            &c.wf,
            &c.bq,
            &c.bk,
            &c.bv,
            &c.bo,
            &c.bi,
            &c.bf,
            &c.w_out,
            &c.b_out,
            &c.gamma,
        )
    }

    /// Override the chunk length. Lets a caller — or a test — pick a length per cell
    /// instead of taking the `config`/env default; `fused_chunk` clamps it into what
    /// the kernels support.
    pub fn set_chunk(&mut self, chunk: usize) {
        self.chunk = chunk;
    }

    /// The chunk length the fused kernels run this sequence at.
    fn fused_chunk(&self, gpu: &Gpu, t: usize) -> usize {
        let l = self.chunk.min(ops::FUSED_MAX_L).min(t).max(1);
        debug_assert!(
            ops::mlstm_fused_smem_bytes(l, self.dqk, self.dhv) <= gpu.max_shared_optin,
            "fused mLSTM shared memory exceeds this device's opt-in limit",
        );
        l
    }

    /// Whether `ogate_fwd` writes `lin_out`'s input narrow: only when that GEMM reads
    /// bf16 and the kernels can store it.
    fn hconcat_narrow(&self, gpu: &Gpu) -> bool {
        gpu.kernels.slab_bf16 && self.lin_out.is_bf16()
    }

    fn shape(&self, batch: usize, t: usize) -> ops::MlstmShape {
        ops::MlstmShape {
            batch,
            heads: self.heads,
            t,
            dqk: self.dqk,
            dhv: self.dhv,
        }
    }

    fn xh_dims(&self, rows: usize) -> [usize; 2] {
        [rows, self.lin_qkvo.output_size()]
    }

    /// This cell's saved tensors for a `[B, T, ·]` call, carved from `f` in the one order
    /// its forward and backward share.
    pub fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> MlstmSaved {
        let rows = b * t;
        MlstmSaved {
            xh: (!self.recompute).then(|| f.slab(gpu, &self.xh_dims(rows), gpu.kernels.slab_bf16)),
            gates: f.f32(gpu, &[rows, self.lin_gates.output_size()]),
            fused: ops::MlstmFused::carve(
                gpu,
                f,
                self.shape(b, t),
                self.fused_chunk(gpu, t),
                !self.recompute,
                !self.carry,
            ),
            yhat: (!self.recompute).then(|| f.f32(gpu, &[rows, self.d])),
            headnorm: self.headnorm.carve(gpu, f, rows),
        }
    }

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

        let mut xh_tmp = sv
            .xh
            .is_none()
            .then(|| ops::SlabAt::temp(gpu, &cache.temps, &self.xh_dims(rows), gpu.kernels.slab_bf16));
        let xh = saved_or(&mut sv.xh, xh_tmp.as_mut().map(|t| &mut t.x));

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
        ops::mlstm_fused_fw_into(
            gpu,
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
        let mut hconcat = ops::SlabAt::temp(gpu, &cache.temps, &[rows, dim], self.hconcat_narrow(gpu));
        if ops::headnorm_ogate_fits(gpu, self.dhv, &sv.fused.ytil, xh, &hconcat.x) {
            ops::headnorm_ogate_fwd(
                gpu,
                &sv.fused.ytil,
                &self.headnorm.gamma,
                xh,
                self.o_off(),
                self.heads,
                super::rms_norm::EPS,
                &mut sv.headnorm.inv_rms,
                sv.yhat.as_mut(),
                &mut hconcat.x,
            );
        } else {
            let mut yhat_tmp = sv.yhat.is_none().then(|| cache.temps.get::<f32>(gpu, &[rows, dim]));
            let yhat = saved_or(&mut sv.yhat, yhat_tmp.as_deref_mut());
            // `ytil` comes out `[rows, d]` already; the head norm only needs it widened.
            let mut h_tilde = cache.temps.get::<f32>(gpu, &[rows, dim]);
            self.headnorm.forward_saved(
                gpu,
                sv.fused.ytil.as_f32(gpu, &mut h_tilde),
                yhat,
                &mut sv.headnorm,
            );
            drop(h_tilde);
            ops::ogate_fwd(gpu, xh, yhat, &mut hconcat.x, self.o_off());
        }
        out.reshape_to(&[rows, dim]);
        self.lin_out.forward_slab_lhs(gpu, &hconcat.x, out);
        out.reshape_to(&[batch, t, dim]);
    }

    /// Leave out of the frame what backward can rebuild — see [`recompute`](Self::recompute).
    /// Fixed between a forward and its backward, which carve the same layout.
    pub fn set_recompute(&mut self, on: bool) {
        self.recompute = on;
    }

    /// Device bytes held, split `(params, activations)`. Diagnostic — see
    /// [`Hierarchical::retained_report`](super::hierarchical::Hierarchical::retained_report).
    pub fn retained_bytes(&self) -> (usize, usize) {
        let (mut params, mut act) = (0, 0);
        for l in [&self.lin_qkvo, &self.lin_gates, &self.lin_out] {
            let (p, a) = l.retained_bytes();
            params += p;
            act += a;
        }
        let (hn_p, hn_a) = self.headnorm.retained_bytes();
        params += hn_p;
        act += hn_a;
        act += self.frames.device_bytes();
        (params, act)
    }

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

    fn zero_state_keep(&mut self) {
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
            let carried = if self.carry { self.carry_dstate.take() } else { None };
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

    /// Overwrite the forget-gate logit of every reset row with [`DOC_RESET_FGATE`].
    fn force_forget(&self, gpu: &Gpu, gates: &mut GTensor<f32>, batch: usize) {
        self.fill_reset_rows(gpu, gates, batch, DOC_RESET_FGATE);
    }

    /// Set the forget-gate columns of `g` (`[rows, 2·heads]`) at the reset rows to `v`.
    /// With a device mask the launch is the same whichever rows those are.
    fn fill_reset_rows(&self, gpu: &Gpu, g: &mut GTensor<f32>, batch: usize, v: f32) {
        let h = self.heads;
        if self.reset_mask != 0 {
            assert_eq!(batch, 1, "MLstm: document resets on a batched call");
            ops::fill_rows_mask(gpu, g, self.reset_mask, g.rows(), 2 * h, h, h, v);
        } else if !self.resets.is_empty() {
            assert_eq!(batch, 1, "MLstm: document resets on a batched call");
            ops::fill_rows(gpu, g, &self.resets, 2 * h, h, h, v);
        }
    }

    /// Drop the forward caches, leaving the pool and the weight staging alone —
    /// for a caller that forwards repeatedly and never backwards.
    pub fn drop_saved(&mut self) {
        self.frames.reset();
    }

    /// Retained activation bytes split `(saved_cache, other)`.
    pub fn act_split(&self) -> (usize, usize) {
        let saved = self.frames.device_bytes();
        let (_, all) = self.retained_bytes();
        (saved, all - saved)
    }

    /// Bring every projection's bf16 weight cache up to date.
    pub fn restage(&mut self, gpu: &Gpu) {
        for l in [&mut self.lin_qkvo, &mut self.lin_gates, &mut self.lin_out] {
            l.restage(gpu);
        }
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

    /// Backward over `[B, T, d]` → `dx` `[B, T, in]`, reading the frame the matching
    /// [`forward`](Self::forward) pushed. Accumulates all grads.
    pub fn backward(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        let mut f = self.frames.pop(gpu);
        let mut sv = self.carve(gpu, &mut f, dy.shape[0], dy.shape[1]);
        let xs = SlabBuf::F32(GTensor::view(gpu, &x.buf, 0, x.dims()));
        self.backward_saved(gpu, &xs, dy, dx, &mut sv, cache)
    }

    /// Backward into a freshly allocated `dx` `[B, T, in]` — the by-value
    /// companion to [`backward`](Self::backward).
    pub fn backward_alloc(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        dy: &GTensor<f32>,
        cache: &TrainingCache,
    ) -> GTensor<f32> {
        let mut dx = GTensor::uninit(gpu, &[dy.shape[0], dy.shape[1], self.input_size]);
        self.backward(gpu, x, dy, &mut dx, cache);
        dx
    }

    /// Backward over `[B, T, d]` → `dx` `[B, T, in]`, reading what
    /// [`forward_saved`](Self::forward_saved) wrote into `sv`. Accumulates all grads.
    pub fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut MlstmSaved,
        cache: &TrainingCache,
    ) {
        let (d, h, dqk, dhv, inp) = (self.d, self.heads, self.dqk, self.dhv, self.input_size);
        let (b, t) = (dy.shape[0], dy.shape[1]);
        let n = b * t;
        assert!(
            n * inp <= dx.capacity(),
            "MLstm::backward — dx holds {} elements, needs {}",
            dx.capacity(),
            n * inp
        );

        let dy_flat = GTensor::view(gpu, &dy.buf, 0, &[n, d]);
        let xv = x.view(gpu, &[n, inp]);
        let mut xh_tmp = sv.xh.is_none().then(|| {
            let mut t = ops::SlabAt::temp(gpu, &cache.temps, &self.xh_dims(n), gpu.kernels.slab_bf16);
            let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
            self.lin_qkvo.forward_slab_slab(gpu, &xf.x, &mut t.x);
            t
        });
        let xh = saved_or(&mut sv.xh, xh_tmp.as_mut().map(|t| &mut t.x));
        let mut hconcat = ops::SlabAt::temp(gpu, &cache.temps, &[n, d], self.hconcat_narrow(gpu));
        // The fused kernels rebuild `yhat` from `ytil` and the saved `inv_rms`.
        let fused = ops::headnorm_ogate_fits(gpu, self.dhv, &sv.fused.ytil, xh, &hconcat.x);
        let mut yhat_tmp = (!fused && sv.yhat.is_none()).then(|| {
            let mut t = cache.temps.get::<f32>(gpu, &[n, d]);
            let mut h_tilde = cache.temps.get::<f32>(gpu, &[n, d]);
            self.headnorm.forward_saved(
                gpu,
                sv.fused.ytil.as_f32(gpu, &mut h_tilde),
                &mut t,
                &mut sv.headnorm,
            );
            t
        });
        if fused {
            ops::headnorm_ogate_fwd(
                gpu,
                &sv.fused.ytil,
                &self.headnorm.gamma,
                xh,
                self.o_off(),
                self.heads,
                super::rms_norm::EPS,
                &mut sv.headnorm.inv_rms,
                None,
                &mut hconcat.x,
            );
        } else {
            let yhat = saved_or(&mut sv.yhat, yhat_tmp.as_deref_mut());
            ops::ogate_fwd(gpu, xh, yhat, &mut hconcat.x, self.o_off());
        }
        let mut d_hconcat = cache.temps.get::<f32>(gpu, &[n, d]);
        self.lin_out
            .backward_slab_x(gpu, &hconcat.x, &dy_flat, &mut d_hconcat, 0.0, cache);
        drop(hconcat);
        let mut dxh = ops::SlabAt::temp(
            gpu,
            &cache.temps,
            &[n, self.lin_qkvo.output_size()],
            gpu.kernels.slab_bf16,
        );
        let mut d_ytil = cache.temps.get::<f32>(gpu, &[n, d]);
        // The fused head-norm backward also writes dqn for `mlstm_fused_bw`.
        let mut dqnv = fused.then(|| cache.temps.get_small::<f32>(gpu, &[b * h, t]));
        if fused {
            let mut dg_prod = cache.temps.get::<f32>(gpu, &[n, d]);
            let o_off = self.o_off();
            ops::headnorm_ogate_bwd(
                gpu,
                &d_hconcat,
                xh,
                &sv.fused.ytil,
                &sv.headnorm.inv_rms,
                &self.headnorm.gamma,
                &mut self.headnorm.dgamma,
                o_off,
                self.heads,
                &mut dxh.x,
                &mut d_ytil,
                &mut dg_prod,
                dqnv.as_deref_mut().map(|dqnv| ops::DqnOut { fused: &sv.fused, dqnv, t }),
                &cache.temps,
            );
            drop(d_hconcat);
        } else {
            let yhat = saved_or(&mut sv.yhat, yhat_tmp.as_deref_mut());
            let mut d_yhat = cache.temps.get::<f32>(gpu, &[n, d]);
            ops::ogate_bwd(
                gpu,
                &d_hconcat,
                xh,
                yhat,
                &mut dxh.x,
                &mut d_yhat,
                self.o_off(),
            );
            drop(d_hconcat);
            self.headnorm
                .backward_saved(gpu, &d_yhat, yhat, &sv.headnorm, None, &mut d_ytil, cache);
            drop(d_yhat);
        }
        drop(yhat_tmp);

        let shape = self.shape(b, t);
        let cst_tmp = sv.fused.rebuilds().then(|| {
            let tmp = cache.temps.get_chunk::<f32>(gpu, &[sv.fused.states_len()]);
            sv.fused.bind_states(gpu, &tmp);
            let mut avec = cache
                .temps
                .get_small::<f32>(gpu, &[shape.bh(), sv.fused.nc, sv.fused.l]);
            ops::mlstm_fused_rebuild_states(gpu, xh, &sv.gates, shape, &mut sv.fused, &mut avec);
            tmp
        });
        let mut dgates = cache.temps.get_small::<f32>(gpu, &[n, 2 * h]);
        let stateless = sv.fused.stateless();
        let dstate = ops::mlstm_fused_bw(
            gpu,
            &sv.fused,
            xh,
            &sv.gates,
            &mut dxh.x,
            &d_ytil,
            if self.carry {
                self.carry_dstate.take()
            } else {
                None
            },
            if stateless { None } else { self.dstate_spare.take() },
            &mut dgates,
            dqnv.as_deref(),
            &cache.temps,
            ops::MlstmShape {
                batch: b,
                heads: h,
                t,
                dqk,
                dhv,
            },
        );
        drop((d_ytil, dqnv));
        sv.fused.unbind_states();
        drop(cst_tmp);
        if self.carry {
            self.carry_dstate = dstate;
        } else if dstate.is_some() {
            self.dstate_spare = dstate;
        }
        self.fill_reset_rows(gpu, &mut dgates, b, 0.0);

        drop(xh_tmp);
        let mut acc = GTensor::view(gpu, &dx.buf, 0, &[n, inp]);
        let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
        let dy = dxh.x.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
        self.lin_qkvo
            .backward_slab_xy(gpu, &xf.x, &dy.x, &mut acc, 0.0, cache);
        drop(dy);
        self.lin_gates
            .backward_slab_x(gpu, &xf.x, &dgates, &mut acc, 1.0, cache);
        drop((acc, xf, dxh, dgates));
        dx.reshape_to(&[b, t, inp]);
    }

    /// Every parameter with its gradient and AdamW moments. The projection and
    /// output matrices decay, biases and the head-norm γ do not — all decided by
    /// the sub-layers.
    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let mut v = Vec::new();
        for l in [&mut self.lin_qkvo, &mut self.lin_gates, &mut self.lin_out] {
            v.extend(l.param_slots());
        }
        v.extend(self.headnorm.param_slots());
        v
    }

    /// Every learnable tensor, in a fixed order (used by checkpoint save/load).
    pub fn params_mut(&mut self) -> Vec<&mut GTensor<f32>> {
        self.param_slots().into_iter().map(|s| s.param).collect()
    }

    /// Gradient accumulators, in the same order as `params_mut`. Diagnostic.
    pub fn grads(&mut self) -> Vec<&GTensor<f32>> {
        self.param_slots().into_iter().map(|s| &*s.grad).collect()
    }

    pub fn zero_grad(&mut self, gpu: &Gpu) {
        for l in [&mut self.lin_qkvo, &mut self.lin_gates, &mut self.lin_out] {
            l.zero_grad(gpu);
        }
        self.headnorm.zero_grad(gpu);
    }

    /// AdamW over this cell's own parameters, then clear the grads. A model steps
    /// its whole `ParamArena` in one launch instead.
    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        arena::step_slots(gpu, &mut self.param_slots(), cfg);
    }
}

impl Cell for MLstm {
    type Saved = MlstmSaved;
    /// The head norm keeps its own output (`yhat`, for the o-gate), so this cell has
    /// no use for the block's copy.
    const NEEDS_Y: bool = false;
    fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> MlstmSaved {
        MLstm::carve(self, gpu, f, b, t)
    }
    fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        out: &mut GTensor<f32>,
        sv: &mut MlstmSaved,
        cache: &TrainingCache,
    ) {
        MLstm::forward_saved(self, gpu, x, out, sv, cache)
    }
    fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        _y: Option<&GTensor<f32>>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut MlstmSaved,
        cache: &TrainingCache,
    ) {
        MLstm::backward_saved(self, gpu, x, dy, dx, sv, cache)
    }
    fn zero_grad(&mut self, gpu: &Gpu) {
        MLstm::zero_grad(self, gpu)
    }
    fn set_recompute(&mut self, on: bool) {
        MLstm::set_recompute(self, on)
    }
    fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        MLstm::param_slots(self)
    }
    fn phase_buckets(&self) -> (super::block::phase::Bucket, super::block::phase::Bucket) {
        use super::block::phase::Bucket;
        (Bucket::MlstmCellFwd, Bucket::MlstmCellBwd)
    }
    fn trim_to(&mut self, _rows: usize) {}
    fn retained_bytes(&self) -> (usize, usize) {
        MLstm::retained_bytes(self)
    }
    fn drop_all_act(&mut self, gpu: &Gpu) {
        MLstm::drop_all_act(self, gpu)
    }
    fn act_split(&self) -> (usize, usize) {
        MLstm::act_split(self)
    }
    fn set_carry(&mut self, carry: bool) {
        MLstm::set_carry(self, carry)
    }
    fn reset_state(&mut self, gpu: &Gpu) {
        MLstm::reset_state(self, gpu)
    }
    fn reset_caches(&mut self, gpu: &Gpu) {
        MLstm::reset_caches(self, gpu)
    }
    fn reset_bptt(&mut self, gpu: &Gpu) {
        MLstm::reset_bptt(self, gpu)
    }
    fn take_carried(&mut self, _gpu: &Gpu) -> super::block::CarriedState {
        super::block::CarriedState::Mlstm(self.carry_state.take())
    }
    fn put_carried(&mut self, state: super::block::CarriedState) {
        if let super::block::CarriedState::Mlstm(s) = state {
            self.carry_state = s;
        }
    }
    fn set_resets(&mut self, r: &Resets) {
        MLstm::set_resets(self, r)
    }
    fn graphable(&self) -> bool {
        true
    }
    fn graph_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        MLstm::graph_parts(self, gpu, backward, out)
    }
    fn replayed(&mut self, backward: bool) {
        MLstm::replayed(self, backward)
    }
    fn restage(&mut self, gpu: &Gpu) {
        MLstm::restage(self, gpu)
    }
    fn weight_gen(&self) -> u64 {
        [&self.lin_qkvo, &self.lin_gates, &self.lin_out]
            .iter()
            .map(|l| l.weight_gen())
            .sum()
    }
}

#[cfg(test)]
#[path = "../tests/gpu/mlstm.rs"]
mod tests;
