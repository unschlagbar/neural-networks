//! Device-resident batched sLSTM cell, the GPU counterpart of
//! [`cpu::slstm::SLstm`](crate::cpu::slstm::SLstm).
//!
//! Weights are stored fused, gate order z, i, f, o: `wx [in, 4H]`, `whr [H, 4H]`,
//! `bcat [4H]`. The cell owns its post-cell RMSNorm.

use super::arena::{self, ParamKind, ParamSlot};
use super::block::{Resets, phase};
use super::offload::{Frame, ResidentFrames};
use super::ops::{self, GpuRmsForward, SlabBuf, SlstmSlabs};
use super::rms_norm::RmsNorm;
use super::{Buf, GTensor, Gpu};
use crate::gpu::arena::TrainingCache;
use crate::cpu::optim::AdamCfg;
use crate::tensor::Tensor;

/// Below this sequence length the T-loop runs step by step instead of as one
/// time-fused cooperative launch. The fused kernel amortises its `Wh` staging over
/// the whole sequence, so a handful of timesteps never earns it back — and the
/// encoder/decoder call this cell with T = a word length (<= MAX_WORD_BYTES + 1),
/// which is exactly that case. The backbone, where T is a whole chunk of words,
/// fuses.
const FUSED_MIN_T: usize = 32;

/// Above this batch the time-fused path stops paying and the per-step path wins.
const FUSED_MAX_B: usize = 32;

/// Narrowest batch the batch-parallel fused path takes. The mma M axis is 16 rows
/// wide, so below a couple of tiles the contraction is mostly padding and the
/// per-step cuBLAS call is doing the same thing with less setup.
const SB_MIN_B: usize = 32;

pub struct SLstm {
    input: usize,
    hidden: usize,

    /// Post-cell RMSNorm, applied to the cell's output before it leaves `forward`.
    post_norm: RmsNorm,

    pub wx: GTensor<f32>,   // [in, 4H]   input half
    pub whr: GTensor<f32>,  // [H, 4H]    recurrent half
    pub bcat: GTensor<f32>, // [4H]
    dwx: GTensor<f32>,
    dwhr: GTensor<f32>,
    dbcat: GTensor<f32>,
    mwx: GTensor<f32>,
    vwx: GTensor<f32>,
    mwhr: GTensor<f32>,
    vwhr: GTensor<f32>,
    mbcat: GTensor<f32>,
    vbcat: GTensor<f32>,

    /// Pins the time-fused path on or off, for tests and benchmarks that compare
    /// both. `None` picks by shape (see [`fuses_at`](Self::fuses_at)).
    pub force_fused_time: Option<bool>,

    /// Pins the batch-parallel fused path (`slstm_batched_fwd`), the mma-based twin of
    /// the time-fused one for wide batches. `None` picks by shape (see
    /// [`batches_at`](Self::batches_at)).
    pub force_batched: Option<bool>,

    /// Continue the previous call's recurrence instead of starting from zero.
    carry: bool,

    // Recurrent state carried across timesteps within one call, [B, H].
    h_state: GTensor<f32>,
    c_state: GTensor<f32>,
    n_state: GTensor<f32>,
    m_state: GTensor<f32>,
    /// Contiguous `[B, 4H]` scratch for the current timestep's recurrent gate half
    /// (`h_{t-1}·Wh`). It exists so that GEMM stays dense at any batch size — see
    /// `slstm_step_fused` in `kernels.rs`.
    gh: GTensor<f32>,
    /// The backward twin of [`gh`](Self::gh): this timestep's gate deltas, `[B, 4H]`,
    /// at the slab width. `slstm_step_fused_bwd` writes it, `dh = dg·Whᵀ` reads it —
    /// nothing else — so it is narrow for the same reason [`h_narrow`](Self::h_narrow)
    dgh: ops::SlabBuf,
    /// The left operand of the per-timestep recurrent GEMM: `h_{t-1}` at the slab
    /// width, `[B, H]`.
    h_narrow: ops::SlabBuf,
    // BPTT channels, [B, H].
    dh_bptt: GTensor<f32>,
    dc_bptt: GTensor<f32>,
    dn_bptt: GTensor<f32>,

    /// The loop's output before the post-cell norm, and where that norm's backward
    /// lands — scratch this cell reuses call to call.
    out_buf: Buf,
    dy_buf: Buf,
    /// Frames of a cell used on its own. Inside a [`Block`](super::block::Block) the
    /// block's frame holds this cell's cache and this stays empty.
    frames: ResidentFrames,
    /// `(B, T)` of the last forward, for [`state_extremes`](Self::state_extremes).
    last_shape: (usize, usize),
    /// bf16 staging for the **whole-sequence** GEMMs (`x·Wx` forward; `dg·Wxᵀ`,
    /// `xᵀ·dg` and `h_prevᵀ·dg` backward). Those run once per call over `[N, ·]`,
    /// exactly like a `Linear`'s, and were the last fp32 SIMT matmuls left on the
    /// profile. The recurrent `Wh` GEMM is deliberately NOT included: it runs per
    /// timestep inside the loop, where the staging would cost a cast per step, and the
    /// fused kernel owns that path anyway.
    gemm_x: ops::GemmBf16,
    gemm_dx: ops::GemmBf16,
    /// Weight cache for the **per-timestep** recurrent GEMMs `h_{t-1}·Whr` and
    /// `dg_t·Whrᵀ`. Separate from the two above only because `GemmBf16` holds one
    /// cached weight and this one is `whr`, not `wx`; both GEMMs read `whr` as their
    /// right operand, so one narrowing per optimizer step serves the whole sweep. The
    /// left operand ([`h_narrow`](Self::h_narrow) forward, [`dgh`](Self::dgh)
    gemm_h: ops::GemmBf16,
    /// Whether the whole-sequence GEMMs take the bf16 path. Pinned at construction so
    /// forward and backward cannot disagree.
    bf16: bool,
    /// Rows of the next call where a document starts: the step there runs exactly as a
    /// sequence's first. See [`set_resets`](Self::set_resets).
    resets: Resets,
}

/// What a forward saves for its backward, carved from a frame — see [`SLstm::carve`].
pub struct SlstmSaved {
    /// The gate buffer `[B, T, 4H]`: pre-activations in forward, and the gate deltas
    /// backward writes over them.
    g: GTensor<f32>,
    slabs: SlstmSlabs,
    post: GpuRmsForward,
}

/// Present `t` at `dims` zeroed, reusing its device buffer when it is large enough. For
/// state / BPTT channels that must start at 0.
fn fit_zeros(gpu: &Gpu, t: &mut GTensor<f32>, dims: &[usize]) {
    fit_uninit(gpu, t, dims);
    t.zero_(gpu);
}

/// Present `t` at `dims`, reusing its device buffer (and its contents) when it is large
/// enough. For outputs a kernel/GEMM overwrites in full. Never shrinking keeps the
/// address stable across the encoder's and decoder's groups, for their graphs.
fn fit_uninit(gpu: &Gpu, t: &mut GTensor<f32>, dims: &[usize]) {
    if t.dims() == dims {
        return;
    }
    if t.capacity() >= dims.iter().product() {
        t.shrink_to(dims);
    } else {
        *t = GTensor::uninit(gpu, dims);
    }
}

impl SLstm {
    /// Build from a CPU cell's host weights (gate order z, i, f, o). The `w{*}`
    /// are `[rows, H]` and the `b{*}` are `[H]`; they are uploaded to the device.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        gpu: &Gpu,
        input: usize,
        hidden: usize,
        wz: &Tensor,
        wi: &Tensor,
        wf: &Tensor,
        wo: &Tensor,
        bz: &Tensor,
        bi: &Tensor,
        bf: &Tensor,
        bo: &Tensor,
        post_gamma: Option<&Tensor>,
    ) -> Self {
        let (h, h4) = (hidden, 4 * hidden);
        let rows = input + h;
        let w = [wz, wi, wf, wo];
        let b = [bz, bi, bf, bo];
        for (g, t) in w.iter().enumerate() {
            assert_eq!(t.dims(), [rows, h], "SLstm::from_parts — gate {g} weight");
            assert_eq!(b[g].dims(), [h], "SLstm::from_parts — gate {g} bias");
        }

        let mut wx = vec![0.0; input * h4];
        let mut whr = vec![0.0; h * h4];
        let mut bcat = vec![0.0; h4];
        for (g, gw) in w.iter().enumerate() {
            let src = gw.data.as_slice();
            for r in 0..rows {
                let (dst, dr) = if r < input {
                    (&mut wx, r)
                } else {
                    (&mut whr, r - input)
                };
                let (from, to) = (r * h, dr * h4 + g * h);
                dst[to..to + h].copy_from_slice(&src[from..from + h]);
            }
            bcat[g * h..(g + 1) * h].copy_from_slice(&b[g].data);
        }

        let up = |d: Vec<f32>, dims: &[usize]| GTensor::from_host(gpu, &Tensor::new(dims, d));
        Self {
            input,
            hidden,
            post_norm: match post_gamma {
                Some(g) => {
                    assert_eq!(g.dims(), [h], "SLstm::from_parts — post_norm gamma");
                    RmsNorm::from_parts(gpu, g)
                }
                None => RmsNorm::new(gpu, h),
            },
            wx: up(wx, &[input, h4]),
            whr: up(whr, &[h, h4]),
            bcat: up(bcat, &[h4]),
            dwx: GTensor::zeros(gpu, &[input, h4]),
            dwhr: GTensor::zeros(gpu, &[h, h4]),
            dbcat: GTensor::zeros(gpu, &[h4]),
            mwx: arena::unbacked(gpu),
            vwx: arena::unbacked(gpu),
            mwhr: arena::unbacked(gpu),
            vwhr: arena::unbacked(gpu),
            mbcat: arena::unbacked(gpu),
            vbcat: arena::unbacked(gpu),
            force_fused_time: None,
            force_batched: None,
            carry: false,
            h_state: GTensor::zeros(gpu, &[0, 0]),
            c_state: GTensor::zeros(gpu, &[0, 0]),
            n_state: GTensor::zeros(gpu, &[0, 0]),
            m_state: GTensor::zeros(gpu, &[0, 0]),
            gh: GTensor::zeros(gpu, &[0, 0]),
            dgh: ops::SlabBuf::new(gpu, &[0, 0]),
            h_narrow: ops::SlabBuf::new(gpu, &[0, 0]),
            dh_bptt: GTensor::zeros(gpu, &[0, 0]),
            dc_bptt: GTensor::zeros(gpu, &[0, 0]),
            dn_bptt: GTensor::zeros(gpu, &[0, 0]),
            out_buf: Buf::new(),
            dy_buf: Buf::new(),
            frames: ResidentFrames::default(),
            last_shape: (0, 0),
            gemm_x: ops::GemmBf16::new(),
            gemm_dx: ops::GemmBf16::new(),
            gemm_h: ops::GemmBf16::new(),
            bf16: ops::gemm_bf16_enabled(gpu),
            resets: Resets::default(),
        }
    }

    /// Freshly-initialised cell, matching `cpu::SLstm::new`'s init exactly
    /// (including the +4.5 forget-gate bias). Post-norm starts at γ=1.
    pub fn new_rand(gpu: &Gpu, input: usize, hidden: usize) -> Self {
        Self::from_cpu(gpu, &crate::cpu::SLstm::new(input, hidden), None)
    }

    /// Upload a CPU cell (weights are copied; grads/moments start at zero).
    pub fn from_cpu(gpu: &Gpu, cpu: &crate::cpu::SLstm, post_gamma: Option<&Tensor>) -> Self {
        Self::from_parts(
            gpu,
            cpu.input_size,
            cpu.hidden_size,
            &cpu.wz,
            &cpu.wi,
            &cpu.wf,
            &cpu.wo,
            &cpu.bz,
            &cpu.bi,
            &cpu.bf,
            &cpu.bo,
            post_gamma,
        )
    }

    #[inline]
    pub fn input_size(&self) -> usize {
        self.input
    }
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// The post-cell norm's scale, for exporting the enclosing block to a CPU
    /// `SLSTMBlock` (which still keeps the norm at block level).
    /// Bring every bf16 weight cache up to date: each is staged only on the paths that
    /// read it (`gemm_h` only on the per-step one).
    pub fn restage(&mut self, gpu: &Gpu) {
        self.gemm_x.restage(gpu, &self.wx, None);
        self.gemm_dx.restage(gpu, &self.wx, None);
        self.gemm_h.restage(gpu, &self.whr, None);
    }

    /// Combined generation of the bf16 weight caches; a forward at a new value restages.
    pub fn weight_gen(&self) -> u64 {
        [&self.gemm_x, &self.gemm_dx, &self.gemm_h].iter().map(|g| g.generation()).sum()
    }

    pub fn post_norm_gamma(&self) -> &GTensor<f32> {
        &self.post_norm.gamma
    }

    /// This cell's saved tensors for a `[B, T, ·]` call, carved from `f` in the one order
    /// its forward and backward share. fp32 for the stabilizer-carrying slabs,
    /// kernel-matched width for the plain activations — see `SlstmSlabs` and `gpu::bf16`.
    pub fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> SlstmSaved {
        let (h, n) = (self.hidden, b * t);
        let sl = gpu.kernels.slab_bf16;
        SlstmSaved {
            g: f.f32(gpu, &[b, t, 4 * h]),
            slabs: SlstmSlabs {
                // `c_entry`/`n_entry` hold one timestep, not the sweep.
                c_entry: f.slab(gpu, &[b, h], false),
                n_entry: f.slab(gpu, &[b, h], false),
                i_prime: f.slab(gpu, &[b, t, h], false),
                f_prime: f.slab(gpu, &[b, t, h], false),
                c: f.slab(gpu, &[b, t, h], false),
                n: f.slab(gpu, &[b, t, h], false),
                zt: f.slab(gpu, &[b, t, h], sl),
                ot: f.slab(gpu, &[b, t, h], sl),
                h_prev: f.slab(gpu, &[b, t, h], sl),
            },
            post: self.post_norm.carve(gpu, f, n),
        }
    }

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

    /// The input a standalone [`forward`](Self::forward) keeps for its backward, carved
    /// after the cell's own tensors, at the width the GEMMs read it. In a
    /// [`Block`](super::block::Block) the block's `norm1_out` plays this part.
    fn carve_x(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> SlabBuf {
        f.slab(gpu, &[b, t, self.input], self.bf16)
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
            fit_uninit(gpu, s, &[b, h]);
        }

        let SlstmSaved { g, slabs, post } = sv;

        g.reshape_to(&[n, h4]);
        let (gemm_x, wx_w) = (&mut self.gemm_x, &self.wx);
        let xv = x.view(gpu, &[n, inp]);
        let xs = xv.at_width(gpu, self.bf16, &cache.temps);
        phase::timed(gpu, phase::Bucket::SlstmGemmFwd, || match &xs.x {
            SlabBuf::Bf16(xb) => gemm_x.run_staged_lhs(gpu, ops::MmForm::Nn, xb, wx_w, g, 0.0),
            SlabBuf::F32(xf) => ops::matmul_nn_into(gpu, xf, wx_w, g, 0.0),
        });
        drop(xs);
        g.reshape_to(&[b, t, h4]);

        let mut out_buf = std::mem::take(&mut self.out_buf);
        let out = out_buf.get_grown(gpu, &[b, t, h]);
        phase::timed(gpu, phase::Bucket::SlstmLoopFwd, || {
            self.fwd_loop(gpu, g, slabs, out, t, carry, cache);
        });

        phase::timed(gpu, phase::Bucket::SlstmCopyFwd, || {
            self.post_norm.forward_saved(gpu, out, y, post);
        });
        self.out_buf = out_buf;
    }

    /// The forward time loop: one cooperative launch when T is long enough, else
    /// step by step.
    fn fwd_loop(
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
            && ops::slstm_fused_time(
                gpu,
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
            && ops::slstm_batched_fwd(
                gpu,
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
    fn fwd_steps(
        &mut self,
        gpu: &Gpu,
        g: &mut GTensor<f32>,
        slabs: &mut SlstmSlabs,
        out: &mut GTensor<f32>,
        t: usize,
        carry: bool,
    ) {
        let (b, h) = (self.h_state.rows(), self.h_state.cols());
        fit_uninit(gpu, &mut self.gh, &[b, 4 * h]);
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
                    ops::SlabBuf::F32(h) => ops::matmul_nn_into(gpu, h, whr, gh, 0.0),
                }
            }
            ops::slstm_step_fused(
                gpu,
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
                fit_zeros(gpu, buf, &[b, h]);
            }
        }

        let mut dy_buf = std::mem::take(&mut self.dy_buf);
        let d_out = dy_buf.get_grown(gpu, &[b, t, h]);
        phase::timed(gpu, phase::Bucket::SlstmCopyBwd, || {
            self.post_norm
                .backward_saved(gpu, dy, y, post, None, d_out, cache);
        });

        phase::timed(gpu, phase::Bucket::SlstmLoopBwd, || {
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
        phase::timed(gpu, phase::Bucket::SlstmGemmBwd, || {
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
                            ops::matmul_nt_into(gpu, dg, wx, dx, 0.0);
                            ops::matmul_tn_into(gpu, xf, dg, dwx, 1.0);
                        }
                    }
                    let mut scratch = cache.temps.get::<f32>(gpu, &[n, h]);
                    let hf = hp.as_f32(gpu, &mut scratch);
                    ops::matmul_tn_into(gpu, hf, dg, dwhr, 1.0);
                }
            }
        });

        let dbcat = &mut self.dbcat;
        phase::timed(gpu, phase::Bucket::SlstmGemmBwd, || {
            ops::add_col_sum(gpu, dbcat, dg, &cache.temps);
        });

        dx.reshape_to(&[b, t, inp]);
    }

    /// The backward time loop — time-fused on the same terms as [`Self::fwd_loop`].
    fn bwd_loop(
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
            && ops::slstm_fused_time_bwd(
                gpu,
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
            && ops::slstm_batched_bwd(
                gpu,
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

    fn bwd_steps(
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
            ops::slstm_step_fused_bwd(
                gpu,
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
                ops::SlabBuf::F32(d) => ops::matmul_nt_into(gpu, d, whr, dh_bptt, 0.0),
            }
        }
    }

    /// Every parameter with its gradient and AdamW moments. The gate matrices decay,
    /// the fused bias does not; the post-cell norm's γ comes last.
    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        self.gemm_x.invalidate_w();
        self.gemm_dx.invalidate_w();
        self.gemm_h.invalidate_w();
        let mut v = vec![
            ParamSlot::new(
                &mut self.wx,
                &mut self.dwx,
                &mut self.mwx,
                &mut self.vwx,
                ParamKind::Decay,
            ),
            ParamSlot::new(
                &mut self.whr,
                &mut self.dwhr,
                &mut self.mwhr,
                &mut self.vwhr,
                ParamKind::Decay,
            ),
            ParamSlot::new(
                &mut self.bcat,
                &mut self.dbcat,
                &mut self.mbcat,
                &mut self.vbcat,
                ParamKind::NoDecay,
            ),
        ];
        v.extend(self.post_norm.param_slots());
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
            b >= SB_MIN_B && ops::slstm_batched_pays(gpu, self.hidden, b)
        })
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

    /// Device bytes held, split `(params, activations)`. Diagnostic — see
    /// [`Hierarchical::retained_report`](super::hierarchical::Hierarchical::retained_report).
    pub fn retained_bytes(&self) -> (usize, usize) {
        let params: usize = [
            &self.wx,
            &self.whr,
            &self.bcat,
            &self.dwx,
            &self.dwhr,
            &self.dbcat,
            &self.mwx,
            &self.vwx,
            &self.mwhr,
            &self.vwhr,
            &self.mbcat,
            &self.vbcat,
        ]
        .iter()
        .map(|t| t.capacity() * 4)
        .sum();
        let opt = self.out_buf.retained_bytes()
            + self.dy_buf.retained_bytes()
            + self.frames.device_bytes();
        let live: usize = [
            &self.h_state,
            &self.c_state,
            &self.n_state,
            &self.m_state,
            &self.gh,
            &self.dh_bptt,
            &self.dc_bptt,
            &self.dn_bptt,
        ]
        .iter()
        .map(|t| t.capacity() * 4)
        .sum::<usize>()
            + self.h_narrow.retained_bytes()
            + self.dgh.retained_bytes();
        let staging = self.gemm_x.retained_bytes()
            + self.gemm_dx.retained_bytes()
            + self.gemm_h.retained_bytes();
        let (pn_p, _) = self.post_norm.retained_bytes();
        (params + pn_p, opt + live + staging)
    }

    pub fn zero_grad(&mut self, gpu: &Gpu) {
        for g in [&mut self.dwx, &mut self.dwhr, &mut self.dbcat] {
            g.zero_(gpu);
        }
        self.post_norm.zero_grad(gpu);
    }

    /// AdamW over this cell's own parameters, then clear the grads. A model steps
    /// its whole `ParamArena` in one launch instead.
    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        arena::step_slots(gpu, &mut self.param_slots(), cfg);
    }
}
#[cfg(test)]
#[path = "../tests/gpu/slstm.rs"]
mod tests;
