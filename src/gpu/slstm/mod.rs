//! Device-resident batched sLSTM cell, the GPU counterpart of
//! [`cpu::slstm::SLstm`](crate::cpu::slstm::SLstm).
//!
//! Weights are stored fused, gate order z, i, f, o: `wx [in, 4H]`, `whr [H, 4H]`,
//! `bcat [4H]`. The cell owns its post-cell RMSNorm.

mod backward;
mod cell;
pub mod batched;
mod forward;
pub mod fused;
pub mod kernels;
mod saved;
mod state;
pub mod step;

pub use saved::SlstmSaved;
pub use kernels::SlstmKernels;
pub use step::SlstmSlabs;
use super::arena::{ParamKind, ParamSlot};
use super::block::Resets;
use super::offload::ResidentFrames;
use super::ops::{self};
use super::rms_norm::RmsNorm;
use super::{Buf, GTensor, Gpu};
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

    /// Pins the batch-parallel fused path (`SlstmKernels::batched_fwd`), the mma-based twin of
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
    /// `SlstmKernels::step_fused` in `kernels.rs`.
    gh: GTensor<f32>,
    /// The backward twin of [`gh`](Self::gh): this timestep's gate deltas, `[B, 4H]`,
    /// at the slab width. `SlstmKernels::step_fused_bwd` writes it, `dh = dg·Whᵀ` reads it —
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
            mwx: GTensor::unbacked(gpu),
            vwx: GTensor::unbacked(gpu),
            mwhr: GTensor::unbacked(gpu),
            vwhr: GTensor::unbacked(gpu),
            mbcat: GTensor::unbacked(gpu),
            vbcat: GTensor::unbacked(gpu),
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
            bf16: gpu.matmul().bf16_enabled(),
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
        ParamSlot::step_all(gpu, &mut self.param_slots(), cfg);
    }
}

#[cfg(test)]
#[path = "../../tests/gpu/slstm.rs"]
mod tests;
