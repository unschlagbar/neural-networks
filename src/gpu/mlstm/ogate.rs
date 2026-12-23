//! mLSTM output gate and the fused head norm + output gate.

use super::MlstmKernels;
use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::ops::*;

use crate::gpu::ops::{push_slab, push_slab_ref};

use super::fused::MlstmFused;
use crate::gpu::GTensor;

/// Widest head the fused head-norm kernels take (`HN_K` elements per lane).
pub(crate) const HEADNORM_MAX_DHV: usize = 32 * 8;

/// Where [`MlstmKernels::headnorm_ogate_bwd`] writes the mLSTM's dqn (`[BH, T]`), computed from
/// the `d_ytil` it makes, so [`MlstmKernels::fused_bw`] need not reduce it again.
pub struct DqnOut<'a> {
    pub fused: &'a MlstmFused,
    pub dqnv: &'a mut GTensor<f32>,
    pub t: usize,
}

impl MlstmKernels<'_> {
    /// Grid for the o-gate pair: `x` over the `d` columns, `y` one block row per row of
    /// the `[rows, d]` shape. The row index is then `blockIdx.y` and the kernels never
    /// divide by the runtime `d`.
    /// `per` is the columns one thread covers.
    pub(crate) fn ogate_cfg(rows: usize, d: usize, per: usize) -> LaunchConfig {
        const T: u32 = 256;
        LaunchConfig {
            grid_dim: ((d.div_ceil(per) as u32).div_ceil(T), rows as u32, 1),
            block_dim: (T, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// o-gate backward into `d_yhat`, with `do_pre` written into `dxh`'s o columns.
    pub fn ogate_bwd(
        &self,
        d_hconcat: &GTensor<f32>,
        xh: &SlabBuf,
        yhat: &GTensor<f32>,
        dxh: &mut SlabBuf,
        d_yhat: &mut GTensor<f32>,
        o_off: usize,
    ) {
        let (rows, d, stride) = (d_hconcat.rows(), d_hconcat.cols(), dxh.dims()[1]);
        let (d_i, stride_i, off_i) = (d as i32, stride as i32, o_off as i32);
        debug_assert_eq!(d_yhat.dims(), d_hconcat.dims(), "ogate_bwd — d_yhat shape");
        let f = self.gpu.kernels.get("ogate_bwd");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&d_hconcat.buf);
        push_slab_ref!(lb, *xh);
        lb.arg(&yhat.buf);
        push_slab!(lb, *dxh);
        lb.arg(&mut d_yhat.buf).arg(&d_i).arg(&stride_i).arg(&off_i);
        unsafe { lb.launch(Self::ogate_cfg(rows, d, 4)) }.expect("ogate_bwd");
    }

    /// o-gate forward: `hconcat = σ(o) ⊙ yhat`, reading `o` out of the fused
    /// `q‖k‖v‖o` projection output at `o_off`. The pre-activation is left as the GEMM
    /// wrote it — [`Self::ogate_bwd`] recomputes σ rather than reading it back.
    pub fn ogate_fwd(
        &self,
        xh: &SlabBuf,
        yhat: &GTensor<f32>,
        hconcat: &mut SlabBuf,
        o_off: usize,
    ) {
        assert_eq!(
            yhat.len(),
            hconcat.dims().iter().product::<usize>(),
            "ogate_fwd: output length mismatch"
        );
        let (rows, d, stride) = (yhat.rows(), yhat.cols(), xh.dims()[1]);
        let (d_i, stride_i, off_i) = (d as i32, stride as i32, o_off as i32);
        let narrow = matches!(hconcat, SlabBuf::Bf16(_));
        assert!(
            !narrow || self.gpu.kernels.slab_bf16,
            "ogate_fwd: a bf16 output needs bf16 slab kernels"
        );
        let f = self.gpu.kernels.get(if narrow {
            "ogate_fwd_slab"
        } else {
            "ogate_fwd"
        });
        let mut lb = self.gpu.stream.launch_builder(&f);
        push_slab_ref!(lb, *xh);
        lb.arg(&yhat.buf);
        match hconcat {
            SlabBuf::F32(t) => lb.arg(&mut t.buf),
            SlabBuf::Bf16(t) => lb.arg(&mut t.buf),
        };
        lb.arg(&d_i).arg(&stride_i).arg(&off_i);
        // `ogate_fwd_slab` covers four columns per thread.
        let per = if narrow { 4 } else { 1 };
        unsafe { lb.launch(Self::ogate_cfg(rows, d, per)) }.expect("ogate_fwd");
    }

    /// Whether the fused head-norm kernels take this head width, with `ytil`, `xh` and
    /// `hconcat` all at the slab width.
    pub fn headnorm_ogate_fits(
        &self,
        dhv: usize,
        ytil: &SlabBuf,
        xh: &SlabBuf,
        hconcat: &SlabBuf,
    ) -> bool {
        let at_slab = |s: &SlabBuf| matches!(s, SlabBuf::Bf16(_)) == self.gpu.kernels.slab_bf16;
        dhv <= HEADNORM_MAX_DHV && at_slab(ytil) && at_slab(xh) && at_slab(hconcat)
    }

    /// One warp per (row, head) group, eight to a block.
    pub(crate) fn headnorm_cfg(groups: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (groups.div_ceil(8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// The mLSTM's head RMSNorm of `ytil` `[rows, heads·dhv]` (γ, `eps`) and its o-gate in
    /// one pass: `inv_rms` per (row, head), `hconcat = σ(o) ⊙ yhat`, and `yhat` itself
    /// only when asked for. `o` is the `o_off` columns of `xh`.
    #[allow(clippy::too_many_arguments)]
    pub fn headnorm_ogate_fwd(
        &self,
        ytil: &SlabBuf,
        gamma: &GTensor<f32>,
        xh: &SlabBuf,
        o_off: usize,
        heads: usize,
        eps: f32,
        inv_rms: &mut GTensor<f32>,
        yhat: Option<&mut GTensor<f32>>,
        hconcat: &mut SlabBuf,
    ) {
        use cudarc::driver::DevicePtrMut;
        let rows = ytil.dims()[0];
        let d = gamma.len();
        let dhv = d / heads;
        assert!(
            self.headnorm_ogate_fits(dhv, ytil, xh, hconcat),
            "headnorm_ogate_fwd: operands"
        );
        assert_eq!(ytil.dims()[1], d, "headnorm_ogate_fwd: ytil width");
        assert_eq!(
            hconcat.dims().iter().product::<usize>(),
            rows * d,
            "headnorm_ogate_fwd: hconcat"
        );
        assert!(
            inv_rms.capacity() >= rows * heads,
            "headnorm_ogate_fwd: inv_rms size"
        );
        let yhat_p = yhat.map_or(0u64, |y| {
            assert!(y.capacity() >= rows * d, "headnorm_ogate_fwd: yhat size");
            y.buf.device_ptr_mut(&self.gpu.stream).0
        });
        let total = rows * heads;
        let (heads_i, dhv_i, stride_i, off_i, total_i) = (
            heads as i32,
            dhv as i32,
            xh.dims()[1] as i32,
            o_off as i32,
            total as i32,
        );
        let f = self.gpu.kernels.get("headnorm_ogate_fwd");
        let mut lb = self.gpu.stream.launch_builder(&f);
        push_slab_ref!(lb, *ytil);
        lb.arg(&gamma.buf);
        push_slab_ref!(lb, *xh);
        lb.arg(&mut inv_rms.buf).arg(&yhat_p);
        match hconcat {
            SlabBuf::F32(t) => lb.arg(&mut t.buf),
            SlabBuf::Bf16(t) => lb.arg(&mut t.buf),
        };
        lb.arg(&heads_i)
            .arg(&dhv_i)
            .arg(&stride_i)
            .arg(&off_i)
            .arg(&eps)
            .arg(&total_i);
        unsafe { lb.launch(Self::headnorm_cfg(total)) }.expect("headnorm_ogate_fwd");
    }

    /// Backward of [`Self::headnorm_ogate_fwd`] from the saved `inv_rms`: `do_pre` into the o
    /// columns of `dxh`, `d_ytil`, and `dγ` accumulated into `dgamma`. `dg_prod` is
    /// `[rows, d]` scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn headnorm_ogate_bwd(
        &self,
        d_hconcat: &GTensor<f32>,
        xh: &SlabBuf,
        ytil: &SlabBuf,
        inv_rms: &GTensor<f32>,
        gamma: &GTensor<f32>,
        dgamma: &mut GTensor<f32>,
        o_off: usize,
        heads: usize,
        dxh: &mut SlabBuf,
        d_ytil: &mut GTensor<f32>,
        dg_prod: &mut GTensor<f32>,
        dqn: Option<DqnOut<'_>>,
        cache: &crate::gpu::temp::TempCache,
    ) {
        let (rows, d) = (d_hconcat.rows(), d_hconcat.cols());
        let dhv = d / heads;
        let (dqn_p, t_i) = match &dqn {
            Some(q) => {
                assert_eq!(q.dqnv.len(), rows * heads, "headnorm_ogate_bwd: dqnv size");
                assert_eq!(
                    rows % q.t,
                    0,
                    "headnorm_ogate_bwd: rows not a multiple of T"
                );
                let f = q.fused;
                (
                    [
                        self.dev_addr(&f.psiv),
                        self.dev_addr(&f.qnv),
                        self.dev_addr(&f.msv),
                        self.dev_addr(&*q.dqnv),
                    ],
                    q.t as i32,
                )
            }
            None => ([0u64; 4], 0),
        };
        assert!(
            dhv <= HEADNORM_MAX_DHV,
            "headnorm_ogate_bwd: head width {dhv}"
        );
        assert_eq!(gamma.len(), d, "headnorm_ogate_bwd: gamma width");
        assert_eq!(ytil.dims(), [rows, d], "headnorm_ogate_bwd: ytil shape");
        assert_eq!(xh.dims(), dxh.dims(), "headnorm_ogate_bwd: dxh shape");
        assert_eq!(
            (d_ytil.rows(), d_ytil.cols()),
            (rows, d),
            "headnorm_ogate_bwd: d_ytil"
        );
        assert_eq!(
            (dg_prod.rows(), dg_prod.cols()),
            (rows, d),
            "headnorm_ogate_bwd: dg_prod"
        );
        let total = rows * heads;
        let (heads_i, dhv_i, stride_i, off_i, total_i) = (
            heads as i32,
            dhv as i32,
            xh.dims()[1] as i32,
            o_off as i32,
            total as i32,
        );
        let f = self.gpu.kernels.get("headnorm_ogate_bwd");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&d_hconcat.buf);
        push_slab_ref!(lb, *xh);
        push_slab_ref!(lb, *ytil);
        lb.arg(&inv_rms.buf).arg(&gamma.buf);
        push_slab!(lb, *dxh);
        lb.arg(&mut d_ytil.buf)
            .arg(&mut dg_prod.buf)
            .arg(&heads_i)
            .arg(&dhv_i)
            .arg(&stride_i)
            .arg(&off_i)
            .arg(&total_i)
            .arg(&dqn_p[0])
            .arg(&dqn_p[1])
            .arg(&dqn_p[2])
            .arg(&dqn_p[3])
            .arg(&t_i);
        unsafe { lb.launch(Self::headnorm_cfg(total)) }.expect("headnorm_ogate_bwd");
        drop(dqn);
        self.gpu.reduce().col_sum_into(
            dgamma,
            WideOrSlab::F32(dg_prod),
            None,
            Some(gamma),
            cache,
            None,
        );
    }
}
