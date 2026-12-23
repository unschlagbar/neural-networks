//! RMSNorm forward and backward.

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::ops::*;

use crate::gpu::{GTensor, Gpu};

/// RMSNorm kernels on one device.
#[derive(Clone, Copy)]
pub struct RmsNormKernels<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn rms(&self) -> RmsNormKernels<'_> {
        RmsNormKernels { gpu: self }
    }
}

/// The one intermediate a GPU RMSNorm forward saves: `1/rms(x)` per normalization
/// group, `[N]` for a plain norm.
pub struct GpuRmsForward {
    /// `[B * F/group]`, one per normalization group.
    pub inv_rms: GTensor<f32>,
}

/// Threads per block for the RMSNorm kernels. Must match `RMSN_THREADS` in the
/// kernel source.
pub(crate) const RMSN_THREADS: u32 = 256;

/// The forward's output, at either width. Mutable, so it cannot reuse [`WideOrSlab`].
pub(crate) enum RmsOut<'a> {
    F32(&'a mut GTensor<f32>),
    Slab(&'a mut SlabBuf),
}

impl RmsNormKernels<'_> {
    /// Grouped RMSNorm forward (plain: `group == F`; head-wise: `group == dhv`).
    /// Returns `(out, saved)`.
    pub fn forward(
        &self,
        x: &GTensor<f32>,
        gamma: &GTensor<f32>,
        group: usize,
        eps: f32,
    ) -> (GTensor<f32>, GpuRmsForward) {
        let (b, f) = (x.rows(), x.cols());
        let total_groups = b * (f / group);
        let mut out = GTensor::uninit(self.gpu, &[b, f]);
        let mut saved = GpuRmsForward {
            inv_rms: GTensor::uninit(self.gpu, &[total_groups]),
        };
        self.forward_into(x, gamma, group, eps, &mut out, &mut saved);
        (out, saved)
    }

    /// Launch shape for the RMSNorm kernels: one block per (row, group), as wide as the
    /// group (up to [`RMSN_THREADS`]), so a head norm of `dhv = 16` does not idle 15/16
    /// of a block.
    pub(crate) fn launch_cfg(total_groups: usize, group: usize) -> LaunchConfig {
        let threads = (group.next_power_of_two() as u32).clamp(32, RMSN_THREADS);
        LaunchConfig {
            grid_dim: (total_groups as u32, 1, 1),
            block_dim: (threads, 1, 1),
            // One float per warp for the cross-warp fold.
            shared_mem_bytes: (threads / 32) * std::mem::size_of::<f32>() as u32,
        }
    }

    pub fn forward_into(
        &self,
        x: &GTensor<f32>,
        gamma: &GTensor<f32>,
        group: usize,
        eps: f32,
        out: &mut GTensor<f32>,
        saved: &mut GpuRmsForward,
    ) {
        self.forward_launch(x, None, gamma, group, eps, RmsOut::F32(out), saved);
    }

    /// [`Self::forward_into`] writing a slab.
    pub fn forward_into_slab(
        &self,
        x: &GTensor<f32>,
        add: Option<(&GTensor<f32>, &mut GTensor<f32>)>,
        gamma: &GTensor<f32>,
        group: usize,
        eps: f32,
        out: &mut SlabBuf,
        saved: &mut GpuRmsForward,
    ) {
        out.fit(self.gpu, x.dims());
        self.forward_launch(x, add, gamma, group, eps, RmsOut::Slab(out), saved);
    }

    /// Device address of `t`, or null, for a kernel's optional operand.
    pub(crate) fn addr_or_null<T>(&self, t: Option<&GTensor<T>>) -> u64 {
        use cudarc::driver::DevicePtr;
        t.map_or(0, |t| t.buf.device_ptr(&self.gpu.stream).0)
    }

    pub(crate) fn forward_launch(
        &self,
        x: &GTensor<f32>,
        add: Option<(&GTensor<f32>, &mut GTensor<f32>)>,
        gamma: &GTensor<f32>,
        group: usize,
        eps: f32,
        out: RmsOut<'_>,
        saved: &mut GpuRmsForward,
    ) {
        let (b, f) = x.as_2d();
        let (x2, z) = match add {
            Some((x2, z)) => {
                assert_eq!(x2.as_2d(), (b, f), "rms_norm_forward: residual shape");
                assert_eq!(z.as_2d(), (b, f), "rms_norm_forward: sum shape");
                (self.addr_or_null(Some(x2)), self.addr_or_null(Some(&*z)))
            }
            None => (0, 0),
        };
        let groups_per_row = f / group;
        let total_groups = b * groups_per_row;
        assert_eq!(
            saved.inv_rms.len(),
            total_groups,
            "rms_norm_forward: inv_rms length"
        );
        let (gpr_i, group_i, tg_i) = (groups_per_row as i32, group as i32, total_groups as i32);
        let cfg = Self::launch_cfg(total_groups, group);
        let name = match &out {
            RmsOut::Slab(SlabBuf::Bf16(_)) => "rms_norm_forward_slab",
            _ => "rms_norm_forward",
        };
        let func = self.gpu.kernels.get(name);
        let mut lb = self.gpu.stream.launch_builder(&func);
        lb.arg(&x.buf).arg(&x2).arg(&z).arg(&gamma.buf);
        match out {
            RmsOut::F32(t) => {
                assert_eq!(t.as_2d(), (b, f), "rms_norm_forward: out shape");
                lb.arg(&mut t.buf)
            }
            RmsOut::Slab(SlabBuf::F32(t)) => {
                assert_eq!(t.as_2d(), (b, f), "rms_norm_forward: out shape");
                lb.arg(&mut t.buf)
            }
            RmsOut::Slab(SlabBuf::Bf16(t)) => {
                assert_eq!(t.as_2d(), (b, f), "rms_norm_forward: out shape");
                lb.arg(&mut t.buf)
            }
        };
        lb.arg(&mut saved.inv_rms.buf)
            .arg(&gpr_i)
            .arg(&group_i)
            .arg(&eps)
            .arg(&tg_i);
        unsafe { lb.launch(cfg) }.expect("rms_norm_forward");
    }

    /// Grouped RMSNorm backward. Accumulates γ grad into `dgamma`, returns `dX`.
    pub fn backward(
        &self,
        dy: &GTensor<f32>,
        fwd: &GpuRmsForward,
        y: &GTensor<f32>,
        gamma: &GTensor<f32>,
        dgamma: &mut GTensor<f32>,
        group: usize,
        cache: &crate::gpu::temp::TempCache,
    ) -> GTensor<f32> {
        let mut dx = GTensor::uninit(self.gpu, &[dy.rows(), dy.cols()]);
        self.backward_into(
            dy,
            fwd,
            WideOrSlab::F32(y),
            gamma,
            dgamma,
            group,
            None,
            &mut dx,
            cache,
        );
        dx
    }

    /// Grouped RMSNorm backward into a caller-owned `dx` — the no-allocation form of
    /// [`Self::backward`]. `dgamma` is accumulated into (not overwritten); `dx` is
    /// written in full, as the norm's input gradient plus `resid` when given.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_into(
        &self,
        dy: &GTensor<f32>,
        fwd: &GpuRmsForward,
        y: WideOrSlab<'_>,
        gamma: &GTensor<f32>,
        dgamma: &mut GTensor<f32>,
        group: usize,
        resid: Option<&GTensor<f32>>,
        dx: &mut GTensor<f32>,
        cache: &crate::gpu::temp::TempCache,
    ) {
        let (b, f) = dy.as_2d();
        let groups_per_row = f / group;
        let total_groups = b * groups_per_row;
        assert_eq!(dx.as_2d(), (b, f), "rms_norm_backward: dx shape");
        assert_eq!(y.as_2d(), (b, f), "rms_norm_backward: y shape");
        if let Some(r) = resid {
            assert_eq!(r.as_2d(), (b, f), "rms_norm_backward: residual shape");
        }
        let resid = self.addr_or_null(resid);
        let (gpr_i, group_i, tg_i) = (groups_per_row as i32, group as i32, total_groups as i32);
        let cfg = Self::launch_cfg(total_groups, group);
        // `dy` and `dx` stay fp32 either way: `dx` continues into the residual chain.
        let func = self
            .gpu
            .kernels
            .get(y.pick("rms_norm_backward", "rms_norm_backward_slab"));
        let mut lb = self.gpu.stream.launch_builder(&func);
        lb.arg(&dy.buf);
        push_wos!(lb, y);
        lb.arg(&fwd.inv_rms.buf)
            .arg(&gamma.buf)
            .arg(&resid)
            .arg(&mut dx.buf)
            .arg(&gpr_i)
            .arg(&group_i)
            .arg(&tg_i);
        unsafe { lb.launch(cfg) }.expect("rms_norm_backward");
        self.gpu
            .reduce()
            .add_col_sum_mul_div(dgamma, dy, y, gamma, cache);
    }
}
