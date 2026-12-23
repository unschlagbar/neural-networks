//! The mLSTM backward.

use super::{MLstm, MlstmSaved, fused, ogate};
use crate::gpu::arena::TrainingCache;
use crate::gpu::offload::OrScratch;
use crate::gpu::ops::SlabBuf;
use crate::gpu::{GTensor, Gpu, ops};
pub use fused::MlstmShape;
pub use ogate::DqnOut;

impl MLstm {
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
            let mut t =
                ops::SlabAt::temp(gpu, &cache.temps, &self.xh_dims(n), gpu.kernels.slab_bf16);
            let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
            self.lin_qkvo.forward_slab_slab(gpu, &xf.x, &mut t.x);
            t
        });
        let xh = sv.xh.or_scratch(xh_tmp.as_mut().map(|t| &mut t.x));
        let mut hconcat = ops::SlabAt::temp(gpu, &cache.temps, &[n, d], self.hconcat_narrow(gpu));
        // The fused kernels rebuild `yhat` from `ytil` and the saved `inv_rms`.
        let fused = gpu
            .mlstm()
            .headnorm_ogate_fits(self.dhv, &sv.fused.ytil, xh, &hconcat.x);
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
            gpu.mlstm().headnorm_ogate_fwd(
                &sv.fused.ytil,
                &self.headnorm.gamma,
                xh,
                self.o_off(),
                self.heads,
                crate::gpu::rms_norm::EPS,
                &mut sv.headnorm.inv_rms,
                None,
                &mut hconcat.x,
            );
        } else {
            let yhat = sv.yhat.or_scratch(yhat_tmp.as_deref_mut());
            gpu.mlstm()
                .ogate_fwd(xh, yhat, &mut hconcat.x, self.o_off());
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
        // The fused head-norm backward also writes dqn for `MlstmKernels::fused_bw`.
        let mut dqnv = fused.then(|| cache.temps.get_small::<f32>(gpu, &[b * h, t]));
        if fused {
            let mut dg_prod = cache.temps.get::<f32>(gpu, &[n, d]);
            let o_off = self.o_off();
            gpu.mlstm().headnorm_ogate_bwd(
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
                dqnv.as_deref_mut().map(|dqnv| DqnOut {
                    fused: &sv.fused,
                    dqnv,
                    t,
                }),
                &cache.temps,
            );
            drop(d_hconcat);
        } else {
            let yhat = sv.yhat.or_scratch(yhat_tmp.as_deref_mut());
            let mut d_yhat = cache.temps.get::<f32>(gpu, &[n, d]);
            gpu.mlstm()
                .ogate_bwd(&d_hconcat, xh, yhat, &mut dxh.x, &mut d_yhat, self.o_off());
            drop(d_hconcat);
            self.headnorm.backward_saved(
                gpu,
                &d_yhat,
                yhat,
                &sv.headnorm,
                None,
                &mut d_ytil,
                cache,
            );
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
            gpu.mlstm()
                .fused_rebuild_states(xh, &sv.gates, shape, &mut sv.fused, &mut avec);
            tmp
        });
        let mut dgates = cache.temps.get_small::<f32>(gpu, &[n, 2 * h]);
        let stateless = sv.fused.stateless();
        let dstate = gpu.mlstm().fused_bw(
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
            if stateless {
                None
            } else {
                self.dstate_spare.take()
            },
            &mut dgates,
            dqnv.as_deref(),
            &cache.temps,
            MlstmShape {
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
}
