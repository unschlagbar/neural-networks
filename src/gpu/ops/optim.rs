//! The fp32 AdamW reference step.

use cudarc::driver::PushKernelArg;

use crate::cpu::optim::AdamCfg;

use crate::gpu::{GTensor, Gpu};

/// The fp32 AdamW reference step on one device.
#[derive(Clone, Copy)]
pub struct Adamw<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn adamw(&self) -> Adamw<'_> {
        Adamw { gpu: self }
    }
}

impl Adamw<'_> {
    /// One AdamW step of `param` from `grad`, updating moments `m`/`v` in place.
    pub fn step(
        &self,
        param: &mut GTensor<f32>,
        grad: &GTensor<f32>,
        m: &mut GTensor<f32>,
        v: &mut GTensor<f32>,
        cfg: &AdamCfg,
        decay: bool,
    ) {
        let n = param.len();
        let n_i = n as i32;
        let bc1 = 1.0 - cfg.beta1.powi(cfg.t as i32);
        let bc2 = 1.0 - cfg.beta2.powi(cfg.t as i32);
        let wd = if decay { cfg.weight_decay } else { 0.0 };
        let (lr, b1, b2, eps, clip) = (cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.clip);
        let f = self.gpu.kernels.get("adamw");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut param.buf)
            .arg(&grad.buf)
            .arg(&mut m.buf)
            .arg(&mut v.buf)
            .arg(&lr)
            .arg(&b1)
            .arg(&b2)
            .arg(&eps)
            .arg(&wd)
            .arg(&bc1)
            .arg(&bc2)
            .arg(&clip)
            .arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("adamw");
    }
}
