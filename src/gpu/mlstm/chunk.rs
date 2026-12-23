//! mLSTM gate scans and the chunkwise backward helpers.

use super::MlstmKernels;
use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::ops::*;

use crate::gpu::{GTensor, Gpu};

impl MlstmKernels<'_> {
    /// Inclusive cumsum of logσ along T, per row of `f` `[BH, T]` → `fc` `[BH, T]`.
    pub fn cumsum_logsig(&self, f: &GTensor<f32>) -> GTensor<f32> {
        let (bh, t) = (f.rows(), f.cols());
        let mut fc = GTensor::uninit(self.gpu, &[bh, t]);
        let (ti, bhi) = (t as i32, bh as i32);
        let func = self.gpu.kernels.get("cumsum_logsig_block");
        let mut lb = self.gpu.stream.launch_builder(&func);
        lb.arg(&f.buf).arg(&mut fc.buf).arg(&ti).arg(&bhi);
        let cfg = LaunchConfig {
            grid_dim: (bh as u32, 1, 1),
            block_dim: (Gpu::row_block_dim(t), 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }.expect("cumsum_logsig_block");
        fc
    }

    /// Backward of [`mlstm_chunk_ab`], accumulating into the `dfc`/`dig` that
    /// [`Self::dfc_dig`] already wrote from the intra-chunk D̄.
    pub fn chunk_ab_bwd(
        &self,
        db: &GTensor<f32>,
        da: &GTensor<f32>,
        b: &GTensor<f32>,
        a: &GTensor<f32>,
        dfc: &mut GTensor<f32>,
        dig: &mut GTensor<f32>,
    ) {
        let (bh, l) = (b.rows(), b.cols());
        let (li, bh_i) = (l as i32, bh as i32);
        let f = self.gpu.kernels.get("mlstm_chunk_ab_bwd_block");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&db.buf)
            .arg(&da.buf)
            .arg(&b.buf)
            .arg(&a.buf)
            .arg(&mut dfc.buf)
            .arg(&mut dig.buf)
            .arg(&li)
            .arg(&bh_i);
        let cfg = LaunchConfig {
            grid_dim: (bh as u32, 1, 1),
            block_dim: (Gpu::row_block_dim(l), 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }.expect("mlstm_chunk_ab_bwd_block");
    }

    /// Reduce `P` `[BH,T,T]` into `(dfc, dig)` `[BH,T]` (see kernel).
    pub fn dfc_dig(&self, p: &GTensor<f32>) -> (GTensor<f32>, GTensor<f32>) {
        let (bh, t) = (p.shape[0], p.shape[1]);
        let mut dfc = GTensor::uninit(self.gpu, &[bh, t]);
        let mut dig = GTensor::uninit(self.gpu, &[bh, t]);
        let (ti, bht) = (t as i32, (bh * t) as i32);
        let f = self.gpu.kernels.get("mlstm_dfc_dig");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&p.buf)
            .arg(&mut dfc.buf)
            .arg(&mut dig.buf)
            .arg(&ti)
            .arg(&bht);
        unsafe { lb.launch(CrossEntropy::row_block_cfg(bh * t, t)) }.expect("mlstm_dfc_dig");
        (dfc, dig)
    }

    /// Reverse-cumsum + logσ' backward of `fc`: `df[BH,T]` from `dfc` and saved `f`.
    pub fn revcumsum_dlogsig(&self, dfc: &GTensor<f32>, f: &GTensor<f32>) -> GTensor<f32> {
        let (bh, t) = (dfc.rows(), dfc.cols());
        let mut df = GTensor::uninit(self.gpu, &[bh, t]);
        let (ti, bhi) = (t as i32, bh as i32);
        let func = self.gpu.kernels.get("revcumsum_dlogsig_block");
        let mut lb = self.gpu.stream.launch_builder(&func);
        lb.arg(&dfc.buf)
            .arg(&f.buf)
            .arg(&mut df.buf)
            .arg(&ti)
            .arg(&bhi);
        let cfg = LaunchConfig {
            grid_dim: (bh as u32, 1, 1),
            block_dim: (Gpu::row_block_dim(t), 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }.expect("revcumsum_dlogsig_block");
        df
    }
}
