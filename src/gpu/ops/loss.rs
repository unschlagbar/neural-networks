//! Softmax cross-entropy, plain and masked.

use cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};

use crate::gpu::{GTensor, Gpu};

/// Softmax cross-entropy kernels on one device.
#[derive(Clone, Copy)]
pub struct CrossEntropy<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn ce(&self) -> CrossEntropy<'_> {
        CrossEntropy { gpu: self }
    }
}

impl CrossEntropy<'_> {
    /// Fused softmax + cross-entropy. Returns `(mean_loss, dlogits)` with
    /// `dlogits = (softmax − onehot) / B`, matching `cpu::loss`.
    pub fn softmax_ce(&self, logits: &GTensor<f32>, targets: &[usize]) -> (f32, GTensor<f32>) {
        let (b, c) = (logits.rows(), logits.cols());
        assert_eq!(
            targets.len(),
            b,
            "softmax_cross_entropy — targets len != batch"
        );
        let inv_b = 1.0 / b as f32;
        let (c_i, b_i) = (c as i32, b as i32);
        let dtargets = self.gpu.embedding().upload_ids(targets);
        let mut dlogits = GTensor::uninit(self.gpu, &[b, c]);
        let mut row_loss = self
            .gpu
            .stream
            .alloc_zeros::<f32>(b)
            .expect("alloc row_loss");
        let f = self.gpu.kernels.get("softmax_ce");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&logits.buf)
            .arg(&dtargets)
            .arg(&mut dlogits.buf)
            .arg(&mut row_loss)
            .arg(&c_i)
            .arg(&inv_b)
            .arg(&b_i);
        unsafe { lb.launch(self.gpu.elem_cfg(b as u32)) }.expect("softmax_ce");
        let losses = self
            .gpu
            .stream
            .clone_dtoh(&row_loss)
            .expect("download row_loss");
        let loss = losses.iter().sum::<f32>() * inv_b;
        (loss, dlogits)
    }

    /// Masked softmax cross-entropy (the hierarchical decode loss). `mask[r] == false`
    /// marks a padding row: zero loss, zero grad. Normalized by the number of valid
    /// rows. Returns `(mean_loss, dlogits)`.
    pub fn masked(
        &self,
        logits: &GTensor<f32>,
        targets: &[usize],
        mask: &[bool],
    ) -> (f32, GTensor<f32>) {
        let num_valid = mask.iter().filter(|&&m| m).count().max(1) as f32;
        self.masked_scaled(logits, targets, mask, 1.0 / num_valid)
    }

    /// Masked CE with an explicit `1/N` normalizer. When one window is split into
    /// several rectangles (the length-grouped word batches), every group must be
    /// scaled by the window's TOTAL valid-row count — not its own — so the summed
    /// losses and gradients equal the single-rectangle result.
    pub fn masked_scaled(
        &self,
        logits: &GTensor<f32>,
        targets: &[usize],
        mask: &[bool],
        inv: f32,
    ) -> (f32, GTensor<f32>) {
        let r = logits.rows();
        assert_eq!(targets.len(), r, "masked CE — targets len != rows");
        assert_eq!(mask.len(), r, "masked CE — mask len != rows");
        let dtargets = self.gpu.embedding().upload_ids(targets);
        let mask_u: Vec<u32> = mask.iter().map(|&m| m as u32).collect();
        let dmask = self.gpu.embedding().upload_ids_u32(&mask_u);
        self.masked_u32(logits, &dtargets.slice(..), &dmask.slice(..), inv)
    }

    /// [`Self::masked_scaled`] against target/mask buffers already
    /// resident on the device.
    pub fn masked_u32(
        &self,
        logits: &GTensor<f32>,
        dtargets: &CudaView<'_, u32>,
        dmask: &CudaView<'_, u32>,
        inv: f32,
    ) -> (f32, GTensor<f32>) {
        let mut dlogits = GTensor::uninit(self.gpu, logits.dims());
        let mut row_loss = GTensor::uninit(self.gpu, &[logits.rows()]);
        let loss = self.masked_u32_into(
            logits,
            dtargets,
            dmask,
            inv,
            &mut dlogits,
            &mut row_loss,
            None,
        );
        (loss, dlogits)
    }

    /// [`Self::masked_u32`], optionally accumulating the group's loss into
    /// a device scalar instead of reading it back.
    pub fn masked_u32_into(
        &self,
        logits: &GTensor<f32>,
        dtargets: &CudaView<'_, u32>,
        dmask: &CudaView<'_, u32>,
        inv: f32,
        dlogits: &mut GTensor<f32>,
        row_loss: &mut GTensor<f32>,
        acc: Option<&mut CudaSlice<f32>>,
    ) -> f32 {
        let (r, c) = (logits.rows(), logits.cols());
        assert_eq!(dlogits.dims(), [r, c], "masked CE: dlogits shape");
        assert_eq!(row_loss.len(), r, "masked CE: row_loss length");
        row_loss.zero_(self.gpu);
        let (c_i, r_i) = (c as i32, r as i32);
        let f = self.gpu.kernels.get("masked_softmax_ce_block");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&logits.buf)
            .arg(dtargets)
            .arg(dmask)
            .arg(&mut dlogits.buf)
            .arg(&mut row_loss.buf)
            .arg(&c_i)
            .arg(&inv)
            .arg(&r_i);
        // One block per row; the row is C wide, so size the block to it.
        let cfg = LaunchConfig {
            grid_dim: (r as u32, 1, 1),
            block_dim: (Gpu::row_block_dim(c), 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }.expect("masked_softmax_ce_block");
        match acc {
            Some(dst) => {
                self.gpu.reduce().sum_into(&row_loss.buf, r, inv, dst);
                0.0
            }
            None => {
                let losses = row_loss.to_host(self.gpu).data;
                losses.iter().sum::<f32>() * inv
            }
        }
    }

    /// Launch config for a kernel running one block per row, lanes walking the row.
    /// `row_len` sets the block width so short rows do not launch idle warps; the
    /// shared-memory reduction those kernels use assumes at most 32 warps.
    pub(crate) fn row_block_cfg(rows: usize, row_len: usize) -> LaunchConfig {
        let block = row_len.next_power_of_two().clamp(32, 256);
        LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}
