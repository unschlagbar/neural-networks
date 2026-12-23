//! The sLSTM kernel launchers, as methods of [`SlstmKernels`].

use crate::gpu::Gpu;

/// The sLSTM kernels on one device: per-step (`step`), time-fused (`fused`) and batch-parallel (`batched`).
#[derive(Clone, Copy)]
pub struct SlstmKernels<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn slstm(&self) -> SlstmKernels<'_> {
        SlstmKernels { gpu: self }
    }
}
