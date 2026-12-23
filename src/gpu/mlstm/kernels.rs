//! The mLSTM kernel launchers, as methods of [`MlstmKernels`].

use crate::gpu::Gpu;

/// The mLSTM kernels on one device: gate scans (`chunk`), output gates (`ogate`) and the fused chunkwise TFLA path (`fused*`).
#[derive(Clone, Copy)]
pub struct MlstmKernels<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn mlstm(&self) -> MlstmKernels<'_> {
        MlstmKernels { gpu: self }
    }
}
