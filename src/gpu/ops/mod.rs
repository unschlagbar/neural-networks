//! GPU kernels shared by the layers, one module per family. The kernels of one
//! cell live with that cell (`slstm`, `mlstm`, `kron`).

pub mod elementwise;
pub mod embedding;
pub mod gemm;
pub mod gemm_bf16;
pub mod gemm_lt;
pub mod loss;
pub mod norm;
pub mod optim;
pub mod reduce;
pub mod rows;
pub mod slab;
pub mod swiglu;

pub use elementwise::*;
pub use embedding::*;
pub use gemm::*;
pub use gemm_bf16::*;
pub use gemm_lt::*;
pub use loss::*;
pub use norm::*;
pub use optim::*;
pub use reduce::*;
pub use rows::*;
pub use slab::*;
pub use swiglu::*;

use cudarc::driver::LaunchConfig;

use crate::gpu::Gpu;

impl Gpu {
    /// Launch geometry for a pure elementwise kernel over `n` items.
    pub(crate) fn elem_cfg(&self, n: u32) -> LaunchConfig {
        let sm = (self.sm_count as u32).max(1);
        let mut threads = 256u32;
        if n < sm * threads {
            threads = n.div_ceil(sm).next_power_of_two().clamp(32, 256);
        }
        LaunchConfig {
            grid_dim: (n.div_ceil(threads).max(1), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Block width for per-row kernels: the row length rounded up to a warp, capped at
    /// 1024. A row shorter than the block leaves the tail lanes idle but still coalesced.
    pub(crate) fn row_block_dim(len: usize) -> u32 {
        len.div_ceil(32).clamp(1, 32) as u32 * 32
    }
}

#[cfg(test)]
#[path = "../../tests/gpu/ops/mod.rs"]
mod tests;
