//! CUDA backend (feature `cuda`).

use std::sync::Arc;

use cudarc::cublas::CudaBlas;
use cudarc::cublaslt::CudaBlasLT;
use cudarc::driver::{CudaContext, CudaStream};

pub mod arena;
pub mod audio;
pub mod audio_train;
pub mod bf16;
pub mod block;
pub mod buf;
pub mod flat;
pub mod graph;
pub mod gtensor;
pub mod hierarchical;
pub mod kernels;
pub mod kron;
pub mod linear;
pub mod lm;
pub mod mlstm;
pub mod offload;
pub mod ops;
pub mod pdl;
pub mod pool;
pub mod profile;
pub mod rms_norm;
pub mod run_ahead;
pub mod slstm;
pub mod speech;
pub mod temp;
pub mod word_groups;

pub use arena::{ParamArena, ParamKind, ParamSlot};
pub use bf16::Slab;
pub use buf::{Buf, SlabSlot};
pub use gtensor::{GBuf, GTensor};
use kernels::Kernels;
pub use offload::{Frame, FrameStack, SharedFrames};
use pool::MemPool;
pub use temp::{Temp, TempCache};

/// A live CUDA device: the context, its default stream, a cuBLAS handle, and the
/// NVRTC-compiled kernel set. Cheap to clone (every field is an `Arc`). Created
/// once via [`Gpu::new`].
#[derive(Clone)]
pub struct Gpu {
    pub context: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub blas: Arc<CudaBlas>,
    /// cuBLASLt handle, for GEMMs that fold the bias into the epilogue instead of
    /// seeding it with `Reduce::broadcast_row` (see `Linear::forward_raw`). Shares `stream`
    /// with `blas`, so the two stay in issue order.
    pub blas_lt: Arc<CudaBlasLT>,
    pub kernels: Arc<Kernels>,
    /// Most shared memory a single block may opt into on this device, in bytes
    /// (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`). The fused mLSTM
    /// kernels keep their whole decay matrix in shared memory, so at large head
    /// dims they can exceed this — see `MLstm::fused_chunk`, which falls back to
    /// the op-at-a-time path rather than failing the opt-in.
    pub max_shared_optin: usize,
    /// Number of SMs. A cooperative launch's grid must be co-resident, so this is
    /// the ceiling on its block count — see `SlstmKernels::fused_time_geometry`.
    pub sm_count: usize,
    /// 32-bit registers one SM's file holds. Shared memory is not the only thing
    /// that can keep a block off an SM entirely, and a cooperative launch that
    /// cannot place one block deadlocks rather than running slowly — see
    /// `SlstmKernels::fused_fwd_threads_for`.
    pub regs_per_sm: usize,
    /// One counter per column tile for the banded `col_sum_part`, whose last block
    /// per tile folds the bands. All-zero between launches; shared by clones, which
    /// is sound because they share `stream` too.
    pub col_sum_tickets: Arc<cudarc::driver::CudaSlice<u32>>,
    /// Per-chunk ready counts a producer kernel raises for the programmatic
    /// dependent running beside it (see [`pdl`]). Zeroed before each producer, and
    /// one pair runs at a time, so every pair shares them.
    pub chunk_tickets: Arc<cudarc::driver::CudaSlice<u32>>,
    /// cuBLAS's workspace, set once. Without one cuBLAS allocates its own on use,
    /// which puts allocation nodes into captured graphs.
    pub blas_workspace: Arc<cudarc::driver::CudaSlice<u8>>,
}

/// cuBLAS's recommended workspace for sm_90 and newer.
const BLAS_WORKSPACE: usize = 32 << 20;


impl Gpu {
    /// Flags for an event the host will wait on with `synchronize`. The context's
    /// scheduling policy does not reach `cuEventSynchronize` — an event spins unless it
    /// was *created* with `CU_EVENT_BLOCKING_SYNC` — so host-waited events need this.
    pub const HOST_WAIT_EVENT: Option<cudarc::driver::sys::CUevent_flags> =
        Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC);

    /// Initialise CUDA device 0. Returns an error string (rather than panicking)
    pub fn new() -> Result<Self, String> {
        let context = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e:?}"))?;
        // Leaving the default stream also puts cudarc into "multi stream mode", where
        // every `CudaSlice` records a CUDA event on each use so that buffers shared
        // across streams stay ordered. We submit everything to the one stream below,
        // in issue order, so that bookkeeping buys nothing and costs host time on the
        // per-launch path we are here to shorten.
        //
        // NOTE: this is what a second stream would have to contend with — the flag
        // removes the automatic cross-stream ordering, so any future multi-stream
        // work must place its own events explicitly.
        //
        // SAFETY: the contract is "the caller manages stream synchronization". There
        // is a single stream, so program order *is* the synchronization. Must happen
        // before any allocation — the flag only affects slices created after it.
        unsafe { context.disable_event_tracking() };
        // Host waits park the thread instead of spinning.
        context
            .set_blocking_synchronize()
            .map_err(|e| format!("setting blocking sync failed: {e:?}"))?;
        let stream = context
            .new_stream()
            .map_err(|e| format!("stream creation failed: {e:?}"))?;
        MemPool::device0()?.keep_cached()?;
        let blas =
            CudaBlas::new(stream.clone()).map_err(|e| format!("cuBLAS init failed: {e:?}"))?;
        let blas_lt =
            CudaBlasLT::new(stream.clone()).map_err(|e| format!("cuBLASLt init failed: {e:?}"))?;
        let kernels = Kernels::load(&context)?;
        let max_shared_optin = context
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            )
            .map_err(|e| format!("querying max shared memory failed: {e:?}"))? as usize;
        let sm_count = context
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
            .map_err(|e| format!("querying SM count failed: {e:?}"))?
            as usize;
        let regs_per_sm = context
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
            .map_err(|e| format!("querying register file size failed: {e:?}"))? as usize;
        let col_sum_tickets = stream
            .alloc_zeros::<u32>(ops::COL_SUM_TICKETS)
            .map_err(|e| format!("allocating col_sum tickets failed: {e:?}"))?;
        let chunk_tickets = stream
            .alloc_zeros::<u32>(pdl::CHUNK_TICKETS)
            .map_err(|e| format!("allocating chunk tickets failed: {e:?}"))?;
        let blas_workspace = unsafe { stream.alloc::<u8>(BLAS_WORKSPACE) }
            .map_err(|e| format!("allocating the cuBLAS workspace failed: {e:?}"))?;
        let gpu = Self {
            context,
            stream,
            blas_workspace: Arc::new(blas_workspace),
            blas: Arc::new(blas),
            blas_lt: Arc::new(blas_lt),
            kernels: Arc::new(kernels),
            max_shared_optin,
            sm_count,
            regs_per_sm,
            col_sum_tickets: Arc::new(col_sum_tickets),
            chunk_tickets: Arc::new(chunk_tickets),
        };
        gpu.set_blas_workspace()?;
        Ok(gpu)
    }

    fn set_blas_workspace(&self) -> Result<(), String> {
        use cudarc::driver::DevicePtr;
        let (ptr, _sync) = self.blas_workspace.device_ptr(&self.stream);
        // SAFETY: `blas_workspace` is a live device allocation of `BLAS_WORKSPACE`
        // bytes that the `Gpu` keeps alive as long as the handle.
        let handle = *self.blas.handle();
        let status = unsafe {
            cudarc::cublas::sys::cublasSetWorkspace_v2(handle, ptr as *mut _, BLAS_WORKSPACE)
        };
        match status {
            cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS => Ok(()),
            e => Err(format!("cublasSetWorkspace failed: {e:?}")),
        }
    }
}

#[cfg(test)]
#[path = "../tests/gpu.rs"]
mod tests;
#[cfg(test)]
use tests::test_gpu;
