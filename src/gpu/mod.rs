//! CUDA backend (feature `cuda`).

use std::sync::Arc;

use cudarc::cublas::CudaBlas;
use cudarc::cublaslt::CudaBlasLT;
use cudarc::driver::{CudaContext, CudaStream};

pub mod arena;
pub mod audio;
pub mod audio_sample;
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
pub mod profile;
pub mod rms_norm;
pub mod slstm;
pub mod temp;
pub mod tiny;
pub mod train;
pub mod word_groups;

pub use arena::{ParamArena, ParamKind, ParamSlot};
pub use bf16::Slab;
pub use buf::{Buf, SlabSlot};
pub use gtensor::{GBuf, GTensor};
use kernels::Kernels;
pub use offload::{Frame, FrameStack, SharedFrames};
pub use temp::{Temp, TempCache};

/// Flags for an event the host will wait on with `synchronize`. The context's
/// scheduling policy does not reach `cuEventSynchronize` — an event spins unless it
/// was *created* with `CU_EVENT_BLOCKING_SYNC` — so host-waited events need this.
pub fn host_wait_event_flags() -> Option<cudarc::driver::sys::CUevent_flags> {
    Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC)
}

/// A live CUDA device: the context, its default stream, a cuBLAS handle, and the
/// NVRTC-compiled kernel set. Cheap to clone (every field is an `Arc`). Created
/// once via [`Gpu::new`].
#[derive(Clone)]
pub struct Gpu {
    pub context: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub blas: Arc<CudaBlas>,
    /// cuBLASLt handle, for GEMMs that fold the bias into the epilogue instead of
    /// seeding it with `broadcast_row` (see `Linear::forward_raw`). Shares `stream`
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
    /// the ceiling on its block count — see `ops::slstm_fused_time_geometry`.
    pub sm_count: usize,
    /// 32-bit registers one SM's file holds. Shared memory is not the only thing
    /// that can keep a block off an SM entirely, and a cooperative launch that
    /// cannot place one block deadlocks rather than running slowly — see
    /// `ops::fused_fwd_threads_for`.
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

fn set_blas_workspace(blas: &CudaBlas, ws: &cudarc::driver::CudaSlice<u8>, stream: &CudaStream) -> Result<(), String> {
    use cudarc::driver::DevicePtr;
    let (ptr, _sync) = ws.device_ptr(stream);
    // SAFETY: `ws` is a live device allocation of `BLAS_WORKSPACE` bytes that the
    // `Gpu` keeps alive as long as the handle.
    let status = unsafe {
        cudarc::cublas::sys::cublasSetWorkspace_v2(*blas.handle(), ptr as *mut _, BLAS_WORKSPACE)
    };
    match status {
        cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS => Ok(()),
        e => Err(format!("cublasSetWorkspace failed: {e:?}")),
    }
}


impl Gpu {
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
        keep_pool_cached()?;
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
        set_blas_workspace(&blas, &blas_workspace, &stream)?;
        Ok(Self {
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
        })
    }
}

/// Device memory currently **allocated** from the async pool, in MB.
pub fn pool_used_mb() -> Option<f64> {
    use cudarc::driver::sys;
    let pool = unsafe {
        let dev = cudarc::driver::result::device::get(0).ok()?;
        cudarc::driver::result::device::get_default_mem_pool(dev).ok()?
    };
    let mut v: u64 = 0;
    unsafe {
        cudarc::driver::result::mem_pool::get_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            &mut v as *mut u64 as *mut std::ffi::c_void,
        )
        .ok()?;
    }
    Some(v as f64 / (1024.0 * 1024.0))
}

/// The async pool's default release threshold is 0: every synchronize hands its free
/// blocks back to the driver, and the next window maps them again. Only `trim_pool`
/// releases memory.
fn keep_pool_cached() -> Result<(), String> {
    use cudarc::driver::{result, sys};
    let mut keep = u64::MAX;
    unsafe {
        let dev = result::device::get(0).map_err(|e| format!("device query failed: {e:?}"))?;
        let pool = result::device::get_default_mem_pool(dev)
            .map_err(|e| format!("default mem pool query failed: {e:?}"))?;
        result::mem_pool::set_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &mut keep as *mut u64 as *mut std::ffi::c_void,
        )
        .map_err(|e| format!("setting pool release threshold failed: {e:?}"))
    }
}

/// Hand every cached-but-unused block in the async pool back to the driver.
pub fn trim_pool(gpu: &Gpu) {
    gpu.stream.synchronize().expect("sync before trim");
    unsafe {
        let Ok(dev) = cudarc::driver::result::device::get(0) else {
            return;
        };
        let Ok(pool) = cudarc::driver::result::device::get_default_mem_pool(dev) else {
            return;
        };
        let _ = cudarc::driver::result::mem_pool::trim_to(pool, 0);
    }
}

#[cfg(test)]
#[path = "../tests/gpu.rs"]
mod tests;
#[cfg(test)]
use tests::test_gpu;
