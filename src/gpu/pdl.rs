//! Programmatic dependent launches (sm_90 on). A kernel launched this way may start
//! while the kernel before it in the stream still runs, once every block of that one
//! has run `griddepcontrol.launch_dependents`. It then reads the producer's results
//! chunk by chunk as their tickets in [`Gpu::chunk_tickets`] come up
//! (`kron_signal` / `kron_await` in `kron.cu`), and one of its blocks waits for the
//! producer to finish before exiting, so whatever follows the pair still sees all the
//! producer wrote. cudarc sets no launch attributes, so these go through
//! `cuLaunchKernelEx` with the handle [`Kernels::handle`](super::kernels::Kernels::handle)
//! gives.

use std::ffi::c_void;

use cudarc::driver::{DevicePtr, LaunchConfig, sys};

use super::Gpu;

/// Whether dependents launch as such; off, every kernel waits for the one before it.
/// `NN_NO_PDL=1` starts it off.
static ENABLED: std::sync::LazyLock<std::sync::atomic::AtomicBool> = std::sync::LazyLock::new(|| {
    std::sync::atomic::AtomicBool::new(!std::env::var("NN_NO_PDL").is_ok_and(|v| v != "0"))
});

/// Turn programmatic dependent launches on or off for launches from now on.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Tickets in [`Gpu::chunk_tickets`]: one per (sequence, head, chunk) of a call.
pub const CHUNK_TICKETS: usize = 1 << 16;

/// Kernel arguments by value, each in an 8-byte cell; an `i32` or `f32` sits in the
/// low half.
#[derive(Default)]
pub struct RawArgs(Vec<u64>);

impl RawArgs {
    pub fn ptr(&mut self, addr: u64) -> &mut Self {
        self.0.push(addr);
        self
    }

    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.0.push(u64::from(v as u32));
        self
    }

    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.0.push(u64::from(v.to_bits()));
        self
    }
}

/// Zero the first `n` tickets on `gpu.stream`, before the producer that raises them.
pub fn reset_tickets(gpu: &Gpu, n: usize) -> u64 {
    assert!(n <= CHUNK_TICKETS, "pdl: {n} chunk tickets past {CHUNK_TICKETS}");
    let addr = gpu.chunk_tickets.device_ptr(&gpu.stream).0;
    // SAFETY: `addr` is the live tickets allocation, at least `n` u32 long.
    let r = unsafe { sys::cuMemsetD32Async(addr, 0, n, gpu.stream.cu_stream()) };
    assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "pdl: zeroing tickets: {r:?}");
    addr
}

/// Launch `f` on `gpu.stream`, with `dependent` as a programmatic dependent of the
/// kernel before it, else in plain stream order.
///
/// # Safety
/// `args` must match `f`'s parameters in number and type, as for any raw launch,
/// and a dependent `f` must wait on its producer's tickets before reading what it
/// writes.
pub unsafe fn launch(gpu: &Gpu, f: sys::CUfunction, cfg: LaunchConfig, args: &mut RawArgs, dependent: bool, what: &str) {
    let mut ptrs: Vec<*mut c_void> = args.0.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
    // SAFETY: a zeroed attribute is a valid value of the plain-data union.
    let mut attr: sys::CUlaunchAttribute = unsafe { std::mem::zeroed() };
    attr.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed = 1;
    let lc = sys::CUlaunchConfig {
        gridDimX: cfg.grid_dim.0,
        gridDimY: cfg.grid_dim.1,
        gridDimZ: cfg.grid_dim.2,
        blockDimX: cfg.block_dim.0,
        blockDimY: cfg.block_dim.1,
        blockDimZ: cfg.block_dim.2,
        sharedMemBytes: cfg.shared_mem_bytes,
        hStream: gpu.stream.cu_stream(),
        attrs: &mut attr,
        numAttrs: u32::from(dependent && ENABLED.load(std::sync::atomic::Ordering::Relaxed)),
    };
    // SAFETY: the caller's contract; `ptrs` and `attr` outlive the call.
    let r = unsafe { sys::cuLaunchKernelEx(&lc, f, ptrs.as_mut_ptr(), std::ptr::null_mut()) };
    assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "pdl: launching {what}: {r:?}");
}
