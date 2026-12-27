//! Programmatic dependent launches (sm_90 on). A kernel launched this way may start
//! while the kernel before it in the stream still runs, once every block of that one
//! has run `griddepcontrol.launch_dependents`. It then reads the producer's results
//! chunk by chunk as their tickets in [`Gpu::chunk_tickets`] come up
//! (`kron_signal` / `kron_await` in `kron.cu`), and one of its blocks waits for the
//! producer to finish before exiting, so whatever follows the pair still sees all the
//! producer wrote. cudarc sets no launch attributes, so these go through
//! `cuLaunchKernelEx` with the handle [`Kernels::handle`](super::kernels::Kernels::handle)
//! gives. The cluster scans go through it too, for their cluster size.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};

use cudarc::driver::{DevicePtr, LaunchConfig, sys};

use super::Gpu;

/// Whether dependents launch as such; off, every kernel waits for the one before it.
/// `NN_NO_PDL=1` turns it off.
static ENABLED: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| !std::env::var("NN_NO_PDL").is_ok_and(|v| v != "0"));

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

impl Gpu {
    /// Zero the first `n` chunk tickets on the stream, before the producer that
    /// raises them. Returns their device address.
    pub fn reset_chunk_tickets(&self, n: usize) -> u64 {
        assert!(n <= CHUNK_TICKETS, "pdl: {n} chunk tickets past {CHUNK_TICKETS}");
        let addr = self.chunk_tickets.device_ptr(&self.stream).0;
        // SAFETY: `addr` is the live tickets allocation, at least `n` u32 long.
        let r = unsafe { sys::cuMemsetD32Async(addr, 0, n, self.stream.cu_stream()) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "pdl: zeroing tickets: {r:?}");
        addr
    }

    /// Launch `f` on the stream, with `dependent` as a programmatic dependent of the
    /// kernel before it, else in plain stream order; with `cluster` above 1 in
    /// clusters of that many blocks.
    ///
    /// # Safety
    /// `args` must match `f`'s parameters in number and type, as for any raw launch,
    /// and a dependent `f` must wait on its producer's tickets before reading what it
    /// writes.
    pub unsafe fn launch_pdl(
        &self,
        f: sys::CUfunction,
        cfg: LaunchConfig,
        args: &mut RawArgs,
        dependent: bool,
        cluster: u32,
        what: &str,
    ) {
        let mut ptrs: Vec<*mut c_void> =
            args.0.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        let mut attrs = Vec::with_capacity(2);
        if dependent && *ENABLED {
            // SAFETY: a zeroed attribute is a valid value of the plain-data union.
            let mut attr: sys::CUlaunchAttribute = unsafe { std::mem::zeroed() };
            attr.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            attr.value.programmaticStreamSerializationAllowed = 1;
            attrs.push(attr);
        }
        if cluster > 1 {
            attrs.push(Self::cluster_attr(cluster));
        }
        let lc = sys::CUlaunchConfig {
            gridDimX: cfg.grid_dim.0,
            gridDimY: cfg.grid_dim.1,
            gridDimZ: cfg.grid_dim.2,
            blockDimX: cfg.block_dim.0,
            blockDimY: cfg.block_dim.1,
            blockDimZ: cfg.block_dim.2,
            sharedMemBytes: cfg.shared_mem_bytes,
            hStream: self.stream.cu_stream(),
            attrs: attrs.as_mut_ptr(),
            numAttrs: attrs.len() as u32,
        };
        // SAFETY: the caller's contract; `ptrs` and `attrs` outlive the call.
        let r = unsafe { sys::cuLaunchKernelEx(&lc, f, ptrs.as_mut_ptr(), std::ptr::null_mut()) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "pdl: launching {what}: {r:?}");
    }

    /// Clusters of `cluster` blocks of `cfg` that can run on the device at once.
    /// Cached by kernel and launch shape.
    pub fn max_active_clusters(&self, f: sys::CUfunction, cfg: LaunchConfig, cluster: u32) -> usize {
        static CACHE: LazyLock<Mutex<HashMap<(usize, u32, u32, u32), usize>>> =
            LazyLock::new(Default::default);
        let key = (f as usize, cluster, cfg.block_dim.0, cfg.shared_mem_bytes);
        if let Some(&n) = CACHE.lock().unwrap().get(&key) {
            return n;
        }
        let mut attr = Self::cluster_attr(cluster);
        let lc = sys::CUlaunchConfig {
            gridDimX: cfg.grid_dim.0,
            gridDimY: 1,
            gridDimZ: 1,
            blockDimX: cfg.block_dim.0,
            blockDimY: cfg.block_dim.1,
            blockDimZ: cfg.block_dim.2,
            sharedMemBytes: cfg.shared_mem_bytes,
            hStream: self.stream.cu_stream(),
            attrs: &mut attr,
            numAttrs: 1,
        };
        let mut n = 0;
        // SAFETY: `lc` and `attr` outlive the call, which only reads them.
        let r = unsafe { sys::cuOccupancyMaxActiveClusters(&mut n, f, &lc) };
        let n = if r == sys::CUresult::CUDA_SUCCESS { n.max(0) as usize } else { 0 };
        CACHE.lock().unwrap().insert(key, n);
        n
    }

    fn cluster_attr(cluster: u32) -> sys::CUlaunchAttribute {
        // SAFETY: a zeroed attribute is a valid value of the plain-data union.
        let mut attr: sys::CUlaunchAttribute = unsafe { std::mem::zeroed() };
        attr.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr.value.clusterDim.x = cluster;
        attr.value.clusterDim.y = 1;
        attr.value.clusterDim.z = 1;
        attr
    }
}
