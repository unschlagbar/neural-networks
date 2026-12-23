//! The default stream-ordered memory pool every async allocation draws from.

use cudarc::driver::{result, sys};

use super::Gpu;

/// Device 0's default async memory pool.
pub struct MemPool(sys::CUmemoryPool);

impl MemPool {
    pub fn device0() -> Result<Self, String> {
        let dev = result::device::get(0).map_err(|e| format!("device query failed: {e:?}"))?;
        // SAFETY: `dev` is a valid device handle from the driver.
        let pool = unsafe { result::device::get_default_mem_pool(dev) }
            .map_err(|e| format!("default mem pool query failed: {e:?}"))?;
        Ok(Self(pool))
    }

    /// Memory currently **allocated** from the pool, in MB.
    pub fn used_mb(&self) -> Option<f64> {
        let mut v: u64 = 0;
        // SAFETY: the attribute is a `u64`, written into `v`.
        unsafe {
            result::mem_pool::get_attribute(
                self.0,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                &mut v as *mut u64 as *mut std::ffi::c_void,
            )
            .ok()?;
        }
        Some(v as f64 / (1024.0 * 1024.0))
    }

    /// The pool's default release threshold is 0: every synchronize hands its free
    /// blocks back to the driver, and the next window maps them again. After this
    /// only [`Gpu::trim_pool`] releases memory.
    pub(super) fn keep_cached(&self) -> Result<(), String> {
        let mut keep = u64::MAX;
        // SAFETY: the attribute is a `u64`, read from `keep`.
        unsafe {
            result::mem_pool::set_attribute(
                self.0,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                &mut keep as *mut u64 as *mut std::ffi::c_void,
            )
        }
        .map_err(|e| format!("setting pool release threshold failed: {e:?}"))
    }

    /// Hand every cached-but-unused block back to the driver.
    fn trim(&self) {
        // SAFETY: `self.0` is the live default pool.
        let _ = unsafe { result::mem_pool::trim_to(self.0, 0) };
    }
}

impl Gpu {
    /// Device memory currently allocated from the async pool, in MB.
    pub fn pool_used_mb(&self) -> Option<f64> {
        MemPool::device0().ok()?.used_mb()
    }

    /// Hand every cached-but-unused block in the async pool back to the driver,
    /// once the stream has finished with them.
    pub fn trim_pool(&self) {
        self.stream.synchronize().expect("sync before trim");
        if let Ok(pool) = MemPool::device0() {
            pool.trim();
        }
    }
}
