//! Time-fused sLSTM: the whole T-loop in one cooperative launch, and its geometry.

use super::SlstmKernels;
use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::ops::{push_slab, push_slab_ref};

use super::step::SlstmSlabs;
use crate::gpu::GTensor;

/// Threads the fused forward asks for a block. The gate reduction dominates and
/// scales with warps, so wide wins. A ceiling: [`Self::fused_fwd_threads_for`] narrows it
/// to what the register file can place.
pub(crate) const FUSED_FWD_THREADS: usize = 768;

/// Hardware ceiling on a block, and on the static `__shared__` a kernel may declare.
pub(crate) const MAX_BLOCK_THREADS: usize = 1024;

pub(crate) const MAX_STATIC_SHARED: usize = 48 * 1024;

/// Rows the fused forward's staged `Wh` slice is padded to. Its lanes read eight
/// bf16 per shared access, so a warp covers 256 rows per pass and the tail is
/// zero-filled rather than branched around.
pub(crate) const FUSED_ROW_PAD: usize = 256;

/// Ceiling, in 32-bit registers (two bf16 to a register), on the `Wh` row a
/// fused-backward warp spreads over its lanes.
pub(crate) const BWD_WH_REGS: usize = 64;

impl SlstmKernels<'_> {
    /// Padded row count of the fused forward's staged `Wh` slice and `h` mirror.
    pub fn fused_hp(h: usize) -> usize {
        h.div_ceil(FUSED_ROW_PAD) * FUSED_ROW_PAD
    }

    /// Launch geometry for [`Self::fused_time`]: `(blocks, threads, units_per_block,
    /// staged_rows, shared_bytes)`, or `None` when the shape does not fit the kernel's
    /// contract.
    pub fn fused_time_geometry(
        &self,
        h: usize,
        b: usize,
    ) -> Option<(usize, usize, usize, usize, usize)> {
        let hp = Self::fused_hp(h);
        let threads = FUSED_FWD_THREADS;
        // Leave a little headroom under the opt-in cap for the driver's own use.
        let smem_cap = self.gpu.max_shared_optin.saturating_sub(1024);
        let blocks = self.gpu.sm_count.min(h).max(1);
        let units_per_block = h.div_ceil(blocks);
        // Recompute: rounding the slice up may need fewer blocks than requested.
        let blocks = h.div_ceil(units_per_block);
        let threads = threads.max(b * units_per_block).next_multiple_of(32);
        if threads > MAX_BLOCK_THREADS {
            return None;
        }
        let gate_scratch = b * 4 * 4 * units_per_block;
        let per_row = units_per_block * 4 * 2;
        let staged_rows = (smem_cap.saturating_sub(gate_scratch) / per_row).min(hp) / FUSED_ROW_PAD
            * FUSED_ROW_PAD;
        if staged_rows == 0 {
            return None; // not even one pass of the slice fits
        }
        let shared_bytes = staged_rows * per_row + gate_scratch;
        if shared_bytes > smem_cap || blocks > self.gpu.sm_count {
            return None;
        }
        Some((blocks, threads, units_per_block, staged_rows, shared_bytes))
    }

    /// Elements of the fused forward's global `Wh` tail scratch, as fp32 (two bf16 to a
    /// float). Zero when the whole slice is staged in shared memory.
    pub fn fused_tail_len(h: usize, staged_rows: usize) -> usize {
        4 * h * (Self::fused_hp(h) - staged_rows) / 2
    }

    /// The fused forward's block width, narrowed until one block fits an SM.
    pub fn fused_fwd_threads_for(
        &self,
        f: &cudarc::driver::CudaFunction,
        threads: usize,
        min_threads: usize,
        blocks: usize,
        shared: usize,
    ) -> Option<usize> {
        let regs = f
            .get_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS)
            .ok()
            .filter(|&r| r > 0)? as usize;
        let by_regs = self.gpu.regs_per_sm / regs / 32 * 32;
        let mut w = threads.min(by_regs);
        while w >= min_threads.max(32) {
            if self.coop_grid_fits(f, blocks, w, shared) {
                return Some(w);
            }
            w -= 32;
        }
        None
    }

    /// Whether the driver will schedule `blocks` of this kernel as a cooperative grid.
    pub(crate) fn coop_grid_fits(
        &self,
        f: &cudarc::driver::CudaFunction,
        blocks: usize,
        threads: usize,
        shared: usize,
    ) -> bool {
        match f.occupancy_max_active_blocks_per_multiprocessor(threads as u32, shared, None) {
            Ok(per_sm) => blocks <= per_sm as usize * self.gpu.sm_count,
            Err(e) => {
                eprintln!("slstm fused: occupancy query failed: {e:?}");
                false
            }
        }
    }

    /// Launch geometry for [`Self::fused_time_bwd`]: `(blocks, threads, units_per_block)`,
    /// or `None` when the shape does not fit the kernel's contract.
    pub fn fused_time_bwd_geometry(&self, h: usize, b: usize) -> Option<(usize, usize, usize)> {
        let blocks = self.gpu.sm_count.clamp(1, h);
        let units = h.div_ceil(blocks);
        // Rounding the slice up may need fewer blocks than requested.
        let blocks = h.div_ceil(units);
        let lane_cap = (MAX_BLOCK_THREADS / (32 * units).max(1)).max(1);
        let warps_per_unit = b.clamp(1, b.min(lane_cap).max(1));
        let threads = 32 * units * warps_per_unit;
        if threads > MAX_BLOCK_THREADS || b * units > threads || blocks > self.gpu.sm_count {
            return None;
        }
        if (4 * h).div_ceil(32) > 2 * BWD_WH_REGS {
            return None;
        }
        // `dh_sh`, the kernel's only shared array.
        if b * units * 4 > MAX_STATIC_SHARED {
            return None;
        }
        Some((blocks, threads, units))
    }

    /// The whole backward T-loop as **one cooperative launch**: see
    /// `Self::fused_time_bwd` in `cuda/slstm_coop.cu`. Writes the gate deltas into `g`
    /// exactly as the per-step path does. Returns `false` (having launched nothing)
    #[allow(clippy::too_many_arguments)]
    pub fn fused_time_bwd(
        &self,
        wh: &GTensor<f32>,
        dy: &GTensor<f32>,
        g: &mut GTensor<f32>,
        dh_recur: &mut GTensor<f32>,
        dc_recur: &mut GTensor<f32>,
        dn_recur: &mut GTensor<f32>,
        slabs: &SlstmSlabs,
        t: usize,
        reset: u64,
    ) -> bool {
        if !self.gpu.kernels.has_coop {
            return false;
        }
        let (b, h) = (dc_recur.rows(), dc_recur.cols());
        let Some((blocks, threads, units)) = self.fused_time_bwd_geometry(h, b) else {
            return false;
        };
        let Some(f) = self.gpu.kernels.specialized(
            &self.gpu.context,
            "slstm_fused_time_bwd",
            &[
                ("SLSTM_H", h),
                ("SLSTM_B", b),
                ("SLSTM_NJ", units),
                ("SLSTM_TH", threads),
            ],
        ) else {
            return false;
        };
        if !self.coop_grid_fits(&f, blocks, threads, 0) {
            return false;
        }
        let cfg = LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (threads as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let t_i = t as i32;
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&wh.buf)
            .arg(&dy.buf)
            .arg(&mut g.buf)
            .arg(&mut dh_recur.buf)
            .arg(&mut dc_recur.buf)
            .arg(&mut dn_recur.buf);
        push_slab_ref!(lb, slabs.ot);
        push_slab_ref!(lb, slabs.c);
        push_slab_ref!(lb, slabs.n);
        push_slab_ref!(lb, slabs.c_entry);
        push_slab_ref!(lb, slabs.n_entry);
        push_slab_ref!(lb, slabs.zt);
        push_slab_ref!(lb, slabs.i_prime);
        push_slab_ref!(lb, slabs.f_prime);
        lb.arg(&t_i).arg(&reset);
        // SAFETY: the geometry above guarantees a co-resident grid.
        match unsafe { lb.launch_cooperative(cfg) } {
            Ok(_) => true,
            Err(e) => {
                eprintln!("slstm_fused_time_bwd: cooperative launch failed: {e:?}");
                false
            }
        }
    }

    /// The whole forward T-loop as **one cooperative launch**: see `Self::fused_time`
    /// in `kernels.rs`. `g` must already hold the input half `x·Wx` for every
    /// timestep; the kernel adds the recurrent half in place. Returns `false` (having
    /// launched nothing) when it cannot run.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_time(
        &self,
        wh: &GTensor<f32>,
        g: &mut GTensor<f32>,
        bcat: &GTensor<f32>,
        c_state: &mut GTensor<f32>,
        n_state: &mut GTensor<f32>,
        m_state: &mut GTensor<f32>,
        h_state: &mut GTensor<f32>,
        slabs: &mut SlstmSlabs,
        out: &mut GTensor<f32>,
        t: usize,
        carry: bool,
        reset: u64,
        cache: &crate::gpu::temp::TempCache,
    ) -> bool {
        if !self.gpu.kernels.has_coop {
            return false;
        }
        let (b, h) = (c_state.rows(), c_state.cols());
        let Some((blocks, threads, units_per_block, staged_rows, shared_bytes)) =
            self.fused_time_geometry(h, b)
        else {
            return false;
        };
        let Some(f) = self.gpu.kernels.specialized(
            &self.gpu.context,
            "slstm_fused_time",
            &[("SLSTM_H", h), ("SLSTM_B", b), ("SLSTM_RS", staged_rows)],
        ) else {
            return false;
        };
        if let Err(e) = f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            shared_bytes as i32,
        ) {
            eprintln!("slstm_fused_time: shared-memory opt-in failed: {e:?}");
            return false;
        }
        // After the opt-in, which is what decides how many blocks an SM can hold.
        let Some(threads) =
            self.fused_fwd_threads_for(&f, threads, b * units_per_block, blocks, shared_bytes)
        else {
            return false;
        };
        let cfg = LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (threads as u32, 1, 1),
            shared_mem_bytes: shared_bytes as u32,
        };
        let (t_i, upb_i, carry_i) = (t as i32, units_per_block as i32, i32::from(carry));
        {
            let mut hmir = cache.get_zeroed::<f32>(self.gpu, &[b, Self::fused_hp(h)]);
            let hmir = &mut *hmir;
            {
                let mut wtail = cache
                    .get_zeroed::<f32>(self.gpu, &[Self::fused_tail_len(h, staged_rows).max(1)]);
                let wtail = &mut *wtail;
                let mut lb = self.gpu.stream.launch_builder(&f);
                lb.arg(&wh.buf).arg(&mut g.buf).arg(&bcat.buf);
                push_slab!(lb, slabs.h_prev);
                lb.arg(&mut c_state.buf)
                    .arg(&mut n_state.buf)
                    .arg(&mut m_state.buf)
                    .arg(&mut h_state.buf)
                    .arg(&mut hmir.buf)
                    .arg(&mut wtail.buf);
                push_slab!(lb, slabs.c_entry);
                push_slab!(lb, slabs.n_entry);
                push_slab!(lb, slabs.zt);
                push_slab!(lb, slabs.ot);
                push_slab!(lb, slabs.i_prime);
                push_slab!(lb, slabs.f_prime);
                push_slab!(lb, slabs.c);
                push_slab!(lb, slabs.n);
                lb.arg(&mut out.buf)
                    .arg(&t_i)
                    .arg(&upb_i)
                    .arg(&carry_i)
                    .arg(&reset);
                // SAFETY: the geometry above guarantees the grid is co-resident (a cooperative
                // launch deadlocks otherwise) and that every block's shared slice fits.
                match unsafe { lb.launch_cooperative(cfg) } {
                    Ok(_) => true,
                    Err(e) => {
                        eprintln!("slstm_fused_time: cooperative launch failed: {e:?}");
                        false
                    }
                }
            }
        }
    }
}
