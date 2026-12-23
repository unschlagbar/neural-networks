//! Batch-parallel time-fused sLSTM (mma over the batch), and its geometry.

use super::SlstmKernels;
use std::cell::RefCell;

use std::collections::HashMap;

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::ops::{push_slab, push_slab_ref};

use super::fused::MAX_BLOCK_THREADS;
use super::step::SlstmSlabs;
use crate::gpu::GTensor;

thread_local! {
    /// Resolved batched geometry per `(kernel, H, B)`. Choosing one costs an NVRTC
    /// lookup and a driver occupancy query per `rpt` candidate, and the encoder asks the
    /// same twenty questions every window — so the answer is remembered, including a
    /// remembered `None`.
    static BATCHED_GEOM: RefCell<(Option<usize>, HashMap<(bool, usize, usize), Option<SbGeom>>)> =
        RefCell::new((None, HashMap::new()));
}

/// Hidden units one `Self::batched_fwd` block owns: sets the block width
/// (`threads = 16 * nj`) and the column blocks `cb = H / nj`, each of which re-reads
/// the whole `h` / `dg` row. 8 always loses; 64 spills the backward's `Wh` fragments.
pub(crate) const SB_NJ_CANDIDATES: [usize; 2] = [16, 32];

/// Ceiling, in 32-bit registers, on the `Wh` B-fragments a batched thread holds.
pub(crate) const SB_MAX_WH_REGS: usize = 64;

/// Widest `cb * B` — column blocks times batch rows — the batched path takes.
pub(crate) const SB_MAX_REREAD_ROWS: usize = 1536;

/// Rows-per-thread candidates for [`SlstmKernels::batched_geometry`], smallest first.
pub(crate) const SB_RPT_CANDIDATES: [usize; 4] = [1, 2, 4, 8];

/// Resolved launch geometry for [`SlstmKernels::batched_fwd`]: the grid is `(cb, blocks_y)`
/// and one launch covers `blocks_y * 16 * rpt` batch rows.
#[derive(Clone, Copy, Debug)]
pub struct SbGeom {
    pub nj: usize,
    pub rpt: usize,
    pub cb: usize,
    pub blocks_y: usize,
    pub threads: usize,
    pub shared: usize,
    /// Rows (forward) or reduction columns (backward) of the `Wh` slice one staging
    /// pass holds. A specialization constant, so it belongs with the rest of them.
    pub stage: usize,
}

impl SbGeom {
    /// Batch rows one cooperative launch covers.
    pub fn rows_per_launch(&self) -> usize {
        self.blocks_y * 16 * self.rpt
    }
}

impl SlstmKernels<'_> {
    /// Memoize `resolve` per `(bwd, h, b)` on this thread and stream.
    pub(crate) fn cached_geom(
        &self,
        bwd: bool,
        h: usize,
        b: usize,
        resolve: impl FnOnce() -> Option<SbGeom>,
    ) -> Option<SbGeom> {
        BATCHED_GEOM.with(|s| {
            let mut s = s.borrow_mut();
            let tag = std::sync::Arc::as_ptr(&self.gpu.stream) as usize;
            if s.0 != Some(tag) {
                s.1.clear();
                s.0 = Some(tag);
            }
            *s.1.entry((bwd, h, b)).or_insert_with(resolve)
        })
    }

    /// Units per block for a `[B, H]` sweep: the NARROWEST whose grid stays inside
    /// `max_blocks`, else the widest.
    pub(crate) fn sb_nj_for(h: usize, b: usize, max_blocks: usize) -> usize {
        // `rpt` is 1 for every shape this path takes, so a block owns 16 rows.
        let rows = b.div_ceil(16);
        let last = SB_NJ_CANDIDATES[SB_NJ_CANDIDATES.len() - 1];
        SB_NJ_CANDIDATES
            .into_iter()
            .find(|&nj| h.is_multiple_of(nj) && h / nj * rows <= max_blocks)
            .unwrap_or(last)
    }

    /// Blocks the forward may put on the device before a narrower block stops paying, and
    /// the same for the backward — see [`Self::sb_nj_for`] for the measurements behind the two.
    pub(crate) fn sb_fwd_max_blocks(&self) -> usize {
        2 * self.gpu.sm_count
    }

    pub(crate) fn sb_bwd_max_blocks(&self) -> usize {
        3 * self.gpu.sm_count / 2
    }

    /// Whether the batched path is worth taking at this shape — see
    /// [`SB_MAX_REREAD_ROWS`]. Correctness never depends on it: both kernels compute the
    /// same thing at any batch the geometry accepts, and `SLstm::force_batched` overrides
    /// this so a benchmark or a test can measure the losing arm.
    pub fn batched_pays(&self, h: usize, b: usize) -> bool {
        let nj = Self::sb_nj_for(h, b, self.sb_bwd_max_blocks());
        nj > 0 && h / nj.max(1) * b <= SB_MAX_REREAD_ROWS
    }

    /// Launch geometry for [`Self::batched_fwd`], or `None` when the shape does not fit.
    pub fn batched_geometry(&self, h: usize, b: usize) -> Option<SbGeom> {
        self.cached_geom(false, h, b, || self.resolve_fwd_geometry(h, b))
    }

    pub(crate) fn resolve_fwd_geometry(&self, h: usize, b: usize) -> Option<SbGeom> {
        if !h.is_multiple_of(32) || b == 0 || 2 * h / 16 > SB_MAX_WH_REGS {
            return None;
        }
        let nj = Self::sb_nj_for(h, b, self.sb_fwd_max_blocks());
        if nj < 2 || !nj.is_multiple_of(2) || !h.is_multiple_of(nj) || 16 * nj > MAX_BLOCK_THREADS {
            return None;
        }
        let (cb, threads) = (h / nj, 16 * nj);
        let smem_cap = self.gpu.max_shared_optin.saturating_sub(1024);
        let ld = h.next_multiple_of(16) + 8; // BF16_LD, in elements; a multiple of 8
        for rpt in SB_RPT_CANDIDATES {
            let br = 16 * rpt;
            // What is live for the whole T-loop: the gate scratch and the `h` tile.
            let live = 16 * 4 * nj * 4 + br * ld * 2;
            let wsr = Self::stage_rows(h, 4 * nj * 2, live);
            let shared = live.max(wsr * 4 * nj * 2);
            if shared > smem_cap {
                break;
            }
            let Some(f) = self.batched_fwd_kernel(h, nj, rpt, wsr, shared) else {
                break;
            };
            let per_sm = f
                .occupancy_max_active_blocks_per_multiprocessor(threads as u32, shared, None)
                .ok()? as usize;
            let max_blocks = per_sm * self.gpu.sm_count;
            if max_blocks < cb {
                break; // not even one row block would be co-resident
            }
            let blocks_y = (max_blocks / cb).min(b.div_ceil(br));
            let geom = SbGeom {
                nj,
                rpt,
                cb,
                blocks_y,
                threads,
                shared,
                stage: wsr,
            };
            return Some(geom);
        }
        None
    }

    /// Rows (or columns) of the `Wh` slice one staging pass holds: the largest halving of
    /// `total` whose `stride` bytes fit `budget`, never below one MMA k-tile. `total` is a
    /// multiple of 32, so every halving down to 16 divides it and the passes tile it
    /// exactly.
    pub(crate) fn stage_rows(total: usize, stride: usize, budget: usize) -> usize {
        let mut n = total;
        while n > 16 && n * stride > budget {
            n /= 2;
        }
        n
    }

    pub(crate) fn batched_fwd_kernel(
        &self,
        h: usize,
        nj: usize,
        rpt: usize,
        wsr: usize,
        shared: usize,
    ) -> Option<cudarc::driver::CudaFunction> {
        let f = self.gpu.kernels.specialized(
            &self.gpu.context,
            "slstm_batched_fwd",
            &[
                ("SLSTM_MMA", 1),
                ("SLSTM_H", h),
                ("SB_NJ", nj),
                ("SB_RPT", rpt),
                ("SB_WSR", wsr),
            ],
        )?;
        // Without this the launch fails for any tile above the default 48 KB.
        if let Err(e) = f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            shared as i32,
        ) {
            eprintln!("slstm_batched_fwd: shared-memory opt-in failed: {e:?}");
            return None;
        }
        Some(f)
    }

    /// The whole forward T-loop as **one cooperative launch per row chunk**, with the
    /// recurrent product on the bf16 MMA unit: see `Self::batched_fwd` in
    /// `cuda/slstm_batched.cu`. The batch-parallel twin of [`Self::fused_time`], for the
    /// encoder and decoder: wide batch, a handful of timesteps.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_fwd(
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
        cache: &crate::gpu::temp::TempCache,
    ) -> bool {
        if !self.gpu.kernels.has_coop {
            return false;
        }
        let (b, h) = (c_state.rows(), c_state.cols());
        let Some(geom) = self.batched_geometry(h, b) else {
            return false;
        };
        let SbGeom {
            nj,
            rpt,
            cb,
            blocks_y,
            threads,
            shared,
            stage,
        } = geom;
        let Some(f) = self.batched_fwd_kernel(h, nj, rpt, stage, shared) else {
            return false;
        };
        let rows_per_launch = geom.rows_per_launch();
        let (t_i, b_i, carry_i) = (t as i32, b as i32, i32::from(carry));
        {
            let mut hmir = cache.get::<f32>(self.gpu, &[b * h]);
            let hmir = &mut *hmir;
            let mut row0 = 0usize;
            while row0 < b {
                let by = (b - row0).div_ceil(16 * rpt).min(blocks_y);
                let cfg = LaunchConfig {
                    grid_dim: (cb as u32, by as u32, 1),
                    block_dim: (threads as u32, 1, 1),
                    shared_mem_bytes: shared as u32,
                };
                let row0_i = row0 as i32;
                let mut lb = self.gpu.stream.launch_builder(&f);
                lb.arg(&wh.buf).arg(&mut g.buf).arg(&bcat.buf);
                push_slab!(lb, slabs.h_prev);
                lb.arg(&mut c_state.buf)
                    .arg(&mut n_state.buf)
                    .arg(&mut m_state.buf)
                    .arg(&mut h_state.buf)
                    .arg(&mut hmir.buf);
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
                    .arg(&b_i)
                    .arg(&row0_i)
                    .arg(&carry_i);
                // SAFETY: `Self::coop_grid_fits` above confirmed the driver will place this grid,
                // and the geometry keeps every block's shared slice inside the opt-in.
                if let Err(e) = unsafe { lb.launch_cooperative(cfg) } {
                    eprintln!("slstm_batched_fwd: cooperative launch failed: {e:?}");
                    return false;
                }
                row0 += rows_per_launch;
            }
            true
        }
    }

    /// Launch geometry for [`Self::batched_bwd`], or `None` when the shape does not fit.
    pub fn batched_bwd_geometry(&self, h: usize, b: usize) -> Option<SbGeom> {
        self.cached_geom(true, h, b, || self.resolve_bwd_geometry(h, b))
    }

    pub(crate) fn resolve_bwd_geometry(&self, h: usize, b: usize) -> Option<SbGeom> {
        if !h.is_multiple_of(32) || b == 0 || 2 * h / 16 > SB_MAX_WH_REGS {
            return None;
        }
        let nj = Self::sb_nj_for(h, b, self.sb_bwd_max_blocks());
        if !nj.is_multiple_of(8) || !h.is_multiple_of(nj) || 16 * nj > MAX_BLOCK_THREADS {
            return None;
        }
        let (cb, threads) = (h / nj, 16 * nj);
        let wk = (nj / 2) / (nj / 8);
        let smem_cap = self.gpu.max_shared_optin.saturating_sub(1024);
        for rpt in SB_RPT_CANDIDATES {
            let (br, kc) = (16 * rpt, 4 * h / rpt);
            if kc % (16 * wk) != 0 {
                continue; // a warp's share of a chunk is not a whole number of k-tiles
            }
            let live = br * (kc + 8) * 2 + wk * br * nj * 4 + br * nj * 4;
            let wsc = Self::stage_rows(4 * h, nj * 2, live);
            let shared = live.max(nj * wsc * 2);
            if shared > smem_cap {
                break;
            }
            let Some(f) = self.batched_bwd_kernel(h, nj, rpt, wsc, shared) else {
                break;
            };
            let per_sm = f
                .occupancy_max_active_blocks_per_multiprocessor(threads as u32, shared, None)
                .ok()? as usize;
            let max_blocks = per_sm * self.gpu.sm_count;
            if max_blocks < cb {
                break;
            }
            let geom = SbGeom {
                nj,
                rpt,
                cb,
                blocks_y: (max_blocks / cb).min(b.div_ceil(br)),
                threads,
                shared,
                stage: wsc,
            };
            return Some(geom);
        }
        None
    }

    pub(crate) fn batched_bwd_kernel(
        &self,
        h: usize,
        nj: usize,
        rpt: usize,
        wsc: usize,
        shared: usize,
    ) -> Option<cudarc::driver::CudaFunction> {
        let f = self.gpu.kernels.specialized(
            &self.gpu.context,
            "slstm_batched_bwd",
            &[
                ("SLSTM_MMA", 1),
                ("SLSTM_H", h),
                ("SB_NJ", nj),
                ("SB_RPT", rpt),
                ("SB_WSC", wsc),
            ],
        )?;
        if let Err(e) = f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            shared as i32,
        ) {
            eprintln!("slstm_batched_bwd: shared-memory opt-in failed: {e:?}");
            return None;
        }
        Some(f)
    }

    /// The whole reverse T-loop as **one cooperative launch per row chunk**: see
    /// `Self::batched_bwd` in `cuda/slstm_batched.cu`. Writes the gate deltas into `g`
    /// (the post-loop `dWx`/`dWh`/`db` GEMMs read them there) and carries the BPTT
    /// channels in registers. Returns `false` (having launched nothing) when it cannot run.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_bwd(
        &self,
        wh: &GTensor<f32>,
        dy: &GTensor<f32>,
        g: &mut GTensor<f32>,
        dh_recur: &mut GTensor<f32>,
        dc_recur: &mut GTensor<f32>,
        dn_recur: &mut GTensor<f32>,
        slabs: &SlstmSlabs,
        t: usize,
        cache: &crate::gpu::temp::TempCache,
    ) -> bool {
        if !self.gpu.kernels.has_coop {
            return false;
        }
        let (b, h) = (dc_recur.rows(), dc_recur.cols());
        let Some(geom) = self.batched_bwd_geometry(h, b) else {
            return false;
        };
        let SbGeom {
            nj,
            rpt,
            cb,
            blocks_y,
            threads,
            shared,
            stage,
        } = geom;
        let Some(f) = self.batched_bwd_kernel(h, nj, rpt, stage, shared) else {
            return false;
        };
        let rows_per_launch = geom.rows_per_launch();
        let (t_i, b_i) = (t as i32, b as i32);
        {
            let mut dgmir = cache.get::<f32>(self.gpu, &[b * 4 * h]);
            let dgmir = &mut *dgmir;
            let mut row0 = 0usize;
            while row0 < b {
                let by = (b - row0).div_ceil(16 * rpt).min(blocks_y);
                let cfg = LaunchConfig {
                    grid_dim: (cb as u32, by as u32, 1),
                    block_dim: (threads as u32, 1, 1),
                    shared_mem_bytes: shared as u32,
                };
                let row0_i = row0 as i32;
                let mut lb = self.gpu.stream.launch_builder(&f);
                lb.arg(&wh.buf)
                    .arg(&dy.buf)
                    .arg(&mut g.buf)
                    .arg(&mut dh_recur.buf)
                    .arg(&mut dc_recur.buf)
                    .arg(&mut dn_recur.buf)
                    .arg(&mut dgmir.buf);
                push_slab_ref!(lb, slabs.ot);
                push_slab_ref!(lb, slabs.c);
                push_slab_ref!(lb, slabs.n);
                push_slab_ref!(lb, slabs.c_entry);
                push_slab_ref!(lb, slabs.n_entry);
                push_slab_ref!(lb, slabs.zt);
                push_slab_ref!(lb, slabs.i_prime);
                push_slab_ref!(lb, slabs.f_prime);
                lb.arg(&t_i).arg(&b_i).arg(&row0_i);
                // SAFETY: the geometry confirmed the driver will place this grid, and every
                // block's shared slice is inside the opt-in.
                if let Err(e) = unsafe { lb.launch_cooperative(cfg) } {
                    eprintln!("slstm_batched_bwd: cooperative launch failed: {e:?}");
                    return false;
                }
                row0 += rows_per_launch;
            }
            true
        }
    }
}
