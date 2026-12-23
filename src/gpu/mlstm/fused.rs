//! Fused chunkwise mLSTM (TFLA): geometry, shared-memory sizing and the saved cache.

use super::MlstmKernels;
use cudarc::driver::LaunchConfig;

use crate::gpu::ops::*;

use super::fused_state::MlstmState;
use crate::gpu::{GTensor, Gpu};

/// Depth of the dC-scan kernels' cp.async ring; `DCS_STAGES` in `mlstm_fused.cu`.
pub(crate) const DCS_STAGES: usize = 4;

/// Widest block a parallel kernel launches with.
pub const FUSED_THREADS_PAR: u32 = 512;

/// Threads per block for `mlstm_fw_gates`. A block owns one `(b, h)` and gives one
/// WARP to each chunk, so this caps how many chunks it works on at a time; the
/// serial scan that follows them runs on a single thread either way.
pub const GATES_THREADS: u32 = 256;

/// Threads per block for `mlstm_bw_dqn`, a warp per timestep.
pub const SCAN_THREADS: u32 = 256;

/// Longest chunk the fused kernels support.
pub const FUSED_MAX_L: usize = 32;

/// Head-dim slice width the two parallel kernels walk the `dqk` axis in.
pub const MLSTM_KT: usize = 32;

/// `dhv` slice width the two parallel kernels walk, the `dhv` twin of [`MLSTM_KT`]: an
/// output index in the forward but a contraction in the backward's phases 4 and 5,
/// so a multiple of the bf16 mma's K = 16. Must match `MLSTM_VT` in
/// `mlstm_fused.cu`.
pub const MLSTM_VT: usize = 32;

/// Widest head dim the fused kernels are efficient at.
pub const FUSED_MAX_HEAD: usize = 128;

/// What forward hands to backward. Everything here is `[BH, …]` head-major.
///
/// Not `D̄` or `D̄⊙S`: backward recomputes them in shared memory from `(Q, K, fc, ig, m)`.
pub struct MlstmFused {
    pub l: usize,
    pub nc: usize,
    pub ytil: SlabBuf, // [BH, T, dhv]  bf16 storage (reference: matHout at DTYPE)
    /// `[BH, NC+1, dhv, dqk]`: slot 0 the state entering the call, slot NC the one
    /// leaving it, the slots between each chunk's own contribution (the states
    /// themselves are in `cstb`). Scratch, bound around a forward and a rebuild —
    /// see [`bind_states`](Self::bind_states).
    pub(crate) cst: Option<GTensor<f32>>,
    /// Every chunk state as bf16, written by the scan: all the parallel kernels read.
    /// In the frame, or bound with `cst` for a cache that keeps only `c0`.
    pub(crate) cstb: Option<GTensor<u16>>,
    pub(crate) nst: GTensor<f32>,  // [BH, NC+1, dqk]
    pub(crate) mst: GTensor<f32>,  // [BH, NC+1]
    pub(crate) fcb: GTensor<f32>,  // [BH, NC, L]  chunk-local cumulative log-forget
    pub(crate) gvec: GTensor<f32>, // [BH, NC]     per-chunk state decay, for both scan directions
    pub(crate) msv: GTensor<f32>,  // [BH, T]      per-row stabilizer
    pub(crate) psiv: GTensor<f32>, // [BH, T]
    pub(crate) qnv: GTensor<f32>,  // [BH, T]
    /// `[BH, dhv, dqk]`: slot 0 of `cst`, the state entering the call, kept in place of
    /// `cstb` by a cache whose backward rebuilds the chunk states.
    pub(crate) c0: Option<GTensor<f32>>,
    /// One chunk and no state carried in or out, so every chunk state is zero or
    /// unread: no `cst`, `cstb`, `nst` or `c0`, and no scan in either direction.
    pub(crate) stateless: bool,
    /// The allocation the views above live in, when this cache owns one — see
    /// [`alloc`](Self::alloc). `None` for a cache carved from a block's frame.
    pub(crate) _own: Option<crate::gpu::GBuf<u8>>,
}

impl MlstmFused {
    /// Every tensor a fused forward over `st` saves, carved from `f` in one fixed order —
    /// the layout [`MlstmKernels::fused_fw_into`] writes and [`MlstmKernels::fused_bw`] reads.
    /// With `keep_states` the frame holds the bf16 chunk states, otherwise only `c0`
    /// and the backward rebuilds them; either way the caller binds `cst` to scratch
    /// around each forward (and rebuild). With `uncarried`, a call that fits one
    /// chunk is [stateless](Self::stateless) and keeps neither.
    pub fn carve(
        gpu: &Gpu,
        f: &mut crate::gpu::Frame,
        st: MlstmShape,
        l: usize,
        keep_states: bool,
        uncarried: bool,
    ) -> Self {
        let (bh, t, dqk, dhv) = (st.bh(), st.t, st.dqk, st.dhv);
        let l = l.min(t);
        let nc = t.div_ceil(l);
        let stateless = uncarried && nc == 1;
        MlstmFused {
            l,
            nc,
            ytil: f.slab(gpu, &[st.batch * t, st.heads * dhv], gpu.kernels.slab_bf16),
            cst: None,
            cstb: (keep_states && !stateless).then(|| f.bf16(gpu, &[bh, nc + 1, dhv, dqk])),
            nst: if stateless {
                f.f32(gpu, &[1])
            } else {
                f.f32(gpu, &[bh, nc + 1, dqk])
            },
            mst: f.f32(gpu, &[bh, nc + 1]),
            fcb: f.f32(gpu, &[bh, nc, l]),
            gvec: f.f32(gpu, &[bh, nc]),
            msv: f.f32(gpu, &[bh, t]),
            psiv: f.f32(gpu, &[bh, t]),
            qnv: f.f32(gpu, &[bh, t]),
            c0: (!keep_states && !stateless).then(|| f.f32(gpu, &[bh, dhv, dqk])),
            stateless,
            _own: None,
        }
    }

    /// See [`stateless`](Self#structfield.stateless).
    pub fn stateless(&self) -> bool {
        self.stateless
    }

    /// [`carve`](Self::carve) into an allocation of its own, for a caller with no frame.
    pub fn alloc(gpu: &Gpu, st: MlstmShape, l: usize) -> Self {
        let states = |f: &mut crate::gpu::Frame, out: &MlstmFused| {
            let d = out.cstb().dims();
            f.f32(gpu, &[d[0], d[1], d[2], d[3]])
        };
        let mut m = crate::gpu::Frame::measure();
        let probe = Self::carve(gpu, &mut m, st, l, true, false);
        states(&mut m, &probe);
        // SAFETY: the forward writes every region before the backward reads it.
        let own = unsafe { crate::gpu::GBuf::alloc(gpu, m.bytes().max(1)) };
        let mut f = crate::gpu::Frame::over(gpu, &own);
        let mut out = Self::carve(gpu, &mut f, st, l, true, false);
        out.cst = Some(states(&mut f, &out));
        out._own = Some(own);
        out
    }

    /// The state leaving the last chunk — index `NC` of each array, which the kernel
    /// publishes as the final state. Feed to the next chunk's `carry_in`.
    pub fn final_state(&self, gpu: &Gpu, bh: usize, dhv: usize, dqk: usize) -> MlstmState {
        let mut out = None;
        self.final_state_into(gpu, bh, dhv, dqk, &mut out);
        out.expect("just written")
    }

    /// [`final_state`](Self::final_state) into `into`, reusing its buffers when they
    /// already have the size — the carried state is the same size chunk after chunk.
    pub fn final_state_into(
        &self,
        gpu: &Gpu,
        bh: usize,
        dhv: usize,
        dqk: usize,
        into: &mut Option<MlstmState>,
    ) {
        let slots = self.nc + 1;
        // Slot NC of each bh — one launch, not a `bh`-long loop of tiny copies.
        let prev = into.take();
        let (c, n, m) = match prev {
            Some(MlstmState { c, n, m }) => (Some(c), Some(n), Some(m)),
            None => (None, None, None),
        };
        let fresh = |t: Option<GTensor<f32>>, len: usize| match t {
            Some(mut t) if t.capacity() >= len => {
                t.shrink_to(&[len]);
                t
            }
            _ => GTensor::uninit(gpu, &[len]),
        };
        let (mut c, mut n, mut m) = (fresh(c, bh * dhv * dqk), fresh(n, bh * dqk), fresh(m, bh));
        gpu.mlstm().state_slot_copy_n(
            &mut [
                (self.cst(), &mut c, dhv * dqk),
                (&self.nst, &mut n, dqk),
                (&self.mst, &mut m, 1),
            ],
            bh,
            slots,
            self.nc,
            true,
        );
        *into = Some(MlstmState { c, n, m });
    }

    /// Device bytes this fused cache holds. Diagnostic.
    pub fn retained_bytes(&self) -> usize {
        let f32s: usize = [
            &self.nst, &self.mst, &self.fcb, &self.gvec, &self.msv, &self.psiv, &self.qnv,
        ]
        .into_iter()
        .chain(&self.cst)
        .chain(&self.c0)
        .map(|t| t.capacity() * 4)
        .sum();
        f32s + self.cstb.as_ref().map_or(0, |t| t.capacity() * 2) + self.ytil.retained_bytes()
    }

    /// `f32` elements of scratch [`bind_states`](Self::bind_states) needs: `cst`, and
    /// behind it the bf16 states when the frame does not hold them.
    pub fn states_len(&self) -> usize {
        let n = self.states_dims().iter().product();
        if self.rebuilds() {
            crate::gpu::TempCache::with_bf16_mirror(n)
        } else {
            n
        }
    }

    /// Whether the frame keeps only `c0`, so the backward rebuilds the chunk states.
    pub fn rebuilds(&self) -> bool {
        self.c0.is_some()
    }

    fn states_dims(&self) -> [usize; 4] {
        match (&self.c0, &self.cstb) {
            (Some(c0), _) => {
                let d = c0.dims();
                [d[0], self.nc + 1, d[1], d[2]]
            }
            (None, Some(b)) => {
                let d = b.dims();
                [d[0], d[1], d[2], d[3]]
            }
            (None, None) => unreachable!("fused mLSTM cache without states"),
        }
    }

    /// Point `cst` (and, for a cache that rebuilds them, the bf16 states) at
    /// `scratch`, at least [`states_len`](Self::states_len) elements. Unbind before
    /// `scratch` goes back.
    pub fn bind_states(&mut self, gpu: &Gpu, scratch: &GTensor<f32>) {
        let dims = self.states_dims();
        self.cst = Some(GTensor::view(gpu, &scratch.buf, 0, &dims));
        if self.rebuilds() {
            let at = crate::gpu::TempCache::bf16_mirror_at(dims.iter().product());
            self.cstb = Some(GTensor::view_at(
                gpu,
                gpu.mlstm().dev_addr(scratch) + at as u64 * 4,
                &dims,
            ));
        }
    }

    pub fn unbind_states(&mut self) {
        self.cst = None;
        if self.rebuilds() {
            self.cstb = None;
        }
    }

    pub(crate) fn cst(&self) -> &GTensor<f32> {
        self.cst
            .as_ref()
            .expect("fused mLSTM: chunk states not bound")
    }

    pub(crate) fn cstb(&self) -> &GTensor<u16> {
        self.cstb
            .as_ref()
            .expect("fused mLSTM: chunk states not bound")
    }
}

/// The logical shape of one fused mLSTM call.
#[derive(Clone, Copy)]
pub struct MlstmShape {
    pub batch: usize,
    pub heads: usize,
    pub t: usize,
    pub dqk: usize,
    pub dhv: usize,
}

impl MlstmShape {
    /// `B*H` — the outer dimension every fused kernel's grid is keyed on.
    pub fn bh(&self) -> usize {
        self.batch * self.heads
    }
}

impl MlstmKernels<'_> {
    /// Warps per `mlstm_fw_dC_scan` / `mlstm_bw_dC_scan` block and how many blocks split
    /// the dqk axis: one 16x8 state tile per warp, 4 to 16 warps. Below 4 the register
    /// prefetch needs more slots per thread than the kernels hold.
    pub(crate) fn dc_scan_blocking(dqk: usize) -> (usize, usize) {
        let tiles = Self::mma_pad(dqk, 8) / 8;
        let w = tiles.div_ceil(tiles.div_ceil(16)).max(4);
        (w, tiles.div_ceil(w))
    }

    /// `mlstm_fw_dC_scan` or `mlstm_bw_dC_scan` (`name`) and its launch shape.
    pub(crate) fn dc_scan_kernel(
        &self,
        name: &'static str,
        st: MlstmShape,
        l: usize,
    ) -> (cudarc::driver::CudaFunction, LaunchConfig) {
        let (w, nqb) = Self::dc_scan_blocking(st.dqk);
        let kind = if name == "mlstm_fw_dC_scan" {
            "fw_dC_scan"
        } else {
            "bw_dC_scan"
        };
        let (f, smem) = self.fused_kernel_spec(
            name,
            // Every chunk's decay `g` sits in front of the layout.
            Self::fused_smem(kind, l, st.dqk, st.dhv) + st.t.div_ceil(l).next_multiple_of(4),
            crate::gpu::kernels::MlstmSpec {
                l,
                dqk: st.dqk,
                dhv: st.dhv,
                h: st.heads,
                threads: (w * 32) as u32,
                kt: 0,
                vt: 0,
            },
        );
        let grid = (
            (Self::mma_pad(st.dhv, 16) / 16 * nqb) as u32,
            (st.batch * st.heads) as u32,
            1,
        );
        (f, Self::fused_cfg(grid, (w * 32) as u32, smem))
    }

    /// Output tiles one FORWARD parallel block covers — the larger of the `[L, L]`
    /// decay block and the `[L, dhv-slice]` output, since one width serves both loops.
    pub(crate) fn fw_parallel_warps(l: usize, dhv: usize) -> usize {
        let lp = Self::mma_pad(l, 16);
        let vt = Self::mma_pad(MLSTM_VT.min(Self::mma_pad(dhv, 8)), 8);
        (lp / 16) * (lp / 8).max(vt / 8)
    }

    /// Warps one BACKWARD parallel block wants: a thread per element of an `[L, slice]`
    /// tile, except for a single 16-row tile (a char-level word), whose blocks are so
    /// small that more of them per SM beats more threads in each.
    pub(crate) fn bw_parallel_warps(l: usize, dqk: usize, dhv: usize) -> usize {
        let lp = Self::mma_pad(l, 16);
        let kt = Self::mma_pad(MLSTM_KT.min(Self::mma_pad(dqk, 16)), 16);
        let vt = Self::mma_pad(MLSTM_VT.min(Self::mma_pad(dhv, 16)), 16);
        if lp == 16 {
            return 4;
        }
        (lp * kt.max(vt)).div_ceil(32)
    }

    /// Threads per block for a parallel kernel, from the warps one block can keep busy.
    pub(crate) fn parallel_threads(warps: usize) -> u32 {
        const MIN_WARPS: usize = 4;
        let max_warps = FUSED_THREADS_PAR as usize / 32;
        (warps.clamp(MIN_WARPS, max_warps) * 32) as u32
    }

    /// Shared-memory floats each kernel needs, given the blocking. Kept next to the
    /// kernels' `extern __shared__` layouts — the two must agree exactly.
    pub(crate) fn fused_smem(kind: &str, l: usize, dqk: usize, dhv: usize) -> usize {
        match kind {
            "fw_dC_scan" | "bw_dC_scan" => {
                // The cp.async layout, the larger of the two the kernels use: the row
                // scalars and converted V (or d_num) tile, then DCS_STAGES stages.
                let lp = Self::mma_pad(l, 16);
                let lkb = Self::bf16_ld(Self::dc_scan_blocking(dqk).0 * 8);
                let stage = if kind == "fw_dC_scan" {
                    lp + (lp * 24 + lp * lkb) / 2
                } else {
                    4 + 4 * lp + lp * 20 + lp * lkb / 2
                };
                lp + lp * Self::bf16_ld(16) / 2 + DCS_STAGES * stage
            }
            "fw_parallel" => {
                let (lp, kp, vp) = (
                    Self::mma_pad(l, 16),
                    Self::mma_pad(dqk, 16),
                    Self::mma_pad(dhv, 8),
                );
                let kt = Self::mma_pad(MLSTM_KT.min(kp), 16);
                let vt = Self::mma_pad(MLSTM_VT.min(vp), 8);
                let (ls, la) = (lp + 1, vt + 1);
                let (lq, lv, ld) = (Self::bf16_ld(kt), Self::bf16_ld(vt), Self::bf16_ld(lp));
                // fp32: the decay matrix, the per-row scalars and the output tile.
                let f32s = lp * ls + kt + 6 * lp + lp * la;
                // bf16: every mma operand, at half a float per element.
                let bf16s = 2 * lp * lq + lp * lv + vt * lq + lp * ld;
                f32s + bf16s.div_ceil(2)
            }
            "bw_parallel" => {
                let (lp, kp, vp) = (
                    Self::mma_pad(l, 16),
                    Self::mma_pad(dqk, 16),
                    Self::mma_pad(dhv, 16),
                );
                let kt = Self::mma_pad(MLSTM_KT.min(kp), 16);
                let vt = Self::mma_pad(MLSTM_VT.min(vp), 16);
                let (ls, lv, lk) = (lp + 1, vt + 1, kt + 1);
                let (lqb, lvb, ldb) = (Self::bf16_ld(kt), Self::bf16_ld(vt), Self::bf16_ld(lp));
                // Phase 5 reuses the three fp32 tiles' space for all of V and d_num.
                let lvf = Self::bf16_ld(vp.div_ceil(vt) * vt);
                let front = (2 * lp * ls + lp * lv).max(lp * lvf);
                let f32s = front + lp * lk + 2 * kt + 10 * lp;
                // bf16: every mma operand, at half a float per element.
                let bf16s = 2 * lp * lqb + 2 * lp * lvb + 2 * vt * lqb + lp * ldb;
                f32s + bf16s.div_ceil(2)
            }
            _ => unreachable!(),
        }
    }

    /// Round `n` up to a multiple of `to` (a power of two): the mma tile padding.
    pub(crate) fn mma_pad(n: usize, to: usize) -> usize {
        n.div_ceil(to) * to
    }

    /// Row stride of a bf16 shared tile, in elements. Must match `BF16_LD` in
    /// `mlstm_fused.cu` — the host sizes the dynamic shared memory the kernel indexes.
    pub(crate) fn bf16_ld(w: usize) -> usize {
        Self::mma_pad(w, 16) + 8
    }

    /// Whether `(name, spec)` has not yet been opted into `bytes` of dynamic shared memory,
    /// recording it if so. The attribute stays on the function, so one call per size is
    /// enough; every further call is a driver round trip per launch.
    pub(crate) fn smem_opt_in_new(
        &self,
        name: &str,
        spec: crate::gpu::kernels::MlstmSpec,
        bytes: u32,
    ) -> bool {
        use std::cell::RefCell;
        use std::collections::HashSet;
        thread_local! {
            static DONE: RefCell<HashSet<(usize, String, crate::gpu::kernels::MlstmSpec, u32)>> =
                RefCell::new(HashSet::new());
        }
        DONE.with(|d| {
            let mut d = d.borrow_mut();
            let ctx = std::sync::Arc::as_ptr(&self.gpu.context) as usize;
            if d.iter()
                .any(|(c, n, s, b)| *c == ctx && n == name && *s == spec && *b == bytes)
            {
                return false;
            }
            d.insert((ctx, name.to_string(), spec, bytes));
            true
        })
    }

    /// A fused kernel built with the shape baked in as compile-time constants — the
    /// reference's `tl.constexpr` shape parameters.
    pub(crate) fn fused_kernel_spec(
        &self,
        name: &'static str,
        smem_floats: usize,
        spec: crate::gpu::kernels::MlstmSpec,
    ) -> (cudarc::driver::CudaFunction, u32) {
        let bytes = (smem_floats * std::mem::size_of::<f32>()) as u32;
        let f = self
            .gpu
            .kernels
            .mlstm_specialized(&self.gpu.context, name, spec);
        if bytes > 48 * 1024 && self.smem_opt_in_new(name, spec, bytes) {
            f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            )
            .unwrap_or_else(|e| panic!("{name}: cannot opt into {bytes} B of shared memory: {e:?}"));
        }
        (f, bytes)
    }

    pub(crate) fn fused_cfg(grid: (u32, u32, u32), threads: u32, smem: u32) -> LaunchConfig {
        LaunchConfig {
            grid_dim: grid,
            block_dim: (threads, 1, 1),
            shared_mem_bytes: smem,
        }
    }

    /// Whether the fused kernels can run this shape. There is no other path, so a
    /// shape outside this is a bug.
    pub fn fused_supported(l: usize, dqk: usize, dhv: usize) -> bool {
        (1..=FUSED_MAX_L).contains(&l) && dqk >= 1 && dhv >= 1
    }

    /// Peak per-block shared memory (bytes) any fused kernel needs at this blocking.
    pub fn fused_smem_bytes(l: usize, dqk: usize, dhv: usize) -> usize {
        ["fw_dC_scan", "fw_parallel", "bw_dC_scan", "bw_parallel"]
            .iter()
            .map(|k| Self::fused_smem(k, l, dqk, dhv) * std::mem::size_of::<f32>())
            .max()
            .unwrap()
    }

    /// The forward and backward parallel kernels' shared memory, separately. Both are
    /// flat in the head dims once tiled, so a width that regresses points at exactly one
    /// of them. Diagnostic; the gate uses [`Self::fused_smem_bytes`].
    pub fn fused_smem_parts(l: usize, dqk: usize, dhv: usize) -> (usize, usize) {
        let f = |k: &str| Self::fused_smem(k, l, dqk, dhv) * std::mem::size_of::<f32>();
        (f("fw_parallel"), f("bw_parallel"))
    }
}
