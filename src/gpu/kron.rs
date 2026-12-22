//! Device-resident KronLSTM cell (NX-AI, arXiv 2610.26834): a per-head matrix
//! memory written by the gated Kronecker delta rule, with no normalizer and no
//! stabilizer. See `cuda/kron.cu` for the recurrence.
//!
//! Projections, after the reference layer (`fla/layers/kronlstm.py`): `q ‖ k ‖ v ‖ o`
//! in one GEMM (`o` gates the output), the erase and write gates `β ‖ c` per head, and
//! the per-key decay through a rank-`dh` pair, `g = -exp(a_log) · softplus(f2(f1(x)))`
//! with the reference's `dt_bias` as `f2`'s bias. The readout goes through a head-wise
//! RMSNorm and `σ(o)`, then `lin_out`. The reference's short convolution is left out,
//! as in this crate's mLSTM.
//!
//! Training runs chunkwise (see `cuda/kron.cu`): within a [`KRON_CHUNK`]-step chunk
//! everything is a triangular solve and products of chunk matrices, and only the
//! hand-over of the state between chunks is sequential. The forward keeps the state
//! entering every chunk, the backward rebuilds the rest.

use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

use super::arena::{self, ParamKind, ParamSlot, TrainingCache};
use super::block::{CarriedState, Cell, Resets, dev_addr};
use super::offload::{Frame, ResidentFrames};
use super::ops::{self, SlabBuf};
use super::pdl;
use super::temp::Temp;
use super::{GTensor, Gpu, linear::Linear, rms_norm::RmsNorm};
use crate::cpu::optim::AdamCfg;
use crate::tensor::Tensor;

/// Steps per chunk of the chunkwise kernels; a sequence's only serial work is the
/// hand-over between its chunks.
pub const KRON_CHUNK: usize = 64;
/// Widest head the kernels take: the scan holds a `dh x dh` state and a chunk of
/// keys in shared memory.
pub const KRON_MAX_DH: usize = 128;
/// The log decay marking a document's first row (`KRON_RESET` in `kron.cu` is the
/// test): the kernels cut the chunk into segments there.
const DOC_RESET_LOGDECAY: f32 = -1e30;
/// Output gate bias at init, `σ(3) ≈ 0.95` (`OUT_GATE_BIAS_INIT` in the reference).
const OUT_GATE_BIAS: f32 = 3.0;
const THREADS: u32 = 256;

/// Lets a kernel take more than the default 48 KB of dynamic shared memory.
fn opt_in(gpu: &Gpu, f: &CudaFunction, bytes: usize, name: &str) {
    assert!(
        bytes <= gpu.max_shared_optin,
        "{name}: needs {bytes} B of shared memory, the device allows {}",
        gpu.max_shared_optin
    );
    if bytes > 48 * 1024 {
        f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes as i32,
        )
        .unwrap_or_else(|e| panic!("{name}: shared-memory opt-in of {bytes} B failed: {e:?}"));
    }
}

/// The widest shared split for `f`, so a kernel sized for two blocks to an SM gets
/// them whatever split the driver would pick.
fn max_carveout(f: &CudaFunction, name: &str) {
    f.set_attribute(
        cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
        100,
    )
    .unwrap_or_else(|e| panic!("{name}: shared-memory carveout failed: {e:?}"));
}

/// One warp per `(row, head)`, eight to a block.
fn warp_cfg(groups: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (groups.div_ceil(8).max(1) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn addr_or_null(gpu: &Gpu, t: Option<&GTensor<f32>>) -> u64 {
    t.map_or(0, |t| dev_addr(gpu, t))
}

/// Shape of one call: `B` sequences of `T` steps, `H` heads of width `dh`.
#[derive(Clone, Copy, Debug)]
pub struct KronShape {
    pub batch: usize,
    pub t: usize,
    pub heads: usize,
    pub dh: usize,
}

impl KronShape {
    pub fn rows(&self) -> usize {
        self.batch * self.t
    }
    pub fn bh(&self) -> usize {
        self.batch * self.heads
    }
    pub fn d(&self) -> usize {
        self.heads * self.dh
    }
    /// Floats of one `(batch, head)` state.
    pub fn state(&self) -> usize {
        self.dh * self.dh
    }
    pub fn chunks(&self) -> usize {
        self.t.div_ceil(KRON_CHUNK)
    }
    /// Length of a full chunk of this call.
    fn lc(&self) -> usize {
        KRON_CHUNK.min(self.t)
    }
    /// Saved chunk-entry states past the first: `[BH, nc - 1, dh, dh]`. Also the size
    /// of the backward's per-chunk state gradients.
    pub fn saved_states(&self) -> usize {
        (self.chunks() - 1) * self.bh() * self.state()
    }
    /// Floats of the packed unit q, k, v and cumulative decay, `[4, BH, T, dh]`.
    pub fn pack_len(&self) -> usize {
        4 * self.rows() * self.d()
    }
    /// Floats of the scans' decayed keys and queries, `[3, BH, T, dh]`.
    pub fn epk_len(&self) -> usize {
        3 * self.rows() * self.d()
    }
    /// Floats of the per-chunk inverses, `[BH, nc, Lc, Lc]`.
    pub fn tinv_len(&self) -> usize {
        self.bh() * self.chunks() * self.lc() * self.lc()
    }
    /// Floats of the forward's per-chunk pair matrices Aq, Ak, Vv,
    /// `[3, BH, nc, Lc, Lc]`; the backward's Vd is one more plane.
    pub fn mats_len(&self) -> usize {
        3 * self.tinv_len()
    }
    /// Floats of one per-step scalar, `[BH, T]`.
    pub fn steps(&self) -> usize {
        self.bh() * self.t
    }

    fn ints(&self) -> [i32; 5] {
        [
            self.batch as i32,
            self.t as i32,
            self.heads as i32,
            self.dh as i32,
            KRON_CHUNK as i32,
        ]
    }

    fn per_chunk(&self, smem: usize) -> LaunchConfig {
        self.per_chunk_split(1, smem)
    }

    /// `(BH, chunks, z)` blocks.
    fn per_chunk_split(&self, z: usize, smem: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (self.bh() as u32, self.chunks() as u32, z as u32),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: smem as u32,
        }
    }
}

/// Floats at the head of every chunk kernel's shared memory, for segment indices.
const SEG: usize = 64;
/// Dims to a block of `kron_bwd_post` (`KRON_SLAB`), and its threads.
const SLAB: usize = 16;
const POST_THREADS: u32 = 256;

/// The stride of a staged row of `dh` floats, as `kron_vs`.
fn staged_stride(dh: usize) -> usize {
    let v = dh.next_multiple_of(4);
    if v.is_multiple_of(8) { v + 4 } else { v }
}

/// `g` from the projections, and `invn` when given. See `kron_prep_fwd`.
pub fn prep_fwd(
    gpu: &Gpu,
    xh: &GTensor<f32>,
    fpre: &GTensor<f32>,
    a_log: &GTensor<f32>,
    invn: Option<&mut GTensor<f32>>,
    g: &mut GTensor<f32>,
    s: KronShape,
) {
    let (rows, h, dh) = (s.rows() as i32, s.heads as i32, s.dh as i32);
    let invn = invn.map_or(0, |t| dev_addr(gpu, t));
    let f = gpu.kernels.get("kron_prep_fwd");
    let mut lb = gpu.stream.launch_builder(&f);
    lb.arg(&xh.buf)
        .arg(&fpre.buf)
        .arg(&a_log.buf)
        .arg(&invn)
        .arg(&mut g.buf)
        .arg(&rows)
        .arg(&h)
        .arg(&dh);
    unsafe { lb.launch(warp_cfg(s.rows() * s.heads)) }.expect("kron_prep_fwd");
}

/// The packed unit q, k, v with the in-chunk cumulative decay into `pack`
/// ([`KronShape::pack_len`]), and the scans' decayed keys and queries into `epk`
/// ([`KronShape::epk_len`]) laid out for the forward or, with `bwd`, the backward
/// scan (`kron_pack` in `kron.cu`).
#[allow(clippy::too_many_arguments)]
fn pack(
    gpu: &Gpu,
    xh: &GTensor<f32>,
    invn: &GTensor<f32>,
    g: &GTensor<f32>,
    pack: &mut GTensor<f32>,
    epk: &mut GTensor<f32>,
    bwd: bool,
    s: KronShape,
) {
    assert!(s.dh <= KRON_MAX_DH, "KronLSTM: head width {} past {KRON_MAX_DH}", s.dh);
    assert!(pack.capacity() >= s.pack_len() && epk.capacity() >= s.epk_len());
    let [b, t, h, dh, ch] = s.ints();
    let f = gpu.kernels.get("kron_pack");
    let mut lb = gpu.stream.launch_builder(&f);
    let bwd = i32::from(bwd);
    lb.arg(&xh.buf).arg(&invn.buf).arg(&g.buf).arg(&mut pack.buf).arg(&mut epk.buf).arg(&bwd);
    lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
    unsafe { lb.launch(s.per_chunk(0)) }.expect("kron_pack");
}

/// What the forward builds before the recurrence: `pack`, the pair matrices
/// (`mats`, [`KronShape::mats_len`]) and every chunk's inverse (`tinv`,
/// [`KronShape::tinv_len`]); the last two are kept for the backward.
#[allow(clippy::too_many_arguments)]
pub fn chunk_prep(
    gpu: &Gpu,
    xh: &GTensor<f32>,
    invn: &GTensor<f32>,
    g: &GTensor<f32>,
    bc: &GTensor<f32>,
    pk: &mut GTensor<f32>,
    epk: &mut GTensor<f32>,
    mats: &mut GTensor<f32>,
    tinv: &mut GTensor<f32>,
    s: KronShape,
) {
    pack_mats(gpu, xh, invn, g, bc, pk, epk, false, mats, tinv, s);
}

/// `kron_pack_mats`: [`pack`] with every chunk's pair matrices into `mats` and inverse
/// into `tinv`.
#[allow(clippy::too_many_arguments)]
fn pack_mats(
    gpu: &Gpu,
    xh: &GTensor<f32>,
    invn: &GTensor<f32>,
    g: &GTensor<f32>,
    bc: &GTensor<f32>,
    pk: &mut GTensor<f32>,
    epk: &mut GTensor<f32>,
    bwd: bool,
    mats: &mut GTensor<f32>,
    tinv: &mut GTensor<f32>,
    s: KronShape,
) {
    assert!(s.dh <= KRON_MAX_DH, "KronLSTM: head width {} past {KRON_MAX_DH}", s.dh);
    assert!(pk.capacity() >= s.pack_len() && epk.capacity() >= s.epk_len());
    assert!(mats.capacity() >= s.mats_len() && tinv.capacity() >= s.tinv_len());
    let [b, t, h, dh, ch] = s.ints();
    // The staged planes (`[288, 12]` and `[64, 9, 4]`) and the chunk's G, which the
    // inverse's `[2, 64, 65]` and `[3, 16, 17]` reuse.
    let smem = (288 * 12 + 64 * 9 * 4 + 64 * s.dh).max(2 * 64 * 65 + 3 * 16 * 17) * 4;
    let f = gpu.kernels.get("kron_pack_mats");
    opt_in(gpu, &f, smem, "kron_pack_mats");
    max_carveout(&f, "kron_pack_mats");
    let mut lb = gpu.stream.launch_builder(&f);
    let bwd = i32::from(bwd);
    lb.arg(&xh.buf).arg(&invn.buf).arg(&g.buf).arg(&bc.buf).arg(&mut pk.buf).arg(&mut epk.buf).arg(&bwd);
    lb.arg(&mut mats.buf).arg(&mut tinv.buf);
    lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
    unsafe { lb.launch(s.per_chunk(smem)) }.expect("kron_pack_mats");
}

/// What the backward builds before the recurrence: `pack`, Vd (`vd`,
/// [`KronShape::tinv_len`]) and the readout's share of du (`dul`,
/// [`KronShape::steps`]), from the forward's `mats` or, given `rebuild` (where the
/// inverses go), building them again along with the pack.
#[allow(clippy::too_many_arguments)]
pub fn chunk_prep_bwd(
    gpu: &Gpu,
    xh: &GTensor<f32>,
    invn: &GTensor<f32>,
    g: &GTensor<f32>,
    bc: &GTensor<f32>,
    dytil: &GTensor<f32>,
    mats: &mut GTensor<f32>,
    rebuild: Option<&mut GTensor<f32>>,
    pk: &mut GTensor<f32>,
    epk: &mut GTensor<f32>,
    vd: &mut GTensor<f32>,
    dul: &mut GTensor<f32>,
    s: KronShape,
) {
    assert!(vd.capacity() >= s.tinv_len() && dul.capacity() >= s.steps());
    match rebuild {
        Some(tinv) => pack_mats(gpu, xh, invn, g, bc, pk, epk, true, mats, tinv, s),
        None => pack(gpu, xh, invn, g, pk, epk, true, s),
    }
    let [b, t, h, dh, ch] = s.ints();
    // The staged v and dout rows, `[64, 33]` each, and dul by warp, `[8, 64]`.
    let smem = (2 * 64 * 33 + 8 * 64) * 4;
    let f = gpu.kernels.get("kron_vd_dul");
    opt_in(gpu, &f, smem, "kron_vd_dul");
    let mut lb = gpu.stream.launch_builder(&f);
    lb.arg(&pk.buf).arg(&dytil.buf).arg(&mats.buf).arg(&mut vd.buf).arg(&mut dul.buf);
    lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
    unsafe { lb.launch(s.per_chunk(smem)) }.expect("kron_vd_dul");
}

/// Blocks a scan splits each head's state over where the device has clusters
/// (`KRON_CLUSTER` in `kron.cu`).
const CLUSTER: usize = 4;

/// A scan kernel and how it runs: the cluster variant `{name}_cl` when the device
/// has it, else one block per `(b, h)`. See `kron_scan_smem` for the shared memory.
/// With the cluster variant also its chunk tickets, zeroed: the kernel after it
/// runs beside it as a programmatic dependent (see [`pdl`]); else 0.
fn scan_launch(gpu: &Gpu, name: &str, s: KronShape, bwd: bool) -> (CudaFunction, LaunchConfig, u64) {
    let (dh, lc) = (s.dh, s.lc());
    // `kron_cluster_smem`: the owned rows, step vectors, exchange buffers, and the
    // staged chunk (v rows, dout rows, inverse, owned G/k/q rows, gate logits, dul,
    // reset flags).
    let rb = dh.div_ceil(CLUSTER);
    let vs = staged_stride(dh);
    let staged = lc * vs * if bwd { 2 } else { 1 } + lc * lc + lc * rb * if bwd { 3 } else { 2 };
    let cl_smem = (SEG + rb * dh + 4 * lc + staged + rb + 4 * lc) * 4;
    let cl = gpu
        .kernels
        .try_get(&format!("{name}_cl"))
        .filter(|_| cl_smem <= gpu.max_shared_optin);
    let (f, nb, smem) = match cl {
        Some(f) => (f, CLUSTER, cl_smem),
        None => (gpu.kernels.get(name), 1, (SEG + dh * dh + lc * dh + 2 * lc) * 4),
    };
    opt_in(gpu, &f, smem, name);
    let cfg = LaunchConfig {
        grid_dim: ((s.bh() * nb) as u32, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: smem as u32,
    };
    let tickets = if nb > 1 { pdl::reset_tickets(gpu, s.bh() * s.chunks()) } else { 0 };
    (f, cfg, tickets)
}

/// The recurrence after [`chunk_prep`]: `u` and `p` (`[BH, T]`, kept for the
/// backward), the chunk-entry `states` ([`KronShape::saved_states`], `None` when
/// that is 0), the readout `ytil`, and with `out` (γ, `xh`, `hc`) also [`out_fwd`]'s
/// `hc` from it. `s0` and `s_final` are `[BH, dh, dh]` when given.
#[allow(clippy::too_many_arguments)]
pub fn recur_fwd(
    gpu: &Gpu,
    pack: &GTensor<f32>,
    epk: &GTensor<f32>,
    mats: &GTensor<f32>,
    tinv: &GTensor<f32>,
    g: &GTensor<f32>,
    bc: &GTensor<f32>,
    s0: Option<&GTensor<f32>>,
    states: Option<&GTensor<f32>>,
    s_final: Option<&GTensor<f32>>,
    u: &mut GTensor<f32>,
    p: &mut GTensor<f32>,
    ytil: &mut GTensor<f32>,
    out: Option<(&GTensor<f32>, &GTensor<f32>, &mut GTensor<f32>)>,
    s: KronShape,
) {
    let [b, t, h, dh, ch] = s.ints();
    let sd = s.dh;
    let (s0, st, sf) = (
        addr_or_null(gpu, s0),
        addr_or_null(gpu, states),
        addr_or_null(gpu, s_final),
    );

    let (f, cfg, tickets) = scan_launch(gpu, "kron_scan_fwd", s, false);
    let mut lb = gpu.stream.launch_builder(&f);
    lb.arg(&pack.buf).arg(&epk.buf).arg(&g.buf).arg(&bc.buf).arg(&tinv.buf);
    lb.arg(&s0).arg(&st).arg(&sf).arg(&mut u.buf).arg(&mut p.buf);
    if tickets != 0 {
        lb.arg(&tickets);
    }
    lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
    unsafe { lb.launch(cfg) }.expect("kron_scan_fwd");

    // Segments, u, the `[64, 36]` slab of the left factor, `[32, dh]` of the right
    // and the o gate `[64, dh]`, dh rounded up to 4.
    let smem = (SEG + 64 + 64 * 36 + 96 * sd.next_multiple_of(4)) * 4;
    let f = gpu.kernels.get("kron_chunk_out");
    opt_in(gpu, &f, smem, "kron_chunk_out");
    let (gam, xh, hc) = match out {
        Some((gam, xh, hc)) => (dev_addr(gpu, gam), dev_addr(gpu, xh), dev_addr(gpu, hc)),
        None => (0, 0, 0),
    };
    let mut a = pdl::RawArgs::default();
    a.ptr(dev_addr(gpu, pack)).ptr(dev_addr(gpu, g)).ptr(dev_addr(gpu, mats)).ptr(s0).ptr(st);
    a.ptr(dev_addr(gpu, u)).ptr(xh).ptr(gam).ptr(dev_addr(gpu, ytil)).ptr(hc).ptr(tickets);
    a.i32(b).i32(t).i32(h).i32(dh).i32(ch).f32(super::rms_norm::EPS);
    let f = gpu.kernels.handle("kron_chunk_out").expect("kron_chunk_out handle");
    // SAFETY: the arguments are `kron_chunk_out`'s, which awaits the scan's tickets.
    unsafe { pdl::launch(gpu, f, s.per_chunk(smem), &mut a, tickets != 0, "kron_chunk_out") };
}

/// The backward scan of [`recur_fwd`], after [`chunk_prep_bwd`], which made `dul`:
/// the gradients wrt every chunk's final state into `dstates`
/// ([`KronShape::saved_states`], `None` when 0) and wrt the entering state into
/// `ds0`, and `dr` ([`KronShape::steps`]). `tinv` is the forward's. It is the last
/// reader of `epk` and `tinv`. `ds_in` and `ds0` must be distinct buffers.
#[allow(clippy::too_many_arguments)]
pub fn scan_bwd(
    gpu: &Gpu,
    pack: &GTensor<f32>,
    epk: &GTensor<f32>,
    tinv: &GTensor<f32>,
    g: &GTensor<f32>,
    bc: &GTensor<f32>,
    dul: &GTensor<f32>,
    dytil: &GTensor<f32>,
    ds_in: Option<&GTensor<f32>>,
    ds0: Option<&GTensor<f32>>,
    dstates: Option<&GTensor<f32>>,
    dr: &mut GTensor<f32>,
    s: KronShape,
) -> ScanTickets {
    let [b, t, h, dh, ch] = s.ints();
    let (dsi, ds0, dst) = (addr_or_null(gpu, ds_in), addr_or_null(gpu, ds0), addr_or_null(gpu, dstates));
    assert!(dsi == 0 || dsi != ds0, "kron backward: ds_in and ds0 share a buffer");
    let (f, cfg, tickets) = scan_launch(gpu, "kron_scan_bwd", s, true);
    let mut lb = gpu.stream.launch_builder(&f);
    lb.arg(&pack.buf).arg(&epk.buf).arg(&g.buf).arg(&bc.buf).arg(&dul.buf).arg(&tinv.buf).arg(&dytil.buf);
    lb.arg(&dsi).arg(&ds0).arg(&dst).arg(&mut dr.buf);
    if tickets != 0 {
        lb.arg(&tickets);
    }
    lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
    unsafe { lb.launch(cfg) }.expect("kron_scan_bwd");
    ScanTickets(tickets)
}

/// What [`scan_bwd`] hands [`post_bwd`], which must come straight after it: the
/// chunk tickets it raises, or 0 when it runs without them. Until `post_bwd` is
/// done the scan may still be reading its inputs.
#[must_use]
pub struct ScanTickets(u64);

/// The rest of the backward of [`recur_fwd`] and of [`prep_fwd`], after [`scan_bwd`]:
/// `dxh`'s q/k/v columns wrt the raw projections (the o columns are left alone), `dg`
/// wrt `fpre`, `dbc` wrt the β and c logits and each row's share of the `a_log`
/// gradient into `da [rows, H]`. `mats` is the forward's, `vd`,
/// `pack` and `epk` from [`chunk_prep_bwd`].
#[allow(clippy::too_many_arguments)]
pub fn post_bwd(
    gpu: &Gpu,
    pack: &GTensor<f32>,
    epk: &GTensor<f32>,
    mats: &GTensor<f32>,
    vd: &GTensor<f32>,
    g: &GTensor<f32>,
    bc: &GTensor<f32>,
    s0: Option<&GTensor<f32>>,
    states: Option<&GTensor<f32>>,
    u: &GTensor<f32>,
    p: &GTensor<f32>,
    dr: &GTensor<f32>,
    dytil: &GTensor<f32>,
    ds_in: Option<&GTensor<f32>>,
    dstates: Option<&GTensor<f32>>,
    invn: &GTensor<f32>,
    a_log: &GTensor<f32>,
    dxh: &mut GTensor<f32>,
    dg: &mut GTensor<f32>,
    dbc: &mut GTensor<f32>,
    da: &mut GTensor<f32>,
    after: ScanTickets,
    s: KronShape,
) {
    let [b, t, h, dh, ch] = s.ints();
    let lc = s.lc();
    let tickets = after.0;
    let (s0, st, dsi, dst) =
        (addr_or_null(gpu, s0), addr_or_null(gpu, states), addr_or_null(gpu, ds_in), addr_or_null(gpu, dstates));
    let slab = lc * SLAB;
    // The slab's seven planes (`KRON_PS` wide, the state products' tiles over them),
    // xs `[4, 16]` and dGs, the triangles, su, sdp, dot, the per-step norm and a_log
    // sums.
    let planes = 7 * 64 * 24;
    let floats = SEG + planes + 64 + slab + 2 * lc * (lc + 1) + 2 * lc + KRON_MAX_DH + 7 * 64;
    let smem = floats * 4;
    let f = gpu.kernels.get("kron_bwd_post");
    opt_in(gpu, &f, smem, "kron_bwd_post");
    let mut a = pdl::RawArgs::default();
    for buf in [pack, epk, g, bc, mats, vd] {
        a.ptr(dev_addr(gpu, buf));
    }
    a.ptr(s0).ptr(st).ptr(dsi).ptr(dst);
    for buf in [u, p, dr, dytil, invn, a_log, &*dxh, &*dg, &*dbc, &*da] {
        a.ptr(dev_addr(gpu, buf));
    }
    a.ptr(tickets).i32(b).i32(t).i32(h).i32(dh).i32(ch);
    let mut cfg = s.per_chunk(smem);
    cfg.block_dim = (POST_THREADS, 1, 1);
    let f = gpu.kernels.handle("kron_bwd_post").expect("kron_bwd_post handle");
    // SAFETY: the arguments are `kron_bwd_post`'s, which awaits the scan's tickets.
    unsafe { pdl::launch(gpu, f, cfg, &mut a, tickets != 0, "kron_bwd_post") };
}

/// `hc = σ(o) ⊙ headnorm(ytil)`.
pub fn out_fwd(
    gpu: &Gpu,
    ytil: &GTensor<f32>,
    gamma: &GTensor<f32>,
    xh: &GTensor<f32>,
    hc: &mut GTensor<f32>,
    s: KronShape,
) {
    let (rows, h, dh, eps) = (s.rows() as i32, s.heads as i32, s.dh as i32, super::rms_norm::EPS);
    let f = gpu.kernels.get("kron_out_fwd");
    let mut lb = gpu.stream.launch_builder(&f);
    lb.arg(&ytil.buf)
        .arg(&gamma.buf)
        .arg(&xh.buf)
        .arg(&mut hc.buf)
        .arg(&rows)
        .arg(&h)
        .arg(&dh)
        .arg(&eps);
    unsafe { lb.launch(warp_cfg(s.rows() * s.heads)) }.expect("kron_out_fwd");
}

/// Backward of [`out_fwd`]: `dytil`, the o columns of `dxh`, and each row's `dγ`.
#[allow(clippy::too_many_arguments)]
pub fn out_bwd(
    gpu: &Gpu,
    ytil: &GTensor<f32>,
    gamma: &GTensor<f32>,
    xh: &GTensor<f32>,
    dhc: &GTensor<f32>,
    dytil: &mut GTensor<f32>,
    dxh: &mut GTensor<f32>,
    dgamma: &mut GTensor<f32>,
    s: KronShape,
) {
    let (rows, h, dh, eps) = (s.rows() as i32, s.heads as i32, s.dh as i32, super::rms_norm::EPS);
    let f = gpu.kernels.get("kron_out_bwd");
    let mut lb = gpu.stream.launch_builder(&f);
    lb.arg(&ytil.buf)
        .arg(&gamma.buf)
        .arg(&xh.buf)
        .arg(&dhc.buf)
        .arg(&mut dytil.buf)
        .arg(&mut dxh.buf)
        .arg(&mut dgamma.buf)
        .arg(&rows)
        .arg(&h)
        .arg(&dh)
        .arg(&eps);
    unsafe { lb.launch(warp_cfg(s.rows() * s.heads)) }.expect("kron_out_bwd");
}

/// What a forward saves for its backward, carved from a frame — see [`KronLstm::carve`].
/// The `Option`s are `None` when the cell recomputes them (see
/// [`KronLstm::set_recompute`]).
pub struct KronSaved {
    /// `q ‖ k ‖ v ‖ o`, `[rows, 4d]`.
    xh: Option<GTensor<f32>>,
    /// `β ‖ c` logits, `[rows, 2H]`.
    bc: GTensor<f32>,
    /// `f1`'s output, `[rows, dh]`.
    flow: GTensor<f32>,
    /// `f2`'s output, the softplus argument, `[rows, d]`.
    fpre: Option<GTensor<f32>>,
    /// Inverse norms of q, k, v, `[rows, 3H]`.
    invn: GTensor<f32>,
    /// The recurrence's readout before the head norm, `[rows, d]`.
    ytil: GTensor<f32>,
    /// Each step's write coefficient and its read of the chunk's entering state,
    /// `[BH, T]`.
    u: GTensor<f32>,
    p: GTensor<f32>,
    /// Chunk-entry states past the first.
    states: Option<GTensor<f32>>,
    /// The state the call started from, when it continues a previous one.
    s_entry: Option<GTensor<f32>>,
    /// The pair matrices Aq, Ak, Vv and the inverses of every chunk.
    mats: Option<GTensor<f32>>,
    tinv: Option<GTensor<f32>>,
}

/// Pool temporaries for what a frame left out, held while a forward or backward
/// reads them.
struct KronScratch<'c> {
    xh: Option<Temp<'c, f32>>,
    mats: Option<Temp<'c, f32>>,
    tinv: Option<Temp<'c, f32>>,
}

/// The frame's tensor, else its scratch stand-in.
fn saved_or<'a>(saved: &'a mut Option<GTensor<f32>>, scratch: Option<&'a mut GTensor<f32>>) -> &'a mut GTensor<f32> {
    match saved {
        Some(s) => s,
        None => scratch.expect("a tensor left out of the frame needs scratch"),
    }
}

pub struct KronLstm {
    pub input_size: usize,
    pub d: usize,
    pub heads: usize,
    pub dh: usize,
    pub(super) lin_qkvo: Linear,
    pub(super) lin_bc: Linear,
    pub(super) lin_f1: Linear,
    pub(super) lin_f2: Linear,
    pub(super) lin_out: Linear,
    /// Head-wise norm scale; only its `γ` is used, the kernels do the norm.
    pub(super) headnorm: RmsNorm,
    /// Per-head decay rate, `log a`, `[H]`.
    pub a_log: GTensor<f32>,
    da_log: GTensor<f32>,
    m_a: GTensor<f32>,
    v_a: GTensor<f32>,
    /// Frames of a cell used on its own.
    frames: ResidentFrames,
    carry: bool,
    /// The state the previous call ended with, `[BH, dh, dh]`.
    carry_state: Option<GTensor<f32>>,
    state_spare: Option<GTensor<f32>>,
    /// Gradients wrt a call's entering state, `[BH, dh, dh]` each: `dstate[dcur]`
    /// holds the one from the call to the right when `dlive`, the other is written.
    /// Both stay allocated, so a captured backward keeps its addresses.
    dstate: [Option<GTensor<f32>>; 2],
    dcur: usize,
    dlive: bool,
    resets: Vec<usize>,
    reset_mask: u64,
    /// Leave `xh`, `fpre`, the pair matrices and the inverses out of the frame and
    /// rebuild them in backward from the cell's input and the saved gate
    /// projections: a GEMM and two chunk kernels for the frame's largest tensors. The
    /// chunk states and `ytil` stay, as rebuilding them takes the whole recurrence.
    /// On for an offloaded block, whose forward is PCIe-bound.
    recompute: bool,
}

/// Uniform in `[lo, hi)`.
fn uniform(n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rand::random_range(lo..hi)).collect()
}

impl KronLstm {
    /// A freshly initialized cell, after `reset_gate_parameters` in the reference:
    /// `a ~ U(0, 16)`, `dt_bias = softplus⁻¹(dt)` with `dt` log-uniform in
    /// `[1e-3, 1e-1]`, and an output gate starting open (zero weight, bias 3).
    /// `out_scale` multiplies `lin_out`'s init (the backbone's depth scaling).
    pub fn new_rand(gpu: &Gpu, input_size: usize, d: usize, heads: usize, out_scale: f32) -> Self {
        assert!(d.is_multiple_of(heads), "KronLSTM: width {d} not divisible by {heads} heads");
        let dh = d / heads;
        assert!(dh <= KRON_MAX_DH, "KronLSTM: head width {dh} past {KRON_MAX_DH}");

        // q, k, v Xavier each; the o columns start at zero.
        let mut wqkvo = Tensor::zeros(&[input_size, 4 * d]);
        for p in 0..3 {
            let w = Tensor::xavier(input_size, d);
            for r in 0..input_size {
                wqkvo.data[r * 4 * d + p * d..r * 4 * d + (p + 1) * d]
                    .copy_from_slice(&w.data[r * d..(r + 1) * d]);
            }
        }
        let mut bqkvo = Tensor::zeros(&[4 * d]);
        bqkvo.data[3 * d..].iter_mut().for_each(|b| *b = OUT_GATE_BIAS);

        let dt_bias: Vec<f32> = uniform(d, 0.0, 1.0)
            .into_iter()
            .map(|u| {
                let (lo, hi) = (1e-3f32.ln(), 1e-1f32.ln());
                let dt = (u * (hi - lo) + lo).exp().max(1e-4);
                dt + (-(-dt).exp_m1()).ln()
            })
            .collect();
        let a_log: Vec<f32> = uniform(heads, 0.0, 16.0)
            .into_iter()
            .map(|a| a.max(1e-4).ln())
            .collect();
        let mut w_out = Tensor::xavier(d, d);
        w_out.data.iter_mut().for_each(|w| *w *= out_scale);

        Self {
            input_size,
            d,
            heads,
            dh,
            lin_qkvo: Linear::from_parts(gpu, &wqkvo, &bqkvo),
            lin_bc: Linear::from_parts(gpu, &Tensor::xavier(input_size, 2 * heads), &Tensor::zeros(&[2 * heads])),
            lin_f1: Linear::from_parts(gpu, &Tensor::xavier(input_size, dh), &Tensor::zeros(&[dh])),
            lin_f2: Linear::from_parts(gpu, &Tensor::xavier(dh, d), &Tensor::new(&[d], dt_bias)),
            lin_out: Linear::from_parts(gpu, &w_out, &Tensor::zeros(&[d])),
            headnorm: RmsNorm::from_parts_grouped(gpu, &Tensor::new(&[d], vec![1.0; d]), dh),
            a_log: GTensor::from_host(gpu, &Tensor::new(&[heads], a_log)),
            da_log: GTensor::zeros(gpu, &[heads]),
            m_a: arena::unbacked(gpu),
            v_a: arena::unbacked(gpu),
            frames: ResidentFrames::default(),
            carry: false,
            carry_state: None,
            state_spare: None,
            dstate: [None, None],
            dcur: 0,
            dlive: false,
            resets: Vec::new(),
            reset_mask: 0,
            recompute: false,
        }
    }

    /// See [`recompute`](Self::recompute).
    pub fn set_recompute(&mut self, on: bool) {
        self.recompute = on;
    }

    fn shape(&self, batch: usize, t: usize) -> KronShape {
        KronShape {
            batch,
            t,
            heads: self.heads,
            dh: self.dh,
        }
    }

    /// This cell's saved tensors for a `[B, T, ·]` call, carved from `f` in the one
    /// order its forward and backward share.
    pub fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> KronSaved {
        let s = self.shape(b, t);
        let rows = s.rows();
        let (d, h) = (self.d, self.heads);
        let keep = !self.recompute;
        KronSaved {
            xh: keep.then(|| f.f32(gpu, &[rows, 4 * d])),
            bc: f.f32(gpu, &[rows, 2 * h]),
            flow: f.f32(gpu, &[rows, self.dh]),
            fpre: keep.then(|| f.f32(gpu, &[rows, d])),
            invn: f.f32(gpu, &[rows, 3 * h]),
            ytil: f.f32(gpu, &[rows, d]),
            u: f.f32(gpu, &[s.steps()]),
            p: f.f32(gpu, &[s.steps()]),
            states: (s.saved_states() > 0).then(|| f.f32(gpu, &[s.saved_states()])),
            s_entry: self.carry.then(|| f.f32(gpu, &[s.bh() * s.state()])),
            mats: keep.then(|| f.f32(gpu, &[s.mats_len()])),
            tinv: keep.then(|| f.f32(gpu, &[s.tinv_len()])),
        }
    }

    /// Pool temporaries for the tensors `sv` leaves out, but for `fpre`.
    fn scratch<'c>(&self, gpu: &Gpu, sv: &KronSaved, s: KronShape, cache: &'c TrainingCache) -> KronScratch<'c> {
        let get = |missing: bool, dims: &[usize]| missing.then(|| cache.temps.get::<f32>(gpu, dims));
        let rows = s.rows();
        KronScratch {
            xh: get(sv.xh.is_none(), &[rows, 4 * self.d]),
            mats: get(sv.mats.is_none(), &[s.mats_len()]),
            tinv: get(sv.tinv.is_none(), &[s.tinv_len()]),
        }
    }

    /// `fpre` as a pool temporary, from the saved `f1` output `flow`, when the frame
    /// left it out (`saved` is `None`).
    fn fpre_scratch<'c>(
        lin_f2: &mut Linear,
        gpu: &Gpu,
        saved: &Option<GTensor<f32>>,
        flow: &GTensor<f32>,
        d: usize,
        cache: &'c TrainingCache,
    ) -> Option<Temp<'c, f32>> {
        saved.is_none().then(|| {
            let mut t = cache.temps.get::<f32>(gpu, &[flow.rows(), d]);
            lin_f2.forward_shared(gpu, flow, &mut t);
            t
        })
    }

    /// `g` from the projections, with every reset row marked, and `invn` when given:
    /// the backward reads the frame's.
    fn decay(&self, gpu: &Gpu, xh: &GTensor<f32>, fpre: &GTensor<f32>, invn: Option<&mut GTensor<f32>>, g: &mut GTensor<f32>, s: KronShape) {
        prep_fwd(gpu, xh, fpre, &self.a_log, invn, g, s);
        self.fill_reset_rows(gpu, g, s.batch, DOC_RESET_LOGDECAY);
    }

    /// The chunkwise recurrence of a call from its projections and `g`: the pair
    /// matrices, the inverses, the chunk states, u, p, `ytil` and `hc`, and the final
    /// state into `fin`.
    #[allow(clippy::too_many_arguments)]
    fn recurrence(
        &self,
        gpu: &Gpu,
        xh: &GTensor<f32>,
        invn: &GTensor<f32>,
        g: &GTensor<f32>,
        bc: &GTensor<f32>,
        s_entry: Option<&GTensor<f32>>,
        mats: &mut GTensor<f32>,
        tinv: &mut GTensor<f32>,
        states: Option<&GTensor<f32>>,
        fin: Option<&GTensor<f32>>,
        u: &mut GTensor<f32>,
        p: &mut GTensor<f32>,
        ytil: &mut GTensor<f32>,
        hc: &mut GTensor<f32>,
        cache: &TrainingCache,
        s: KronShape,
    ) {
        let mut pack = cache.temps.get::<f32>(gpu, &[s.pack_len()]);
        let mut epk = cache.temps.get::<f32>(gpu, &[s.epk_len()]);
        chunk_prep(gpu, xh, invn, g, bc, &mut pack, &mut epk, mats, tinv, s);
        let out = Some((&self.headnorm.gamma, xh, hc));
        recur_fwd(gpu, &pack, &epk, mats, tinv, g, bc, s_entry, states, fin, u, p, ytil, out, s);
    }

    fn fill_reset_rows(&self, gpu: &Gpu, t: &mut GTensor<f32>, batch: usize, v: f32) {
        let d = self.d;
        if self.reset_mask != 0 {
            assert_eq!(batch, 1, "KronLstm: document resets on a batched call");
            ops::fill_rows_mask(gpu, t, self.reset_mask, t.rows(), d, 0, d, v);
        } else if !self.resets.is_empty() {
            assert_eq!(batch, 1, "KronLstm: document resets on a batched call");
            ops::fill_rows(gpu, t, &self.resets, d, 0, d, v);
        }
    }

    /// Forward over `[B, T, in]` → `[B, T, d]`, saving into a frame of this cell's own.
    pub fn forward(&mut self, gpu: &Gpu, x: &GTensor<f32>, out: &mut GTensor<f32>, cache: &TrainingCache) {
        let (b, t) = (x.shape[0], x.shape[1]);
        let mut m = Frame::measure();
        self.carve(gpu, &mut m, b, t);
        if !self.carry {
            self.frames.reset();
        }
        let mut f = self.frames.push(gpu, m.bytes());
        let mut sv = self.carve(gpu, &mut f, b, t);
        let xs = SlabBuf::F32(GTensor::view(gpu, &x.buf, 0, x.dims()));
        self.forward_saved(gpu, &xs, out, &mut sv, cache);
    }

    pub fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        out: &mut GTensor<f32>,
        sv: &mut KronSaved,
        cache: &TrainingCache,
    ) {
        let xd = x.dims();
        assert_eq!(xd.len(), 3, "KronLstm::forward expects [B, T, in]");
        let (batch, t, inp) = (xd[0], xd[1], xd[2]);
        assert_eq!(inp, self.input_size, "KronLstm::forward — input width mismatch");
        let d = self.d;
        assert_eq!(out.dims(), [batch, t, d], "KronLstm::forward — output shape");
        let s = self.shape(batch, t);
        let rows = s.rows();

        let mut sc = self.scratch(gpu, sv, s, cache);
        let xh = saved_or(&mut sv.xh, sc.xh.as_deref_mut());
        let xv = x.view(gpu, &[rows, inp]);
        let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
        self.lin_qkvo.forward_slab_lhs(gpu, &xf.x, xh);
        self.lin_bc.forward_slab_lhs(gpu, &xf.x, &mut sv.bc);
        self.lin_f1.forward_slab_lhs(gpu, &xf.x, &mut sv.flow);
        drop(xf);
        let mut fpre_t = sv.fpre.is_none().then(|| cache.temps.get::<f32>(gpu, &[rows, d]));
        let fpre = saved_or(&mut sv.fpre, fpre_t.as_deref_mut());
        self.lin_f2.forward_shared(gpu, &sv.flow, fpre);

        let mut g = cache.temps.get::<f32>(gpu, &[rows, d]);
        self.decay(gpu, xh, fpre, Some(&mut sv.invn), &mut g, s);
        drop(fpre_t);

        if let Some(entry) = sv.s_entry.as_mut() {
            match &self.carry_state {
                Some(st) => entry.copy_from(gpu, st),
                None => entry.zero_(gpu),
            }
        }
        let fin = if self.carry {
            let st = self
                .carry_state
                .take()
                .or_else(|| self.state_spare.take())
                .unwrap_or_else(|| GTensor::uninit(gpu, &[s.bh() * s.state()]));
            Some(st)
        } else {
            None
        };
        let mut hc = cache.temps.get::<f32>(gpu, &[rows, d]);
        self.recurrence(
            gpu,
            xh,
            &sv.invn,
            &g,
            &sv.bc,
            sv.s_entry.as_ref(),
            saved_or(&mut sv.mats, sc.mats.as_deref_mut()),
            saved_or(&mut sv.tinv, sc.tinv.as_deref_mut()),
            sv.states.as_ref(),
            fin.as_ref(),
            &mut sv.u,
            &mut sv.p,
            &mut sv.ytil,
            &mut hc,
            cache,
            s,
        );
        drop(g);
        if self.carry {
            self.carry_state = fin;
        }

        out.reshape_to(&[rows, d]);
        self.lin_out.forward_shared(gpu, &hc, out);
        out.reshape_to(&[batch, t, d]);
    }

    /// Backward over `[B, T, d]` → `dx` `[B, T, in]`, reading the frame the matching
    /// [`forward`](Self::forward) pushed. Accumulates all grads.
    pub fn backward(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
        let mut f = self.frames.pop(gpu);
        let mut sv = self.carve(gpu, &mut f, dy.shape[0], dy.shape[1]);
        let xs = SlabBuf::F32(GTensor::view(gpu, &x.buf, 0, x.dims()));
        self.backward_saved(gpu, &xs, dy, dx, &mut sv, cache)
    }

    pub fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut KronSaved,
        cache: &TrainingCache,
    ) {
        let (d, inp) = (self.d, self.input_size);
        let (b, t) = (dy.shape[0], dy.shape[1]);
        let s = self.shape(b, t);
        let n = s.rows();
        assert!(
            n * inp <= dx.capacity(),
            "KronLstm::backward — dx holds {} elements, needs {}",
            dx.capacity(),
            n * inp
        );
        let dy_flat = GTensor::view(gpu, &dy.buf, 0, &[n, d]);

        // Rebuild what the frame left out: `xh` from `x` here, the pair matrices and
        // inverses from the pack below.
        let mut sc = self.scratch(gpu, sv, s, cache);
        if let Some(xh) = sc.xh.as_deref_mut() {
            let xv = x.view(gpu, &[n, inp]);
            let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
            self.lin_qkvo.forward_slab_lhs(gpu, &xf.x, xh);
        }
        let xh: &GTensor<f32> = sv.xh.as_ref().or(sc.xh.as_deref()).expect("xh");
        let mut g = cache.temps.get::<f32>(gpu, &[n, d]);
        {
            let fpre_t = Self::fpre_scratch(&mut self.lin_f2, gpu, &sv.fpre, &sv.flow, d, cache);
            let fpre = sv.fpre.as_ref().or(fpre_t.as_deref()).expect("fpre");
            self.decay(gpu, xh, fpre, None, &mut g, s);
        }
        let states = sv.states.as_ref();

        let mut dxh = cache.temps.get::<f32>(gpu, &[n, 4 * d]);
        let mut dytil = cache.temps.get::<f32>(gpu, &[n, d]);
        {
            let ytil = &sv.ytil;
            let mut hc = cache.temps.get::<f32>(gpu, &[n, d]);
            out_fwd(gpu, ytil, &self.headnorm.gamma, xh, &mut hc, s);
            let mut dhc = cache.temps.get::<f32>(gpu, &[n, d]);
            self.lin_out.backward_with_x(gpu, &hc, &dy_flat, &mut dhc, 0.0, cache);
            drop(hc);
            let mut dgam = cache.temps.get::<f32>(gpu, &[n, d]);
            out_bwd(gpu, ytil, &self.headnorm.gamma, xh, &dhc, &mut dytil, &mut dxh, &mut dgam, s);
            drop(dhc);
            ops::add_col_sum(gpu, &mut self.headnorm.dgamma, &dgam, &cache.temps);
        }

        let mut dg = cache.temps.get::<f32>(gpu, &[n, d]);
        let mut dbc = cache.temps.get_small::<f32>(gpu, &[n, 2 * self.heads]);

        // The post kernel reads `ds_in` after the scan has written `ds0`, so the two
        // are different buffers.
        let (cur, nxt) = (self.dcur, 1 - self.dcur);
        if self.carry && self.dstate[nxt].is_none() {
            self.dstate[nxt] = Some(GTensor::uninit(gpu, &[s.bh() * s.state()]));
        }
        let mut vd = cache.temps.get::<f32>(gpu, &[s.tinv_len()]);
        let dl = s.saved_states();
        let dstates = (dl > 0).then(|| cache.temps.get_chunk::<f32>(gpu, &[dl]));
        let mut dr = cache.temps.get_small::<f32>(gpu, &[s.steps()]);
        let mut dul = cache.temps.get_small::<f32>(gpu, &[s.steps()]);
        let ds_in = (self.carry && self.dlive).then(|| self.dstate[cur].as_ref().expect("live dstate"));
        let ds0 = self.carry.then(|| self.dstate[nxt].as_ref().expect("allocated above"));
        let mut pack = cache.temps.get::<f32>(gpu, &[s.pack_len()]);
        let mut epk = cache.temps.get::<f32>(gpu, &[s.epk_len()]);
        let rebuild = sc.tinv.as_deref_mut();
        let mats = saved_or(&mut sv.mats, sc.mats.as_deref_mut());
        chunk_prep_bwd(gpu, xh, &sv.invn, &g, &sv.bc, &dytil, mats, rebuild, &mut pack, &mut epk, &mut vd, &mut dul, s);
        let mats: &GTensor<f32> = mats;
        let tinv: &GTensor<f32> = sv.tinv.as_ref().or(sc.tinv.as_deref()).expect("tinv");
        let scanned = scan_bwd(gpu, &pack, &epk, tinv, &g, &sv.bc, &dul, &dytil, ds_in, ds0, dstates.as_deref(), &mut dr, s);
        let mut da = cache.temps.get_small::<f32>(gpu, &[n, self.heads]);
        post_bwd(
            gpu,
            &pack,
            &epk,
            mats,
            &vd,
            &g,
            &sv.bc,
            sv.s_entry.as_ref(),
            states,
            &sv.u,
            &sv.p,
            &dr,
            &dytil,
            ds_in,
            dstates.as_deref(),
            &sv.invn,
            &self.a_log,
            &mut dxh,
            &mut dg,
            &mut dbc,
            &mut da,
            scanned,
            s,
        );
        // The post kernel runs beside the scan, the last reader of dul and the
        // inverses, and is ordered before whatever takes their slots next.
        drop((dul, sc.tinv.take()));
        drop((pack, epk, vd, dstates, dr));
        drop(dytil);
        drop(sc.mats.take());
        self.advance_dstate();
        ops::add_col_sum(gpu, &mut self.da_log, &da, &cache.temps);
        drop((da, g));

        let mut dflow = cache.temps.get::<f32>(gpu, &[n, self.dh]);
        self.lin_f2.backward_with_x(gpu, &sv.flow, &dg, &mut dflow, 0.0, cache);
        drop(dg);

        let xv = x.view(gpu, &[n, inp]);
        let mut acc = GTensor::view(gpu, &dx.buf, 0, &[n, inp]);
        let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
        self.lin_qkvo.backward_slab_x(gpu, &xf.x, &dxh, &mut acc, 0.0, cache);
        drop(dxh);
        self.lin_bc.backward_slab_x(gpu, &xf.x, &dbc, &mut acc, 1.0, cache);
        drop(dbc);
        self.lin_f1.backward_slab_x(gpu, &xf.x, &dflow, &mut acc, 1.0, cache);
        drop((acc, xf, dflow));
        dx.reshape_to(&[b, t, inp]);
    }

    fn linears(&mut self) -> [&mut Linear; 5] {
        [
            &mut self.lin_qkvo,
            &mut self.lin_bc,
            &mut self.lin_f1,
            &mut self.lin_f2,
            &mut self.lin_out,
        ]
    }

    /// Every parameter with its gradient and AdamW moments. Projection matrices
    /// decay; biases (`dt_bias` among them), `γ` and `a_log` do not.
    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let mut v = Vec::new();
        for l in [
            &mut self.lin_qkvo,
            &mut self.lin_bc,
            &mut self.lin_f1,
            &mut self.lin_f2,
            &mut self.lin_out,
        ] {
            v.extend(l.param_slots());
        }
        v.extend(self.headnorm.param_slots());
        v.push(ParamSlot::new(
            &mut self.a_log,
            &mut self.da_log,
            &mut self.m_a,
            &mut self.v_a,
            ParamKind::NoDecay,
        ));
        v
    }

    pub fn zero_grad(&mut self, gpu: &Gpu) {
        for l in self.linears() {
            l.zero_grad(gpu);
        }
        self.headnorm.zero_grad(gpu);
        self.da_log.zero_(gpu);
    }

    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        arena::step_slots(gpu, &mut self.param_slots(), cfg);
    }

    pub fn retained_bytes(&self) -> (usize, usize) {
        let (mut params, mut act) = (0, 0);
        for l in [&self.lin_qkvo, &self.lin_bc, &self.lin_f1, &self.lin_f2, &self.lin_out] {
            let (p, a) = l.retained_bytes();
            params += p;
            act += a;
        }
        let (hp, ha) = self.headnorm.retained_bytes();
        params += hp + 4 * self.a_log.len();
        act += ha + self.frames.device_bytes();
        (params, act)
    }

    pub fn set_carry(&mut self, carry: bool) {
        self.carry = carry;
        if !carry {
            if let Some(st) = self.carry_state.take() {
                self.state_spare = Some(st);
            }
            self.dlive = false;
        }
    }

    /// The backward's hand-over of the state gradient to the call on its left.
    fn advance_dstate(&mut self) {
        if self.carry {
            self.dcur = 1 - self.dcur;
            self.dlive = true;
        }
    }

    /// See [`Cell::graph_parts`]: the flags that pick the launches, the reset rows,
    /// and the carried state and scratch the call reads or writes in place.
    pub fn graph_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        let addr = |t: &Option<GTensor<f32>>| t.as_ref().map_or(0, |t| dev_addr(gpu, t));
        out.extend([u64::from(self.carry), u64::from(self.recompute), self.reset_mask]);
        if self.reset_mask == 0 {
            out.push(self.resets.len() as u64);
            out.extend(self.resets.iter().map(|&r| r as u64));
        }
        // A forward from zero writes its final state into the spare.
        match (&self.carry_state, &self.state_spare) {
            (Some(_), _) => out.extend([1, addr(&self.carry_state)]),
            (None, Some(_)) => out.extend([2, addr(&self.state_spare)]),
            (None, None) => out.push(0),
        }
        if backward {
            out.extend([u64::from(self.dlive), self.dcur as u64]);
            out.extend([addr(&self.dstate[0]), addr(&self.dstate[1])]);
        }
    }

    /// See [`Cell::replayed`]: the host-side state a call leaves behind.
    pub fn replayed(&mut self, backward: bool) {
        if backward {
            self.advance_dstate();
        } else if self.carry && self.carry_state.is_none() {
            self.carry_state = self.state_spare.take();
        }
    }

    pub fn reset_state(&mut self) {
        if let Some(st) = self.carry_state.take() {
            self.state_spare = Some(st);
        }
        self.frames.reset();
    }

    /// Every backward sweep starts on the same buffer, so its graph's key does not
    /// alternate with the parity of the previous sweep's calls.
    pub fn reset_bptt(&mut self) {
        self.dlive = false;
        self.dcur = 0;
    }

    pub fn set_resets(&mut self, r: &Resets) {
        self.resets.clone_from(&r.rows);
        self.reset_mask = r.mask;
    }
}

impl Cell for KronLstm {
    type Saved = KronSaved;
    const NEEDS_Y: bool = false;
    fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> KronSaved {
        KronLstm::carve(self, gpu, f, b, t)
    }
    fn forward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        out: &mut GTensor<f32>,
        sv: &mut KronSaved,
        cache: &TrainingCache,
    ) {
        KronLstm::forward_saved(self, gpu, x, out, sv, cache)
    }
    fn backward_saved(
        &mut self,
        gpu: &Gpu,
        x: &SlabBuf,
        _y: Option<&GTensor<f32>>,
        dy: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        sv: &mut KronSaved,
        cache: &TrainingCache,
    ) {
        KronLstm::backward_saved(self, gpu, x, dy, dx, sv, cache)
    }
    fn zero_grad(&mut self, gpu: &Gpu) {
        KronLstm::zero_grad(self, gpu)
    }
    fn set_recompute(&mut self, on: bool) {
        KronLstm::set_recompute(self, on)
    }
    fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        KronLstm::param_slots(self)
    }
    fn phase_buckets(&self) -> (super::block::phase::Bucket, super::block::phase::Bucket) {
        use super::block::phase::Bucket;
        (Bucket::KronCellFwd, Bucket::KronCellBwd)
    }
    fn retained_bytes(&self) -> (usize, usize) {
        KronLstm::retained_bytes(self)
    }
    fn act_split(&self) -> (usize, usize) {
        let saved = self.frames.device_bytes();
        let (_, all) = self.retained_bytes();
        (saved, all - saved)
    }
    fn drop_all_act(&mut self, gpu: &Gpu) {
        self.frames.release();
        for l in self.linears() {
            l.drop_saved_act(gpu);
        }
        self.headnorm.drop_saved_act();
    }
    fn set_carry(&mut self, carry: bool) {
        KronLstm::set_carry(self, carry)
    }
    fn reset_state(&mut self, _gpu: &Gpu) {
        KronLstm::reset_state(self)
    }
    fn reset_caches(&mut self, _gpu: &Gpu) {
        self.frames.reset();
    }
    fn reset_bptt(&mut self, _gpu: &Gpu) {
        KronLstm::reset_bptt(self)
    }
    fn take_carried(&mut self, _gpu: &Gpu) -> CarriedState {
        CarriedState::Kron(self.carry_state.take())
    }
    fn put_carried(&mut self, state: CarriedState) {
        if let CarriedState::Kron(s) = state {
            self.carry_state = s;
        }
    }
    fn set_resets(&mut self, r: &Resets) {
        KronLstm::set_resets(self, r)
    }
    fn graphable(&self) -> bool {
        true
    }
    fn graph_parts(&self, gpu: &Gpu, backward: bool, out: &mut Vec<u64>) {
        KronLstm::graph_parts(self, gpu, backward, out)
    }
    fn replayed(&mut self, backward: bool) {
        KronLstm::replayed(self, backward)
    }
    fn weight_gen(&self) -> u64 {
        [&self.lin_qkvo, &self.lin_bc, &self.lin_f1, &self.lin_f2, &self.lin_out]
            .iter()
            .map(|l| l.weight_gen())
            .sum()
    }
    fn restage(&mut self, gpu: &Gpu) {
        for l in self.linears() {
            l.restage(gpu);
        }
    }
}

#[cfg(test)]
#[path = "../tests/gpu/kron.rs"]
mod tests;
