//! Host side of the chunk kernels in `cuda/kron.cu`: [`KronKernels`] launches each
//! one for a [`KronShape`], taking its buffers as the structs of [`super::args`].

use cudarc::driver::{CudaFunction, DevicePtr, LaunchConfig, PushKernelArg, sys};

use super::args::{
    ChunkPrepBwd, EntryProds, HcBuf, KronProj, KronReadout, PostBwd, ScanBwd, ScanFwd, ScanStates,
    ScanTickets,
};
use super::cluster::{CLUSTER_SIZES, ClusterTile};
use super::{DOC_RESET_LOGDECAY, KRON_MAX_DH, KronShape};
use crate::gpu::{GTensor, Gpu, pdl, rms_norm};

/// Floats at the head of every chunk kernel's shared memory, for segment indices.
const SEG: usize = 64;
/// Dims to a block of `kron_bwd_post` (`KRON_SLAB`), and its threads.
const SLAB: usize = 16;
const POST_THREADS: u32 = 256;
/// Widest head the single-block scans hold in one block's shared memory.
const SINGLE_BLOCK_MAX_DH: usize = 128;

/// The chunk kernels of one call shape on one device.
pub struct KronKernels<'g> {
    gpu: &'g Gpu,
    s: KronShape,
}

impl<'g> KronKernels<'g> {
    pub fn new(gpu: &'g Gpu, s: KronShape) -> Self {
        assert!(
            s.dh <= KRON_MAX_DH,
            "KronLSTM: head width {} past {KRON_MAX_DH}",
            s.dh
        );
        Self { gpu, s }
    }

    pub fn gpu(&self) -> &'g Gpu {
        self.gpu
    }

    pub fn shape(&self) -> KronShape {
        self.s
    }

    fn addr(&self, t: &GTensor<f32>) -> u64 {
        t.dev_addr(self.gpu)
    }

    fn addr_or_null(&self, t: Option<&GTensor<f32>>) -> u64 {
        t.map_or(0, |t| self.addr(t))
    }

    fn addr_u16(&self, t: &GTensor<u16>) -> u64 {
        t.buf.device_ptr(&self.gpu.stream).0
    }

    /// Where a kernel puts `dxh`'s final values: into `dxh` itself, or with `narrow`
    /// into that bf16 copy for the q/k/v/o GEMM, as the kernels' `dxo, obf`.
    fn dx_out(&self, dxh: &GTensor<f32>, narrow: Option<&GTensor<u16>>) -> (u64, i32) {
        match narrow {
            Some(b) => (self.addr_u16(b), 1),
            None => (self.addr(dxh), 0),
        }
    }

    /// Lets `f` take more than the default 48 KB of dynamic shared memory.
    fn opt_in(&self, f: &CudaFunction, bytes: usize, name: &str) {
        assert!(
            bytes <= self.gpu.max_shared_optin,
            "{name}: needs {bytes} B of shared memory, the device allows {}",
            self.gpu.max_shared_optin
        );
        if bytes > 48 * 1024 {
            f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            )
            .unwrap_or_else(|e| panic!("{name}: shared-memory opt-in of {bytes} B failed: {e:?}"));
        }
    }

    /// The kernel `name`, opted in to `smem` bytes of shared memory.
    fn function(&self, name: &str, smem: usize) -> CudaFunction {
        let f = self.gpu.kernels.get(name);
        self.opt_in(&f, smem, name);
        f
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

    /// `g` from the projections, and `invn` when given, with the document resets of a
    /// device row mask (`int [rows]`, 0 for none) written into `g` as it goes. See
    /// `kron_prep_fwd`.
    pub fn prep_fwd(
        &self,
        xh: &GTensor<f32>,
        fpre: &GTensor<f32>,
        a_log: &GTensor<f32>,
        invn: Option<&mut GTensor<f32>>,
        g: &mut GTensor<f32>,
        mask: u64,
    ) {
        let [rows, h, dh] = self.s.row_ints();
        let invn = invn.map_or(0, |t| self.addr(t));
        let f = self.gpu.kernels.get("kron_prep_fwd");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&xh.buf)
            .arg(&fpre.buf)
            .arg(&a_log.buf)
            .arg(&mask)
            .arg(&invn)
            .arg(&mut g.buf)
            .arg(&rows)
            .arg(&h)
            .arg(&dh)
            .arg(&DOC_RESET_LOGDECAY);
        unsafe { lb.launch(self.s.per_row_head()) }.expect("kron_prep_fwd");
    }

    /// The pack ([`KronPack`]) laid out for the forward or, with `bwd`, the backward
    /// scan (`kron_pack` in `kron.cu`).
    fn pack(&self, proj: KronProj, pack: &mut GTensor<f32>, epk: &mut GTensor<f32>, bwd: bool) {
        let s = self.s;
        assert!(pack.capacity() >= s.pack_len() && epk.capacity() >= s.epk_len());
        let [b, t, h, dh, ch] = s.ints();
        let f = self.gpu.kernels.get("kron_pack");
        let mut lb = self.gpu.stream.launch_builder(&f);
        let bwd = i32::from(bwd);
        lb.arg(&proj.xh.buf)
            .arg(&proj.invn.buf)
            .arg(&proj.g.buf)
            .arg(&mut pack.buf)
            .arg(&mut epk.buf)
            .arg(&bwd);
        lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
        unsafe { lb.launch(s.per_chunk(0)) }.expect("kron_pack");
    }

    /// `kron_pack_mats`: [`pack`](Self::pack) with every chunk's pair matrices into
    /// `mats` (only Aq without `full`) and inverse into `tinv`.
    #[allow(clippy::too_many_arguments)]
    fn pack_mats(
        &self,
        proj: KronProj,
        pk: &mut GTensor<f32>,
        epk: &mut GTensor<f32>,
        bwd: bool,
        full: bool,
        mats: &mut GTensor<f32>,
        tinv: &mut GTensor<f32>,
    ) {
        let s = self.s;
        assert!(pk.capacity() >= s.pack_len() && epk.capacity() >= s.epk_len());
        assert!(mats.capacity() >= s.mats_len() && tinv.capacity() >= s.tinv_len());
        let [b, t, h, dh, ch] = s.ints();
        // The staged planes (`[288, 12]` and `[64, 9, 4]`) and the chunk's G, which the
        // inverse's `[2, 64, 65]` and `[3, 16, 17]` reuse.
        let smem = (288 * 12 + 64 * 9 * 4 + 64 * s.dh).max(2 * 64 * 65 + 3 * 16 * 17) * 4;
        let f = self.function("kron_pack_mats", smem);
        Self::max_carveout(&f, "kron_pack_mats");
        let mut lb = self.gpu.stream.launch_builder(&f);
        let (bwd, full) = (i32::from(bwd), i32::from(full));
        lb.arg(&proj.xh.buf)
            .arg(&proj.invn.buf)
            .arg(&proj.g.buf)
            .arg(&proj.bc.buf)
            .arg(&mut pk.buf)
            .arg(&mut epk.buf)
            .arg(&bwd);
        lb.arg(&full).arg(&mut mats.buf).arg(&mut tinv.buf);
        lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
        unsafe { lb.launch(s.per_chunk(smem)) }.expect("kron_pack_mats");
    }

    /// What the forward builds before the recurrence: the pack, the pair matrices
    /// (`mats`, [`KronShape::mats_len`]) and every chunk's inverse (`tinv`,
    /// [`KronShape::tinv_len`]). With `keep` all three planes of `mats` are written,
    /// for a backward that reads them; without it only Aq, the one the recurrence
    /// reads.
    pub fn chunk_prep(
        &self,
        proj: KronProj,
        pack: &mut GTensor<f32>,
        epk: &mut GTensor<f32>,
        mats: &mut GTensor<f32>,
        tinv: &mut GTensor<f32>,
        keep: bool,
    ) {
        self.pack_mats(proj, pack, epk, false, keep, mats, tinv);
    }

    /// See [`ChunkPrepBwd`].
    pub fn chunk_prep_bwd(&self, a: ChunkPrepBwd) {
        let s = self.s;
        assert!(a.vd.capacity() >= s.tinv_len() && a.dul.capacity() >= s.steps());
        match a.rebuild {
            Some(tinv) => self.pack_mats(
                a.proj,
                &mut *a.pack,
                &mut *a.epk,
                true,
                true,
                &mut *a.mats,
                tinv,
            ),
            None => self.pack(a.proj, &mut *a.pack, &mut *a.epk, true),
        }
        let [b, t, h, dh, ch] = s.ints();
        // The staged v and dout rows, `[64, 33]` each, and dul by warp, `[8, 64]`.
        let smem = (2 * 64 * 33 + 8 * 64) * 4;
        let f = self.function("kron_vd_dul", smem);
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&a.pack.buf)
            .arg(&a.dytil.buf)
            .arg(&a.mats.buf)
            .arg(&mut a.vd.buf)
            .arg(&mut a.dul.buf);
        lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
        unsafe { lb.launch(s.per_chunk(smem)) }.expect("kron_vd_dul");
    }

    /// A scan kernel and how it runs: the cluster variant `{name}_cl` when the device
    /// has it, else one block per `(b, h)`. The cluster's size is the one of
    /// [`CLUSTER_SIZES`] whose clusters all run in the fewest waves, per block; the
    /// cluster scan also gets its chunk tickets, zeroed, which the kernel after it
    /// awaits running beside it as a programmatic dependent (see [`pdl`]).
    fn scan_launch(&self, name: &str, bwd: bool) -> ScanRun {
        let s = self.s;
        let (dh, lc, bh) = (s.dh, s.lc(), s.bh());
        let cl_name = format!("{name}_cl");
        let cl = self.gpu.kernels.try_get(&cl_name).zip(self.gpu.kernels.handle(&cl_name));
        // `KRON_CLUSTER=n` takes only clusters of n.
        let only: Option<usize> = std::env::var("KRON_CLUSTER").ok().and_then(|v| v.parse().ok());
        let best = cl.and_then(|(f, h)| {
            CLUSTER_SIZES
                .iter()
                .filter(|&&cl| only.is_none_or(|n| n == cl))
                .filter_map(|&cl| ClusterTile::new(dh, cl))
                .filter(|t| t.smem(lc, bwd) <= self.gpu.max_shared_optin)
                .filter_map(|t| {
                    let smem = t.smem(lc, bwd);
                    self.opt_in(&f, smem, name);
                    let cfg = s.flat(bh * t.cl, smem);
                    let n = self.gpu.max_active_clusters(h, cfg, t.cl as u32);
                    // Waves per block, in 24ths: the sizes all divide 24.
                    (n > 0).then(|| (bh.div_ceil(n) * 24 / t.cl, t, f.clone(), h, cfg))
                })
                .min_by_key(|c| c.0)
        });
        match best {
            Some((_, tile, f, h, cfg)) => {
                self.opt_in(&f, cfg.shared_mem_bytes as usize, name);
                let tickets = self.gpu.reset_chunk_tickets(bh * s.chunks());
                ScanRun { f: h, cfg, tickets, tile: Some(tile) }
            }
            None => {
                assert!(
                    dh <= SINGLE_BLOCK_MAX_DH,
                    "{name}: a {dh}-wide head needs the cluster scan, which this device lacks"
                );
                let smem = (SEG + dh * dh + lc * dh + 2 * lc) * 4;
                let f = self.gpu.kernels.get(name);
                self.opt_in(&f, smem, name);
                let h = self.gpu.kernels.handle(name).expect("scan handle");
                ScanRun { f: h, cfg: s.flat(bh, smem), tickets: 0, tile: None }
            }
        }
    }

    /// Launches a scan `run` with its kernel's leading arguments `r`: the cluster
    /// variant takes its tickets and split next, then both the shape.
    fn scan_go(&self, run: ScanRun, mut r: pdl::RawArgs, name: &str) {
        let [b, t, h, dh, ch] = self.s.ints();
        if let Some(tile) = run.tile {
            r.ptr(run.tickets).i32(tile.cl as i32).i32(tile.cg as i32);
        }
        r.i32(b).i32(t).i32(h).i32(dh).i32(ch);
        let cluster = run.tile.map_or(1, |t| t.cl as u32);
        // SAFETY: `r` holds the scan's arguments in order; a scan depends on nothing
        // running beside it.
        unsafe { self.gpu.launch_pdl(run.f, run.cfg, &mut r, false, cluster, name) };
    }

    /// See [`ScanFwd`].
    pub fn scan_fwd(&self, a: ScanFwd) {
        let s = self.s;
        let [b, t, h, dh, ch] = s.ints();
        let (s0, st, sf) = (
            self.addr_or_null(a.states.entry),
            self.addr_or_null(a.states.chunks),
            self.addr_or_null(a.s_final),
        );

        let run = self.scan_launch("kron_scan_fwd", false);
        let tickets = run.tickets;
        let mut r = pdl::RawArgs::default();
        r.ptr(self.addr(a.pack.pack))
            .ptr(self.addr(a.pack.epk))
            .ptr(self.addr(a.proj.g))
            .ptr(self.addr(a.proj.bc))
            .ptr(self.addr(a.tinv));
        r.ptr(s0).ptr(st).ptr(sf).ptr(self.addr(a.u)).ptr(self.addr(a.p));
        self.scan_go(run, r, "kron_scan_fwd");

        // Segments, u, the `[64, 36]` slab of the left factor, `[32, dh]` of the right
        // and the o gate `[64, dh]`, dh rounded up to 4.
        let smem = (SEG + 64 + 64 * 36 + 96 * s.dh.next_multiple_of(4)) * 4;
        let f = self.gpu.kernels.get("kron_chunk_out");
        self.opt_in(&f, smem, "kron_chunk_out");
        let (gam, xh, (hc, hbf)) = match a.out {
            Some((gam, hc)) => (self.addr(gam), self.addr(a.proj.xh), hc.raw(self.gpu)),
            None => (0, 0, (0, 0)),
        };
        let mut r = pdl::RawArgs::default();
        r.ptr(self.addr(a.pack.pack))
            .ptr(self.addr(a.proj.g))
            .ptr(self.addr(a.mats))
            .ptr(s0)
            .ptr(st);
        r.ptr(self.addr(a.u))
            .ptr(xh)
            .ptr(gam)
            .ptr(self.addr(a.ytil))
            .ptr(hc)
            .i32(hbf)
            .ptr(tickets);
        r.i32(b).i32(t).i32(h).i32(dh).i32(ch).f32(rms_norm::EPS);
        let f = self
            .gpu
            .kernels
            .handle("kron_chunk_out")
            .expect("kron_chunk_out handle");
        // SAFETY: the arguments are `kron_chunk_out`'s, which awaits the scan's tickets.
        unsafe {
            self.gpu.launch_pdl(
                f,
                s.per_chunk(smem),
                &mut r,
                tickets != 0,
                1,
                "kron_chunk_out",
            )
        };
    }

    /// Whether [`scan_states`](Self::scan_states) runs here: it needs the cluster scan.
    pub fn has_state_rebuild(gpu: &Gpu) -> bool {
        gpu.kernels.try_get("kron_scan_fwd_cl").is_some()
    }

    /// See [`ScanStates`].
    pub fn scan_states(&self, a: ScanStates) -> ScanTickets {
        let run = self.scan_launch("kron_scan_fwd", false);
        assert!(run.tile.is_some(), "kron_scan_states: needs the cluster scan");
        let mut r = pdl::RawArgs::default();
        r.ptr(self.addr(a.pack.pack))
            .ptr(self.addr(a.pack.epk))
            .ptr(self.addr(a.proj.g))
            .ptr(self.addr(a.proj.bc))
            .ptr(self.addr(a.tinv));
        r.ptr(self.addr_or_null(a.states.entry))
            .ptr(self.addr_or_null(a.states.chunks))
            .ptr(0)
            .ptr(self.addr(a.u))
            .ptr(self.addr(a.p));
        let tickets = run.tickets;
        self.scan_go(run, r, "kron_scan_fwd");
        ScanTickets(tickets)
    }

    /// See [`EntryProds`].
    pub fn entry_prods(&self, a: EntryProds) {
        let s = self.s;
        let [b, t, h, dh, ch] = s.ints();
        // Tiles of at most 80 dims, in sixteens; slabs of 32 state dims, two of each
        // of the three row tiles `[64, 36]` and S0's columns and rows `[32, 16 NJ + 4]`.
        let tiles = s.dh.div_ceil(80);
        let nj = s.dh.div_ceil(tiles).div_ceil(16);
        let smem = 2 * (3 * 64 * 36 + 2 * 32 * (16 * nj + 4)) * 4;
        let f = self.gpu.kernels.get("kron_entry_prods");
        self.opt_in(&f, smem, "kron_entry_prods");
        let mut r = pdl::RawArgs::default();
        r.ptr(self.addr(a.pack.pack))
            .ptr(self.addr(a.pack.epk))
            .ptr(self.addr(a.dytil))
            .ptr(self.addr_or_null(a.states.entry))
            .ptr(self.addr_or_null(a.states.chunks))
            .ptr(self.addr(a.ep))
            .ptr(a.after.0)
            .i32(nj as i32);
        r.i32(b).i32(t).i32(h).i32(dh).i32(ch);
        let mut cfg = s.per_chunk_threads(POST_THREADS, smem);
        cfg.grid_dim.2 = tiles as u32;
        let f = self
            .gpu
            .kernels
            .handle("kron_entry_prods")
            .expect("kron_entry_prods handle");
        // SAFETY: the arguments are `kron_entry_prods`', which awaits the rebuild's tickets.
        unsafe { self.gpu.launch_pdl(f, cfg, &mut r, a.after.0 != 0, 1, "kron_entry_prods") };
    }

    /// See [`ScanBwd`].
    pub fn scan_bwd(&self, a: ScanBwd) -> ScanTickets {
        let (dsi, ds0, dst) = (
            self.addr_or_null(a.ds.incoming),
            self.addr_or_null(a.ds.entry),
            self.addr_or_null(a.ds.chunks),
        );
        assert!(
            dsi == 0 || dsi != ds0,
            "kron backward: ds_in and ds0 share a buffer"
        );
        let run = self.scan_launch("kron_scan_bwd", true);
        let tickets = run.tickets;
        let mut r = pdl::RawArgs::default();
        r.ptr(self.addr(a.pack.pack))
            .ptr(self.addr(a.pack.epk))
            .ptr(self.addr(a.proj.g))
            .ptr(self.addr(a.proj.bc))
            .ptr(self.addr(a.dul))
            .ptr(self.addr(a.tinv))
            .ptr(self.addr(a.dytil));
        r.ptr(dsi).ptr(ds0).ptr(dst).ptr(self.addr(a.dr));
        self.scan_go(run, r, "kron_scan_bwd");
        ScanTickets(tickets)
    }

    /// See [`PostBwd`].
    pub fn post_bwd(&self, a: PostBwd) {
        let s = self.s;
        let [b, t, h, dh, ch] = s.ints();
        let lc = s.lc();
        let tickets = a.after.0;
        let slab = lc * SLAB;
        // The slab's seven planes (`KRON_PS` wide, the state products' tiles over them),
        // xs `[4, 16]` and dGs, the triangles, su, sdp, dot, the per-step norm and a_log
        // sums.
        let planes = 7 * 64 * 24;
        let floats = SEG + planes + 64 + slab + 2 * lc * (lc + 1) + 2 * lc + KRON_MAX_DH + 7 * 64;
        let smem = floats * 4;
        let f = self.gpu.kernels.get("kron_bwd_post");
        self.opt_in(&f, smem, "kron_bwd_post");
        let mut r = pdl::RawArgs::default();
        for buf in [a.pack.pack, a.pack.epk, a.proj.g, a.proj.bc, a.mats, a.vd, a.ep] {
            r.ptr(self.addr(buf));
        }
        r.ptr(self.addr_or_null(a.states.entry))
            .ptr(self.addr_or_null(a.states.chunks))
            .ptr(self.addr_or_null(a.ds.incoming))
            .ptr(self.addr_or_null(a.ds.chunks));
        for buf in [a.u, a.p, a.dr, a.dytil, a.proj.invn, a.a_log, a.proj.xh] {
            r.ptr(self.addr(buf));
        }
        r.ptr(self.addr(a.dxh));
        let (op, ob) = self.dx_out(a.dxh, a.dxo);
        r.ptr(op).i32(ob);
        for buf in [&*a.dg, &*a.dbc, &*a.da] {
            r.ptr(self.addr(buf));
        }
        r.ptr(tickets).i32(b).i32(t).i32(h).i32(dh).i32(ch);
        let cfg = s.per_chunk_threads(POST_THREADS, smem);
        let f = self
            .gpu
            .kernels
            .handle("kron_bwd_post")
            .expect("kron_bwd_post handle");
        // SAFETY: the arguments are `kron_bwd_post`'s, which awaits the scan's tickets.
        unsafe { self.gpu.launch_pdl(f, cfg, &mut r, tickets != 0, 1, "kron_bwd_post") };
    }

    /// `hc = σ(o) ⊙ headnorm(ytil)`.
    pub fn out_fwd(&self, r: KronReadout, hc: &mut HcBuf) {
        let [rows, h, dh] = self.s.row_ints();
        let eps = rms_norm::EPS;
        let (hp, hb) = hc.raw(self.gpu);
        let f = self.gpu.kernels.get("kron_out_fwd");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&r.ytil.buf)
            .arg(&r.gamma.buf)
            .arg(&r.xh.buf)
            .arg(&hp)
            .arg(&hb)
            .arg(&rows)
            .arg(&h)
            .arg(&dh)
            .arg(&eps);
        unsafe { lb.launch(self.s.per_row_head()) }.expect("kron_out_fwd");
    }

    /// Backward of [`out_fwd`](Self::out_fwd): `dytil`, the o columns of `dxh` (or of
    /// its bf16 copy `dxo`), and each row's `dγ`.
    pub fn out_bwd(
        &self,
        r: KronReadout,
        dhc: &GTensor<f32>,
        dytil: &mut GTensor<f32>,
        dxh: &mut GTensor<f32>,
        dxo: Option<&GTensor<u16>>,
        dgamma: &mut GTensor<f32>,
    ) {
        let [rows, h, dh] = self.s.row_ints();
        let eps = rms_norm::EPS;
        let (op, ob) = self.dx_out(dxh, dxo);
        let f = self.gpu.kernels.get("kron_out_bwd");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&r.ytil.buf)
            .arg(&r.gamma.buf)
            .arg(&r.xh.buf)
            .arg(&dhc.buf)
            .arg(&mut dytil.buf)
            .arg(&op)
            .arg(&ob)
            .arg(&mut dgamma.buf)
            .arg(&rows)
            .arg(&h)
            .arg(&dh)
            .arg(&eps);
        unsafe { lb.launch(self.s.per_row_head()) }.expect("kron_out_bwd");
    }
}

/// A scan's kernel handle, launch shape and chunk tickets (0 for none), and the
/// cluster split of the cluster variant.
struct ScanRun {
    f: sys::CUfunction,
    cfg: LaunchConfig,
    tickets: u64,
    tile: Option<ClusterTile>,
}
