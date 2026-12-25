//! Host side of the chunk kernels in `cuda/kron.cu`: [`KronKernels`] launches each
//! one for a [`KronShape`], taking its buffers as the structs of [`super::args`].

use cudarc::driver::{CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};

use super::args::{
    ChunkPrepBwd, HcBuf, KronProj, KronReadout, PostBwd, ScanBwd, ScanFwd, ScanTickets,
};
use super::{DOC_RESET_LOGDECAY, KRON_MAX_DH, KronShape};
use crate::gpu::{GTensor, Gpu, pdl, rms_norm};

/// Floats at the head of every chunk kernel's shared memory, for segment indices.
const SEG: usize = 64;
/// Dims to a block of `kron_bwd_post` (`KRON_SLAB`), and its threads.
const SLAB: usize = 16;
const POST_THREADS: u32 = 256;
/// Blocks a scan splits each head's state over where the device has clusters
/// (`KRON_CLUSTER` in `kron.cu`).
const CLUSTER: usize = 4;

/// The chunk kernels of one call shape on one device.
pub struct KronKernels<'g> {
    gpu: &'g Gpu,
    s: KronShape,
    /// SiLU on the raw q, k, v before their L2 norm: the `_silu` builds of the
    /// kernels that read them (`KRON_SILU_KERNELS` in `kron.cu`).
    silu: bool,
}

impl<'g> KronKernels<'g> {
    pub fn new(gpu: &'g Gpu, s: KronShape, silu: bool) -> Self {
        assert!(
            s.dh <= KRON_MAX_DH,
            "KronLSTM: head width {} past {KRON_MAX_DH}",
            s.dh
        );
        Self { gpu, s, silu }
    }

    /// The build of a `KRON_SILU_KERNELS` kernel this call runs.
    fn act_name(&self, name: &str) -> String {
        if self.silu {
            format!("{name}_silu")
        } else {
            name.to_string()
        }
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
        let f = self.gpu.kernels.get(&self.act_name("kron_prep_fwd"));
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
        let f = self.gpu.kernels.get(&self.act_name("kron_pack"));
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
        let f = self.function(&self.act_name("kron_pack_mats"), smem);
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
    /// has it, else one block per `(b, h)`. See `kron_scan_smem` for the shared memory.
    /// With the cluster variant also its chunk tickets, zeroed: the kernel after it
    /// runs beside it as a programmatic dependent (see [`pdl`]); else 0.
    fn scan_launch(&self, name: &str, bwd: bool) -> (CudaFunction, LaunchConfig, u64) {
        let s = self.s;
        let (dh, lc) = (s.dh, s.lc());
        // `kron_cluster_smem`: the owned rows, step vectors, exchange buffers, and the
        // staged chunk (v rows, dout rows, inverse, owned G/k/q rows, gate logits, dul,
        // reset flags).
        let rb = dh.div_ceil(CLUSTER);
        let vs = s.staged_stride();
        let staged =
            lc * vs * if bwd { 2 } else { 1 } + lc * lc + lc * rb * if bwd { 3 } else { 2 };
        let cl_smem = (SEG + rb * dh + 4 * lc + staged + rb + 4 * lc) * 4;
        let cl = self
            .gpu
            .kernels
            .try_get(&format!("{name}_cl"))
            .filter(|_| cl_smem <= self.gpu.max_shared_optin);
        let (f, nb, smem) = match cl {
            Some(f) => (f, CLUSTER, cl_smem),
            None => (
                self.gpu.kernels.get(name),
                1,
                (SEG + dh * dh + lc * dh + 2 * lc) * 4,
            ),
        };
        self.opt_in(&f, smem, name);
        let tickets = if nb > 1 {
            self.gpu.reset_chunk_tickets(s.bh() * s.chunks())
        } else {
            0
        };
        (f, s.flat(s.bh() * nb, smem), tickets)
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

        let (f, cfg, tickets) = self.scan_launch("kron_scan_fwd", false);
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&a.pack.pack.buf)
            .arg(&a.pack.epk.buf)
            .arg(&a.proj.g.buf)
            .arg(&a.proj.bc.buf)
            .arg(&a.tinv.buf);
        lb.arg(&s0)
            .arg(&st)
            .arg(&sf)
            .arg(&mut a.u.buf)
            .arg(&mut a.p.buf);
        if tickets != 0 {
            lb.arg(&tickets);
        }
        lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
        unsafe { lb.launch(cfg) }.expect("kron_scan_fwd");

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
                "kron_chunk_out",
            )
        };
    }

    /// See [`ScanBwd`].
    pub fn scan_bwd(&self, a: ScanBwd) -> ScanTickets {
        let [b, t, h, dh, ch] = self.s.ints();
        let (dsi, ds0, dst) = (
            self.addr_or_null(a.ds.incoming),
            self.addr_or_null(a.ds.entry),
            self.addr_or_null(a.ds.chunks),
        );
        assert!(
            dsi == 0 || dsi != ds0,
            "kron backward: ds_in and ds0 share a buffer"
        );
        let (f, cfg, tickets) = self.scan_launch("kron_scan_bwd", true);
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&a.pack.pack.buf)
            .arg(&a.pack.epk.buf)
            .arg(&a.proj.g.buf)
            .arg(&a.proj.bc.buf)
            .arg(&a.dul.buf)
            .arg(&a.tinv.buf)
            .arg(&a.dytil.buf);
        lb.arg(&dsi).arg(&ds0).arg(&dst).arg(&mut a.dr.buf);
        if tickets != 0 {
            lb.arg(&tickets);
        }
        lb.arg(&b).arg(&t).arg(&h).arg(&dh).arg(&ch);
        unsafe { lb.launch(cfg) }.expect("kron_scan_bwd");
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
        let name = self.act_name("kron_bwd_post");
        let f = self.gpu.kernels.get(&name);
        self.opt_in(&f, smem, &name);
        let mut r = pdl::RawArgs::default();
        for buf in [a.pack.pack, a.pack.epk, a.proj.g, a.proj.bc, a.mats, a.vd] {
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
            .handle(&name)
            .expect("kron_bwd_post handle");
        // SAFETY: the arguments are `kron_bwd_post`'s, which awaits the scan's tickets.
        unsafe { self.gpu.launch_pdl(f, cfg, &mut r, tickets != 0, &name) };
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
