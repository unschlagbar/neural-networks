use super::args::{
    ChunkPrepBwd, EntryProds, HcBuf, KronDStates, KronPack, KronProj, KronReadout, KronStates,
    PostBwd, ScanBwd, ScanStates, ScanTickets,
};
use super::saved::KronSaved;
use super::{KronKernels, KronLstm};
use crate::gpu::arena::TrainingCache;
use crate::gpu::offload::OrScratch;
use crate::gpu::ops::SlabBuf;
use crate::gpu::{GTensor, Gpu};

impl KronLstm {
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
        let k = KronKernels::new(gpu, s);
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
            let fpre_t = sv.rebuild_fpre(&mut self.lin_f2, gpu, d, cache);
            let fpre = sv.fpre.as_ref().or(fpre_t.as_deref()).expect("fpre");
            self.decay(&k, xh, fpre, None, &mut g);
        }

        let mut dxh = cache.temps.get::<f32>(gpu, &[n, 4 * d]);
        // The kernels write dxh's final values straight at the width the q/k/v/o
        // GEMM reads; its bias sum then reads that copy (bf16 sums need the bf16
        // slab kernels).
        // The bf16 copy shares dytil's slot (n·d f32 then n·4d bf16, within the n·4d
        // f32 a slot holds), so the backward's deepest nesting keeps its slot count.
        let narrow = self.lin_qkvo.is_bf16() && gpu.kernels.slab_bf16;
        let dpair = cache
            .temps
            .get::<f32>(gpu, &[n * d + if narrow { 2 * n * d } else { 0 }]);
        let dbase = dpair.dev_addr(gpu);
        let mut dytil = GTensor::<f32>::view_at(gpu, dbase, &[n, d]);
        let dxh_b =
            narrow.then(|| GTensor::<u16>::view_at(gpu, dbase + (n * d * 4) as u64, &[n, 4 * d]));
        {
            let readout = KronReadout {
                ytil: &sv.ytil,
                gamma: &self.headnorm.gamma,
                xh,
            };
            let mut hc = HcBuf::new(gpu, &cache.temps, n, d, self.lin_out.is_bf16());
            k.out_fwd(readout, &mut hc);
            let mut dhc = cache.temps.get::<f32>(gpu, &[n, d]);
            self.lin_out
                .backward_slab_x(gpu, &hc.slab(gpu), &dy_flat, &mut dhc, 0.0, cache);
            drop(hc);
            let mut dgam = cache.temps.get::<f32>(gpu, &[n, d]);
            let readout = KronReadout {
                ytil: &sv.ytil,
                gamma: &self.headnorm.gamma,
                xh,
            };
            k.out_bwd(
                readout,
                &dhc,
                &mut dytil,
                &mut dxh,
                dxh_b.as_ref(),
                &mut dgam,
            );
            drop(dhc);
            gpu.reduce()
                .add_col_sum(&mut self.headnorm.dgamma, &dgam, &cache.temps);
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
        let ds = KronDStates {
            incoming: (self.carry && self.dlive)
                .then(|| self.dstate[cur].as_ref().expect("live dstate")),
            entry: self
                .carry
                .then(|| self.dstate[nxt].as_ref().expect("allocated above")),
            chunks: dstates.as_deref(),
        };
        let mut pack = cache.temps.get::<f32>(gpu, &[s.pack_len()]);
        let mut epk = cache.temps.get::<f32>(gpu, &[s.epk_len()]);
        let proj = KronProj {
            xh,
            invn: &sv.invn,
            g: &g,
            bc: &sv.bc,
        };
        let mats = sv.mats.or_scratch(sc.mats.as_deref_mut());
        k.chunk_prep_bwd(ChunkPrepBwd {
            proj,
            dytil: &dytil,
            mats: &mut *mats,
            rebuild: sc.tinv.as_deref_mut(),
            pack: &mut pack,
            epk: &mut epk,
            vd: &mut vd,
            dul: &mut dul,
        });
        let mats: &GTensor<f32> = mats;
        let tinv: &GTensor<f32> = sv.tinv.as_ref().or(sc.tinv.as_deref()).expect("tinv");
        let packed = KronPack {
            pack: &pack,
            epk: &epk,
        };
        // The entry state's products, beside the scan that rebuilds the chunk states
        // when the frame left them out.
        let mut ep = cache.temps.get::<f32>(gpu, &[3 * n * d]);
        let mut rebuilt = ScanTickets(0);
        let states_t = (dl > 0 && sv.states.is_none()).then(|| {
            let st = cache.temps.get_chunk::<f32>(gpu, &[dl]);
            // Its u and p, which the frame has, share one small slot.
            let up = cache.temps.get_small::<f32>(gpu, &[2 * s.steps()]);
            let mut u = GTensor::view(gpu, &up.buf, 0, &[s.steps()]);
            let mut p = GTensor::view(gpu, &up.buf, s.steps(), &[s.steps()]);
            rebuilt = k.scan_states(ScanStates {
                proj,
                pack: packed,
                tinv,
                states: KronStates {
                    entry: sv.s_entry.as_ref(),
                    chunks: Some(&st),
                },
                u: &mut u,
                p: &mut p,
            });
            drop(up);
            st
        });
        k.entry_prods(EntryProds {
            pack: packed,
            dytil: &dytil,
            states: KronStates {
                entry: sv.s_entry.as_ref(),
                chunks: sv.states.as_ref().or(states_t.as_deref()),
            },
            ep: &mut ep,
            after: rebuilt,
        });
        let scanned = k.scan_bwd(ScanBwd {
            proj,
            pack: packed,
            tinv,
            dul: &dul,
            dytil: &dytil,
            ds,
            dr: &mut dr,
        });
        let mut da = cache.temps.get_small::<f32>(gpu, &[n, self.heads]);
        k.post_bwd(PostBwd {
            proj,
            pack: packed,
            mats,
            vd: &vd,
            ep: &ep,
            states: KronStates {
                entry: sv.s_entry.as_ref(),
                chunks: sv.states.as_ref().or(states_t.as_deref()),
            },
            u: &sv.u,
            p: &sv.p,
            dr: &dr,
            dytil: &dytil,
            ds,
            a_log: &self.a_log,
            dxh: &mut dxh,
            dxo: dxh_b.as_ref(),
            dg: &mut dg,
            dbc: &mut dbc,
            da: &mut da,
            after: scanned,
        });
        // The post kernel runs beside the scan, the last reader of dul and the
        // inverses, and is ordered before whatever takes their slots next.
        drop((dul, sc.tinv.take()));
        drop((pack, epk, vd, ep, dstates, dr, states_t));
        drop(dytil);
        drop(sc.mats.take());
        self.advance_dstate();
        gpu.reduce()
            .add_col_sum(&mut self.da_log, &da, &cache.temps);
        drop((da, g));

        let mut dflow = cache.temps.get::<f32>(gpu, &[n, self.dh]);
        self.lin_f2
            .backward_with_x(gpu, &sv.flow, &dg, &mut dflow, 0.0, cache);
        drop(dg);

        let xv = x.view(gpu, &[n, inp]);
        let mut acc = GTensor::view(gpu, &dx.buf, 0, &[n, inp]);
        let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
        match &dxh_b {
            Some(b) => {
                use cudarc::driver::DevicePtr;
                let at = b.buf.device_ptr(&gpu.stream).0;
                let dyb = SlabBuf::Bf16(GTensor::view_at(gpu, at, &[n, 4 * d]));
                self.lin_qkvo
                    .backward_slab_xy(gpu, &xf.x, &dyb, &mut acc, 0.0, cache);
            }
            None => self
                .lin_qkvo
                .backward_slab_x(gpu, &xf.x, &dxh, &mut acc, 0.0, cache),
        }
        drop((dxh, dxh_b, dpair));
        self.lin_bc
            .backward_slab_x(gpu, &xf.x, &dbc, &mut acc, 1.0, cache);
        drop(dbc);
        self.lin_f1
            .backward_slab_x(gpu, &xf.x, &dflow, &mut acc, 1.0, cache);
        drop((acc, xf, dflow));
        dx.reshape_to(&[b, t, inp]);
    }
}
