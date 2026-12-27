use super::args::{HcBuf, KronPack, KronProj, KronStates, ScanFwd};
use super::saved::KronSaved;
use super::{DOC_RESET_LOGDECAY, KronKernels, KronLstm};
use crate::gpu::arena::TrainingCache;
use crate::gpu::offload::Frame;
use crate::gpu::offload::OrScratch;
use crate::gpu::ops::SlabBuf;
use crate::gpu::{GTensor, Gpu};

/// What the chunkwise recurrence of a call reads besides the projections, and where
/// it writes. `mats` and `tinv` are the frame's or scratch.
pub(super) struct Recurrence<'a, 'c> {
    pub(super) states: KronStates<'a>,
    pub(super) fin: Option<&'a GTensor<f32>>,
    pub(super) mats: &'a mut GTensor<f32>,
    pub(super) tinv: &'a mut GTensor<f32>,
    pub(super) u: &'a mut GTensor<f32>,
    pub(super) p: &'a mut GTensor<f32>,
    pub(super) ytil: &'a mut GTensor<f32>,
    pub(super) hc: &'a mut HcBuf<'c>,
}

impl KronLstm {
    /// `g` from the projections, with every reset row marked, and `invn` when given:
    /// the backward reads the frame's.
    pub(super) fn decay(
        &self,
        k: &KronKernels,
        xh: &GTensor<f32>,
        fpre: &GTensor<f32>,
        invn: Option<&mut GTensor<f32>>,
        g: &mut GTensor<f32>,
    ) {
        let batch = k.shape().batch;
        if self.reset_mask != 0 {
            assert_eq!(batch, 1, "KronLstm: document resets on a batched call");
            k.prep_fwd(xh, fpre, &self.a_log, invn, g, self.reset_mask);
        } else {
            k.prep_fwd(xh, fpre, &self.a_log, invn, g, 0);
            self.fill_reset_rows(k.gpu(), g, batch);
        }
    }

    /// The explicit reset rows (a mask is applied by `kron_prep_fwd` itself).
    fn fill_reset_rows(&self, gpu: &Gpu, t: &mut GTensor<f32>, batch: usize) {
        let d = self.d;
        if !self.resets.is_empty() {
            assert_eq!(batch, 1, "KronLstm: document resets on a batched call");
            gpu.elem()
                .fill_rows(t, &self.resets, d, 0, d, DOC_RESET_LOGDECAY);
        }
    }

    /// The chunkwise recurrence of a call from its projections: the pair matrices, the
    /// inverses, the chunk states, u, p, `ytil` and `hc`, and the final state into
    /// `fin`.
    fn recurrence(&self, k: &KronKernels, proj: KronProj, r: Recurrence, cache: &TrainingCache) {
        let (gpu, s) = (k.gpu(), k.shape());
        let mut pack = cache.temps.get::<f32>(gpu, &[s.pack_len()]);
        let mut epk = cache.temps.get::<f32>(gpu, &[s.epk_len()]);
        // The frame keeps the pair matrices for the backward only when it does not
        // rebuild them (see `recompute`); else the recurrence needs just Aq.
        k.chunk_prep(proj, &mut pack, &mut epk, r.mats, r.tinv, !self.recompute);
        k.scan_fwd(ScanFwd {
            proj,
            pack: KronPack {
                pack: &pack,
                epk: &epk,
            },
            mats: r.mats,
            tinv: r.tinv,
            states: r.states,
            s_final: r.fin,
            u: r.u,
            p: r.p,
            ytil: r.ytil,
            out: Some((&self.headnorm.gamma, r.hc)),
        });
    }

    /// Forward over `[B, T, in]` → `[B, T, d]`, saving into a frame of this cell's own.
    pub fn forward(
        &mut self,
        gpu: &Gpu,
        x: &GTensor<f32>,
        out: &mut GTensor<f32>,
        cache: &TrainingCache,
    ) {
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
        assert_eq!(
            inp, self.input_size,
            "KronLstm::forward — input width mismatch"
        );
        let d = self.d;
        assert_eq!(
            out.dims(),
            [batch, t, d],
            "KronLstm::forward — output shape"
        );
        let s = self.shape(batch, t);
        let k = KronKernels::new(gpu, s);
        let rows = s.rows();

        let mut sc = self.scratch(gpu, sv, s, cache);
        let xh = sv.xh.or_scratch(sc.xh.as_deref_mut());
        let xv = x.view(gpu, &[rows, inp]);
        let xf = xv.at_width(gpu, self.lin_qkvo.is_bf16(), &cache.temps);
        self.lin_qkvo.forward_slab_lhs(gpu, &xf.x, xh);
        self.lin_bc.forward_slab_lhs(gpu, &xf.x, &mut sv.bc);
        self.lin_f1.forward_slab_lhs(gpu, &xf.x, &mut sv.flow);
        drop(xf);
        let mut fpre_t = sv
            .fpre
            .is_none()
            .then(|| cache.temps.get::<f32>(gpu, &[rows, d]));
        let fpre = sv.fpre.or_scratch(fpre_t.as_deref_mut());
        self.lin_f2.forward_shared(gpu, &sv.flow, fpre);

        let mut g = cache.temps.get::<f32>(gpu, &[rows, d]);
        self.decay(&k, xh, fpre, Some(&mut sv.invn), &mut g);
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
        let mut hc = HcBuf::new(gpu, &cache.temps, rows, d, self.lin_out.is_bf16());
        // The chunk states the readout reads, when the frame leaves them out.
        let dl = s.saved_states();
        let states_t = (dl > 0 && sv.states.is_none()).then(|| cache.temps.get_chunk::<f32>(gpu, &[dl]));
        let proj = KronProj {
            xh,
            invn: &sv.invn,
            g: &g,
            bc: &sv.bc,
        };
        let r = Recurrence {
            states: KronStates {
                entry: sv.s_entry.as_ref(),
                chunks: sv.states.as_ref().or(states_t.as_deref()),
            },
            fin: fin.as_ref(),
            mats: sv.mats.or_scratch(sc.mats.as_deref_mut()),
            tinv: sv.tinv.or_scratch(sc.tinv.as_deref_mut()),
            u: &mut sv.u,
            p: &mut sv.p,
            ytil: &mut sv.ytil,
            hc: &mut hc,
        };
        self.recurrence(&k, proj, r, cache);
        drop((g, states_t));
        if self.carry {
            self.carry_state = fin;
        }

        out.reshape_to(&[rows, d]);
        self.lin_out.forward_slab_lhs(gpu, &hc.slab(gpu), out);
        drop(hc);
        out.reshape_to(&[batch, t, d]);
    }
}
