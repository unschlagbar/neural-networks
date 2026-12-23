//! Fused mLSTM backward.

use super::MlstmKernels;
use cudarc::driver::PushKernelArg;

use crate::gpu::ops::*;

use crate::gpu::ops::{push_slab, push_slab_ref};

use super::fused::{MLSTM_KT, MLSTM_VT, MlstmFused, MlstmShape, SCAN_THREADS};
use super::fused_state::MlstmDState;
use crate::gpu::GTensor;

impl MlstmKernels<'_> {
    /// Chunkwise backward: `mlstm_bw_dqn` → `mlstm_bw_dC_scan` → `mlstm_bw_parallel` — the mirror of [`Self::fused_fw`], launch for launch.
    /// Returns the BPTT state leaving the first chunk, or `None` for a
    /// [stateless](MlstmFused::stateless) cache, which has no scan and no such state.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_bw(
        &self,
        sv: &MlstmFused,
        xh: &SlabBuf,
        gates: &GTensor<f32>,
        dxh: &mut SlabBuf,
        d_ytil: &GTensor<f32>, // [BH, T, dhv]
        carry_in: Option<MlstmDState>,
        // Buffers for the outgoing state when `carry_in` brings none.
        spare: Option<MlstmDState>,
        // `[N, 2·heads]`, written in full by `mlstm_bw_parallel`.
        dgates: &mut GTensor<f32>,
        // dqn as `Self::headnorm_ogate_bwd` wrote it; `None` computes it here.
        dqn_done: Option<&GTensor<f32>>,
        cache: &crate::gpu::temp::TempCache,
        st: MlstmShape,
    ) -> Option<MlstmDState> {
        let (bh, t, dqk, dhv) = (st.batch * st.heads, st.t, st.dqk, st.dhv);
        let (l, nc) = (sv.l, sv.nc);
        let h_i = st.heads as i32;
        let (t_i, l_i, nc_i, dqk_i, dhv_i) =
            (t as i32, l as i32, nc as i32, dqk as i32, dhv as i32);
        let stateless = sv.stateless;
        assert!(
            !stateless || carry_in.is_none(),
            "fused mLSTM: BPTT carry into a stateless cache"
        );

        // dcst, its bf16 copy and dnst share one chunk slot.
        let dstates = [bh, nc + 1, dhv, dqk];
        let n_dstates: usize = dstates.iter().product();
        let dn_at = crate::gpu::TempCache::with_bf16_mirror(n_dstates).next_multiple_of(4);
        let dtmp =
            (!stateless).then(|| cache.get_chunk::<f32>(self.gpu, &[dn_at + bh * (nc + 1) * dqk]));
        let mut dbufs = dtmp.as_ref().map(|dtmp| {
            let mirror = crate::gpu::TempCache::bf16_mirror_at(n_dstates);
            let at = self.dev_addr(dtmp) + mirror as u64 * 4;
            (
                GTensor::view(self.gpu, &dtmp.buf, 0, &dstates),
                GTensor::<u16>::view_at(self.gpu, at, &dstates),
                GTensor::view(self.gpu, &dtmp.buf, dn_at, &[bh, nc + 1, dqk]),
            )
        });
        let carry_i = carry_in.is_some() as i32;
        if let (Some(dst), Some((dcst, _, dnst))) = (&carry_in, &mut dbufs) {
            self.state_slot_copy_n(
                &mut [(&dst.dc, dcst, dhv * dqk), (&dst.dn, dnst, dqk)],
                bh,
                nc + 1,
                nc,
                false,
            );
        }

        let mut dqnv_tmp = dqn_done
            .is_none()
            .then(|| cache.get_small::<f32>(self.gpu, &[bh, t]));
        if let Some(dqnv) = dqnv_tmp.as_deref_mut() {
            let n = bh * t;
            let (n_i, dhv_only) = (n as i32, dhv as i32);
            let f = self.gpu.kernels.get("mlstm_bw_dqn");
            let mut lb = self.gpu.stream.launch_builder(&f);
            lb.arg(&d_ytil.buf);
            push_slab_ref!(lb, sv.ytil);
            lb.arg(&sv.psiv.buf)
                .arg(&sv.qnv.buf)
                .arg(&sv.msv.buf)
                .arg(&mut dqnv.buf)
                .arg(&n_i)
                .arg(&t_i)
                .arg(&dhv_only)
                .arg(&h_i);
            // One warp per timestep.
            let warps = SCAN_THREADS as usize / 32;
            unsafe {
                lb.launch(Self::fused_cfg(
                    (n.div_ceil(warps) as u32, 1, 1),
                    SCAN_THREADS,
                    0,
                ))
            }
            .expect("mlstm_bw_dqn");
        }
        let dqnv: &GTensor<f32> = match (dqn_done, dqnv_tmp.as_deref()) {
            (Some(d), _) => d,
            (None, Some(d)) => d,
            (None, None) => unreachable!("dqnv_tmp exists exactly when dqn_done is None"),
        };
        assert_eq!(dqnv.len(), bh * t, "mlstm_fused_bw: dqnv size");

        // Every chunk's contribution to the BPTT state and the recurrence over them.
        if let Some((dcst, dcstb, dnst)) = &mut dbufs {
            let (f, cfg) = self.dc_scan_kernel("mlstm_bw_dC_scan", st, l);
            let mut lb = self.gpu.stream.launch_builder(&f);
            push_slab_ref!(lb, *xh);
            lb.arg(&d_ytil.buf)
                .arg(&sv.psiv.buf)
                .arg(&dqnv.buf)
                .arg(&sv.fcb.buf)
                .arg(&sv.mst.buf)
                .arg(&sv.msv.buf)
                .arg(&sv.gvec.buf)
                .arg(&mut dcst.buf)
                .arg(&mut dnst.buf)
                .arg(&mut dcstb.buf)
                .arg(&t_i)
                .arg(&l_i)
                .arg(&nc_i)
                .arg(&dqk_i)
                .arg(&dhv_i)
                .arg(&carry_i)
                .arg(&h_i);
            unsafe { lb.launch(cfg) }.expect("mlstm_bw_dC_scan");
        }
        // Null for a stateless call: its one chunk enters and leaves with a zero state.
        let [cstb_p, nst_p, dcstb_p, dnst_p] = match &dbufs {
            Some((_, dcstb, dnst)) => [
                self.dev_addr(sv.cstb()),
                self.dev_addr(&sv.nst),
                self.dev_addr(dcstb),
                self.dev_addr(dnst),
            ],
            None => [0u64; 4],
        };

        let n = st.batch * t;
        debug_assert_eq!(
            dxh.dims(),
            [n, st.heads * (2 * dqk + 2 * dhv)],
            "mlstm_fused_bw — dq‖dk‖dv‖do shape"
        );
        debug_assert_eq!(
            dgates.dims(),
            [n, 2 * st.heads],
            "mlstm_fused_bw — dgates shape"
        );

        let par_threads = Self::parallel_threads(Self::bw_parallel_warps(l, dqk, dhv));
        let (f, smem) = self.fused_kernel_spec(
            "mlstm_bw_parallel",
            Self::fused_smem("bw_parallel", l, dqk, dhv),
            crate::gpu::kernels::MlstmSpec {
                l,
                dqk,
                dhv,
                h: st.heads,
                threads: par_threads,
                kt: MLSTM_KT,
                vt: MLSTM_VT,
            },
        );
        let mut lb = self.gpu.stream.launch_builder(&f);
        push_slab_ref!(lb, *xh);
        lb.arg(&gates.buf)
            .arg(&sv.fcb.buf)
            .arg(&cstb_p)
            .arg(&nst_p)
            .arg(&sv.mst.buf)
            .arg(&dcstb_p)
            .arg(&dnst_p)
            .arg(&d_ytil.buf)
            .arg(&sv.psiv.buf)
            .arg(&dqnv.buf)
            .arg(&sv.msv.buf);
        push_slab!(lb, *dxh);
        lb.arg(&mut dgates.buf)
            .arg(&t_i)
            .arg(&l_i)
            .arg(&nc_i)
            .arg(&dqk_i)
            .arg(&dhv_i)
            .arg(&carry_i)
            .arg(&h_i);
        unsafe {
            lb.launch(Self::fused_cfg(
                (nc as u32, bh as u32, 1),
                par_threads,
                smem,
            ))
        }
        .expect("mlstm_bw_parallel");

        let (dcst, _, dnst) = dbufs?;
        let (prev_dc, prev_dn) = match carry_in.or(spare) {
            Some(d) => (Some(d.dc), Some(d.dn)),
            None => (None, None),
        };

        let fresh = |t: Option<GTensor<f32>>, len: usize| match t {
            Some(mut t) if t.capacity() >= len => {
                t.shrink_to(&[len]);
                t
            }
            _ => GTensor::uninit(self.gpu, &[len]),
        };
        let (mut dc, mut dn) = (fresh(prev_dc, bh * dhv * dqk), fresh(prev_dn, bh * dqk));
        self.state_slot_copy_n(
            &mut [(&dcst, &mut dc, dhv * dqk), (&dnst, &mut dn, dqk)],
            bh,
            nc + 1,
            0,
            true,
        );
        drop(dtmp);
        Some(MlstmDState { dc, dn })
    }
}
