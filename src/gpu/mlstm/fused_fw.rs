//! Fused mLSTM forward.

use super::MlstmKernels;
use cudarc::driver::PushKernelArg;

use crate::gpu::ops::*;

use crate::gpu::ops::{push_slab, push_slab_ref};

use super::fused::{MLSTM_KT, MLSTM_VT, MlstmFused, MlstmShape};
use super::fused_state::MlstmState;
use crate::gpu::GTensor;

impl MlstmKernels<'_> {
    pub fn fused_fw(
        &self,
        xh: &SlabBuf,
        gates: &GTensor<f32>,
        l: usize,
        carry_in: Option<&MlstmState>,
        st: MlstmShape,
    ) -> MlstmFused {
        let mut out = MlstmFused::alloc(self.gpu, st, l);
        let mut avec = GTensor::uninit(self.gpu, &[st.bh(), out.nc, out.l]);
        self.fused_fw_into(xh, gates, carry_in, st, &mut out, &mut avec);
        out
    }

    /// [`Self::fused_fw`] into a cache the caller carved (see [`MlstmFused::carve`]), with
    /// its `[BH, NC, L]` scratch `avec` lent too — nothing is allocated.
    pub fn fused_fw_into(
        &self,
        xh: &SlabBuf,
        gates: &GTensor<f32>,
        // State this call continues from, or `None` to start the recurrence at zero.
        carry_in: Option<&MlstmState>,
        st: MlstmShape,
        out: &mut MlstmFused,
        avec: &mut GTensor<f32>,
    ) {
        let (bh, t, dqk, dhv) = (st.batch * st.heads, st.t, st.dqk, st.dhv);
        let (l, nc) = (out.l, out.nc);
        assert!(
            Self::fused_supported(l, dqk, dhv),
            "fused mLSTM: unsupported shape"
        );
        assert_eq!(nc, t.div_ceil(l), "fused mLSTM: cache carved for another T");
        assert_eq!(avec.len(), bh * nc * l, "fused mLSTM: avec shape");
        let h_i = st.heads as i32;
        let (t_i, l_i, nc_i, dqk_i, dhv_i) =
            (t as i32, l as i32, nc as i32, dqk as i32, dhv as i32);
        let MlstmFused {
            ytil,
            cst,
            cstb,
            nst,
            mst,
            fcb,
            gvec,
            msv,
            psiv,
            qnv,
            c0,
            stateless,
            ..
        } = out;
        let carry_i = carry_in.is_some() as i32;
        // Null for a stateless call, whose only chunk starts from zero and so never reads them.
        let (cstb_p, nst_p) = if *stateless {
            assert!(
                carry_in.is_none(),
                "fused mLSTM: carry into a stateless cache"
            );
            self.fw_states(xh, gates, st, l, nc, [mst, fcb, gvec], None, avec, false);
            (0u64, 0u64)
        } else {
            let cst = cst.as_mut().expect("fused mLSTM: chunk states not bound");
            if let Some(st) = carry_in {
                self.state_slot_copy_n(
                    &mut [
                        (&st.c, &mut *cst, dhv * dqk),
                        (&st.n, &mut *nst, dqk),
                        (&st.m, &mut *mst, 1),
                    ],
                    bh,
                    nc + 1,
                    0,
                    false,
                );
            }
            let cstb = cstb.as_mut().expect("fused mLSTM: chunk states not bound");
            let states = Some((&mut *cst, &mut *nst, &mut *cstb));
            self.fw_states(
                xh,
                gates,
                st,
                l,
                nc,
                [mst, fcb, gvec],
                states,
                avec,
                carry_in.is_some(),
            );
            if let Some(c0) = c0 {
                self.state_slot_copy(cst, c0, bh, nc + 1, 0, dhv * dqk, true);
            }
            (self.dev_addr(cstb), self.dev_addr(nst))
        };

        let par_threads = Self::parallel_threads(Self::fw_parallel_warps(l, dhv));
        let (f, smem) = self.fused_kernel_spec(
            "mlstm_fw_parallel",
            Self::fused_smem("fw_parallel", l, dqk, dhv),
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
            .arg(&fcb.buf)
            .arg(&cstb_p)
            .arg(&nst_p)
            .arg(&mst.buf);
        push_slab!(lb, *ytil);
        lb.arg(&mut msv.buf)
            .arg(&mut psiv.buf)
            .arg(&mut qnv.buf)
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
        .expect("mlstm_fw_parallel");
    }
}
