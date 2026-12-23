//! Fused mLSTM chunk states: carried state, slot copies and the state rebuild.

use super::MlstmKernels;
use cudarc::driver::PushKernelArg;

use crate::gpu::ops::push_slab_ref;

use crate::gpu::ops::*;

use super::fused::{GATES_THREADS, MlstmFused, MlstmShape};
use crate::gpu::GTensor;

/// Chunkwise forward: `mlstm_fw_gates` → `mlstm_fw_dC_scan` → `mlstm_fw_parallel`.
#[allow(clippy::too_many_arguments)]
/// The recurrent state entering a chunked mLSTM call: `C`, `n`, `m` for every
/// `(batch, head)`, laid out exactly as one slice of `MlstmFused`'s `cst`/`nst`/`mst`.
pub struct MlstmState {
    pub c: GTensor<f32>, // [BH, dhv, dqk]
    pub n: GTensor<f32>, // [BH, dqk]
    pub m: GTensor<f32>, // [BH]
}

/// The BPTT state crossing a chunk border in the backward direction: the gradient wrt
/// the recurrent state entering the chunk to the right.
pub struct MlstmDState {
    pub dc: GTensor<f32>, // [BH, dhv, dqk]
    pub dn: GTensor<f32>, // [BH, dqk]
}

impl MlstmKernels<'_> {
    pub(crate) fn dev_addr<T>(&self, t: &GTensor<T>) -> u64 {
        use cudarc::driver::DevicePtr;
        t.buf.device_ptr(&self.gpu.stream).0
    }

    /// One launch for the whole `[BH, stride]` <-> `[BH, slots, stride]` slot copy.
    pub(crate) fn state_slot_copy(
        &self,
        src: &GTensor<f32>,
        dst: &mut GTensor<f32>,
        bh: usize,
        slots: usize,
        idx: usize,
        stride: usize,
        gather: bool,
    ) {
        let n = bh * stride;
        let f = self.gpu.kernels.get("state_slot_copy");
        let (bh_i, slots_i, idx_i, stride_i, g_i) = (
            bh as i32,
            slots as i32,
            idx as i32,
            stride as i32,
            i32::from(gather),
        );
        let mut b = self.gpu.stream.launch_builder(&f);
        b.arg(&src.buf)
            .arg(&mut dst.buf)
            .arg(&bh_i)
            .arg(&slots_i)
            .arg(&idx_i)
            .arg(&stride_i)
            .arg(&g_i);
        unsafe { b.launch(self.gpu.elem_cfg(n as u32)) }.expect("state_slot_copy");
    }

    /// [`Self::state_slot_copy`] of up to three `(src, dst, stride)` states that share `bh`,
    /// `slots` and `idx`, in one launch.
    pub(crate) fn state_slot_copy_n(
        &self,
        parts: &mut [(&GTensor<f32>, &mut GTensor<f32>, usize)],
        bh: usize,
        slots: usize,
        idx: usize,
        gather: bool,
    ) {
        use cudarc::driver::DevicePtrMut;
        assert!(
            (1..=3).contains(&parts.len()),
            "state_slot_copy_n: 1 to 3 parts"
        );
        let mut ptr = [(0u64, 0u64, 0i32); 3];
        let mut total = 0;
        for (p, (src, dst, stride)) in ptr.iter_mut().zip(parts.iter_mut()) {
            let flat = bh * *stride;
            assert!(
                dst.capacity() >= if gather { flat } else { flat * slots },
                "state_slot_copy_n: dst"
            );
            *p = (
                self.gpu.rms().addr_or_null(Some(*src)),
                dst.buf.device_ptr_mut(&self.gpu.stream).0,
                *stride as i32,
            );
            total += flat;
        }
        let f = self.gpu.kernels.get("state_slot_copy3");
        let (bh_i, slots_i, idx_i, g_i) = (bh as i32, slots as i32, idx as i32, i32::from(gather));
        let mut b = self.gpu.stream.launch_builder(&f);
        for (src, dst, stride) in &ptr {
            b.arg(src).arg(dst).arg(stride);
        }
        b.arg(&bh_i).arg(&slots_i).arg(&idx_i).arg(&g_i);
        unsafe { b.launch(self.gpu.elem_cfg(total as u32)) }.expect("state_slot_copy3");
    }

    /// Seed slot 0 of a `[BH, NC+1, ...]` chunk-state array from a `[BH, ...]` state.
    ///
    /// `bh`'s slot 0 lives at `bh * slots * stride`.
    pub(crate) fn seed_state_slot0(
        &self,
        src: &GTensor<f32>,
        dst: &mut GTensor<f32>,
        bh: usize,
        slots: usize,
        stride: usize,
    ) {
        debug_assert_eq!(src.len(), bh * stride, "carry state: wrong source size");
        self.state_slot_copy(src, dst, bh, slots, 0, stride, false);
    }

    /// `mlstm_fw_gates` → `mlstm_fw_dC_scan`: every chunk state, from
    /// whatever slot 0 holds when `carry` is set and from zero otherwise. Without
    /// `states` (`cst`, `nst`, `cstb`) only the gate pass runs: a stateless call.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fw_states(
        &self,
        xh: &SlabBuf,
        gates: &GTensor<f32>,
        st: MlstmShape,
        l: usize,
        nc: usize,
        [mst, fcb, gvec]: [&mut GTensor<f32>; 3],
        states: Option<(&mut GTensor<f32>, &mut GTensor<f32>, &mut GTensor<u16>)>,
        avec: &mut GTensor<f32>,
        carry: bool,
    ) {
        let (bh, t, dqk, dhv) = (st.batch * st.heads, st.t, st.dqk, st.dhv);
        let h_i = st.heads as i32;
        let (t_i, l_i, nc_i, dqk_i, dhv_i) =
            (t as i32, l as i32, nc as i32, dqk as i32, dhv as i32);
        let carry_i = carry as i32;

        let f = self.gpu.kernels.get("mlstm_fw_gates");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&gates.buf)
            .arg(&mut fcb.buf)
            .arg(&mut avec.buf)
            .arg(&mut gvec.buf)
            .arg(&mut mst.buf)
            .arg(&t_i)
            .arg(&l_i)
            .arg(&nc_i)
            .arg(&carry_i)
            .arg(&h_i);
        let gates_threads = (nc.clamp(1, GATES_THREADS as usize / 32) * 32) as u32;
        unsafe {
            lb.launch(Self::fused_cfg(
                (bh as u32, 1, 1),
                gates_threads,
                (2 * nc * std::mem::size_of::<f32>()) as u32,
            ))
        }
        .expect("mlstm_fw_gates");

        let Some((cst, nst, cstb)) = states else {
            return;
        };
        // Every chunk's contribution and the recurrence over them, in one pass.
        let (f, cfg) = self.dc_scan_kernel("mlstm_fw_dC_scan", st, l);
        let mut lb = self.gpu.stream.launch_builder(&f);
        push_slab_ref!(lb, *xh);
        lb.arg(&avec.buf)
            .arg(&gvec.buf)
            .arg(&mut cst.buf)
            .arg(&mut nst.buf)
            .arg(&mut cstb.buf)
            .arg(&t_i)
            .arg(&l_i)
            .arg(&nc_i)
            .arg(&dqk_i)
            .arg(&dhv_i)
            .arg(&carry_i)
            .arg(&h_i);
        unsafe { lb.launch(cfg) }.expect("mlstm_fw_dC_scan");
    }

    /// Rebuild `cst` from `c0` for a cache carved without it, bit for bit what the forward
    /// wrote. Rewrites `nst`/`mst`/`fcb`/`gvec` with the values they already hold. Running
    /// with `CARRY` set whether or not the forward did is exact: `mst[0]` and the `nst`
    /// slot 0 are saved, and a zero `c0` scans to the same chunk states.
    pub fn fused_rebuild_states(
        &self,
        xh: &SlabBuf,
        gates: &GTensor<f32>,
        st: MlstmShape,
        sv: &mut MlstmFused,
        avec: &mut GTensor<f32>,
    ) {
        let (bh, dqk, dhv) = (st.batch * st.heads, st.dqk, st.dhv);
        let (l, nc) = (sv.l, sv.nc);
        assert_eq!(avec.len(), bh * nc * l, "fused mLSTM: avec shape");
        let MlstmFused {
            cst,
            cstb,
            nst,
            mst,
            fcb,
            gvec,
            c0,
            ..
        } = sv;
        let cst = cst.as_mut().expect("fused mLSTM: chunk states not bound");
        let cstb = cstb.as_mut().expect("fused mLSTM: chunk states not bound");
        let c0 = c0
            .as_ref()
            .expect("rebuild_states on a cache that keeps its states");
        self.seed_state_slot0(c0, cst, bh, nc + 1, dhv * dqk);
        self.fw_states(
            xh,
            gates,
            st,
            l,
            nc,
            [mst, fcb, gvec],
            Some((cst, nst, cstb)),
            avec,
            true,
        );
    }
}
