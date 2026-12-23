//! Per-step sLSTM kernels: the device counterpart of each inner step of `cpu::SLstm`, with all state resident across the T-loop.

use super::SlstmKernels;
use cudarc::driver::PushKernelArg;

use crate::gpu::ops::*;

use crate::gpu::ops::{push_slab, push_slab_ref};

use crate::gpu::GTensor;

/// Per-step saved tensors of one sLSTM forward step, consumed by the backward
/// step. Each is `[B, H]` (`xh` lives on the layer). Grouped so the layer can
/// hold a `Vec` of them across the T-loop.
pub struct SlstmStepSaved {
    pub c_prev: GTensor<f32>,
    pub n_prev: GTensor<f32>,
    pub zt: GTensor<f32>,
    pub ot: GTensor<f32>,
    pub i_prime: GTensor<f32>,
    pub f_prime: GTensor<f32>,
    pub c: GTensor<f32>,
    pub n: GTensor<f32>,
}

/// Saved forward tensors of a fused-gate sLSTM, each a `[B, T, H]` slab (indexed
/// `(b·T + t)·H + j`) rather than one small tensor per timestep.
pub struct SlstmSlabs {
    /// The cell and normalizer *entering* the sweep, `[B, H]` — the `t = 0`
    /// predecessor and nothing more.
    pub c_entry: SlabBuf,
    pub n_entry: SlabBuf,
    pub i_prime: SlabBuf,
    pub f_prime: SlabBuf,
    pub c: SlabBuf,
    pub n: SlabBuf,
    pub zt: SlabBuf,
    pub ot: SlabBuf,
    pub h_prev: SlabBuf,
}

impl SlstmSlabs {
    /// Device bytes this saved set holds, each slab at its real width. Diagnostic.
    pub fn retained_bytes(&self) -> usize {
        [
            &self.c_entry,
            &self.n_entry,
            &self.i_prime,
            &self.f_prime,
            &self.c,
            &self.n,
            &self.zt,
            &self.ot,
            &self.h_prev,
        ]
        .iter()
        .map(|t| t.retained_bytes())
        .sum()
    }
}

impl SlstmKernels<'_> {
    /// Build `xh = concat(x[:, t, :], h_state)` into `xh` (`[B, rows]`), reading the
    /// timestep-`t` slice of `x` (`[B, T, inp]`) and the recurrent state (`[B, H]`).
    pub fn concat_xh(
        &self,
        xh: &mut GTensor<f32>,
        x: &GTensor<f32>,
        h_state: &GTensor<f32>,
        t: usize,
    ) {
        let (b, rows) = (xh.rows(), xh.cols());
        let h = h_state.cols();
        let inp = rows - h;
        let big_t = x.shape[1];
        let br = b * rows;
        let (t_i, bigt_i, inp_i, h_i, br_i) =
            (t as i32, big_t as i32, inp as i32, h as i32, br as i32);
        let f = self.gpu.kernels.get("concat_xh");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut xh.buf)
            .arg(&x.buf)
            .arg(&h_state.buf)
            .arg(&t_i)
            .arg(&bigt_i)
            .arg(&inp_i)
            .arg(&h_i)
            .arg(&br_i);
        unsafe { lb.launch(self.gpu.elem_cfg(br as u32)) }.expect("concat_xh");
    }

    /// Split `dxh` (`[B, rows]`) into `dx[:, t, :]` (first `inp` cols) and `dh_bptt`
    /// (`[B, H]`, last `H` cols). `dx` is `[B, T, inp]`.
    pub fn split_dxh(
        &self,
        dxh: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        dh_bptt: &mut GTensor<f32>,
        t: usize,
    ) {
        let (b, rows) = (dxh.rows(), dxh.cols());
        let h = dh_bptt.cols();
        let inp = rows - h;
        let big_t = dx.shape[1];
        let br = b * rows;
        let (t_i, bigt_i, inp_i, h_i, br_i) =
            (t as i32, big_t as i32, inp as i32, h as i32, br as i32);
        let f = self.gpu.kernels.get("split_dxh");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&dxh.buf)
            .arg(&mut dx.buf)
            .arg(&mut dh_bptt.buf)
            .arg(&t_i)
            .arg(&bigt_i)
            .arg(&inp_i)
            .arg(&h_i)
            .arg(&br_i);
        unsafe { lb.launch(self.gpu.elem_cfg(br as u32)) }.expect("split_dxh");
    }

    /// One forward sLSTM step: advances `(c,n,m,h)_state` in place from the four gate
    /// pre-activations, fills `saved` for backward, and writes `out[:, t, :]`.
    #[allow(clippy::too_many_arguments)]
    pub fn cell_step(
        &self,
        zt_pre: &GTensor<f32>,
        it_pre: &GTensor<f32>,
        ft_pre: &GTensor<f32>,
        ot_pre: &GTensor<f32>,
        c_state: &mut GTensor<f32>,
        n_state: &mut GTensor<f32>,
        m_state: &mut GTensor<f32>,
        h_state: &mut GTensor<f32>,
        saved: &mut SlstmStepSaved,
        out: &mut GTensor<f32>,
        t: usize,
    ) {
        let (b, h) = (c_state.rows(), c_state.cols());
        let bh = b * h;
        let big_t = out.shape[1];
        let (t_i, bigt_i, h_i, bh_i) = (t as i32, big_t as i32, h as i32, bh as i32);
        let f = self.gpu.kernels.get("slstm_cell_step");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&zt_pre.buf)
            .arg(&it_pre.buf)
            .arg(&ft_pre.buf)
            .arg(&ot_pre.buf)
            .arg(&mut c_state.buf)
            .arg(&mut n_state.buf)
            .arg(&mut m_state.buf)
            .arg(&mut h_state.buf)
            .arg(&mut saved.c_prev.buf)
            .arg(&mut saved.n_prev.buf)
            .arg(&mut saved.zt.buf)
            .arg(&mut saved.ot.buf)
            .arg(&mut saved.i_prime.buf)
            .arg(&mut saved.f_prime.buf)
            .arg(&mut saved.c.buf)
            .arg(&mut saved.n.buf)
            .arg(&mut out.buf)
            .arg(&t_i)
            .arg(&bigt_i)
            .arg(&h_i)
            .arg(&bh_i);
        unsafe { lb.launch(self.gpu.elem_cfg(bh as u32)) }.expect("slstm_cell_step");
    }

    /// One backward sLSTM step: from `dy[:, t, :]` + the incoming BPTT channels,
    /// produce the four gate deltas (`dz,di,df,dob`) and update `dc_bptt`/`dn_bptt`
    /// in place for the earlier step. `dh_bptt` is read here (set by the later step's
    /// `Self::split_dxh`).
    #[allow(clippy::too_many_arguments)]
    pub fn cell_step_bwd(
        &self,
        dy: &GTensor<f32>,
        dh_bptt: &GTensor<f32>,
        saved: &SlstmStepSaved,
        ft_pre: &GTensor<f32>,
        dc_bptt: &mut GTensor<f32>,
        dn_bptt: &mut GTensor<f32>,
        dz: &mut GTensor<f32>,
        di: &mut GTensor<f32>,
        df: &mut GTensor<f32>,
        dob: &mut GTensor<f32>,
        t: usize,
    ) {
        let (b, h) = (dc_bptt.rows(), dc_bptt.cols());
        let bh = b * h;
        let big_t = dy.shape[1];
        let (t_i, bigt_i, h_i, bh_i) = (t as i32, big_t as i32, h as i32, bh as i32);
        let f = self.gpu.kernels.get("slstm_cell_step_bwd");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&dy.buf)
            .arg(&t_i)
            .arg(&bigt_i)
            .arg(&dh_bptt.buf)
            .arg(&saved.ot.buf)
            .arg(&saved.c.buf)
            .arg(&saved.n.buf)
            .arg(&saved.c_prev.buf)
            .arg(&saved.n_prev.buf)
            .arg(&saved.zt.buf)
            .arg(&saved.i_prime.buf)
            .arg(&saved.f_prime.buf)
            .arg(&ft_pre.buf)
            .arg(&mut dc_bptt.buf)
            .arg(&mut dn_bptt.buf)
            .arg(&mut dz.buf)
            .arg(&mut di.buf)
            .arg(&mut df.buf)
            .arg(&mut dob.buf)
            .arg(&h_i)
            .arg(&bh_i);
        unsafe { lb.launch(self.gpu.elem_cfg(bh as u32)) }.expect("slstm_cell_step_bwd");
    }

    /// Pack the four gate matrices `[rows, H]` into `wx [inp, 4H]` / `wh [H, 4H]` and
    /// the four biases into `bcat [4H]`. Two launches, once per forward.
    #[allow(clippy::too_many_arguments)]
    pub fn pack(
        &self,
        w: &[GTensor<f32>; 4],
        bias: &[GTensor<f32>; 4],
        wx: &mut GTensor<f32>,
        wh: &mut GTensor<f32>,
        bcat: &mut GTensor<f32>,
        inp: usize,
        h: usize,
    ) {
        let rows = inp + h;
        let (inp_i, h_i, rows_i) = (inp as i32, h as i32, rows as i32);
        let f = self.gpu.kernels.get("slstm_pack_w");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&w[0].buf)
            .arg(&w[1].buf)
            .arg(&w[2].buf)
            .arg(&w[3].buf)
            .arg(&mut wx.buf)
            .arg(&mut wh.buf)
            .arg(&inp_i)
            .arg(&h_i)
            .arg(&rows_i);
        unsafe { lb.launch(self.gpu.elem_cfg((rows * 4 * h) as u32)) }.expect("slstm_pack_w");

        let f = self.gpu.kernels.get("slstm_pack_b");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&bias[0].buf)
            .arg(&bias[1].buf)
            .arg(&bias[2].buf)
            .arg(&bias[3].buf)
            .arg(&mut bcat.buf)
            .arg(&h_i);
        unsafe { lb.launch(self.gpu.elem_cfg((4 * h) as u32)) }.expect("slstm_pack_b");
    }

    /// `dw[g] += ` the g-th column block of the fused `dwx` / `dwh` (the inverse of
    /// [`Self::pack`] for gradients — accumulating, so grads survive across windows).
    pub fn unpack_dw(
        &self,
        dwx: &GTensor<f32>,
        dwh: &GTensor<f32>,
        dw: &mut [GTensor<f32>; 4],
        inp: usize,
        h: usize,
    ) {
        let rows = inp + h;
        let (inp_i, h_i, rows_i) = (inp as i32, h as i32, rows as i32);
        let [dw0, dw1, dw2, dw3] = dw;
        let f = self.gpu.kernels.get("slstm_unpack_dw");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&dwx.buf)
            .arg(&dwh.buf)
            .arg(&mut dw0.buf)
            .arg(&mut dw1.buf)
            .arg(&mut dw2.buf)
            .arg(&mut dw3.buf)
            .arg(&inp_i)
            .arg(&h_i)
            .arg(&rows_i);
        unsafe { lb.launch(self.gpu.elem_cfg((rows * 4 * h) as u32)) }.expect("slstm_unpack_dw");
    }

    /// `db[g] += ` column sums of the g-th block of the fused gate deltas `dg [N, 4H]`.
    /// The sum over the N rows is a `ones[1, N] · dg` GEMM (cuBLAS reduces properly);
    /// the kernel only scatters the reduced `[4H]` row into the four bias grads.
    pub fn db_from_dg(
        &self,
        dg: &GTensor<f32>,
        ones: &GTensor<f32>,
        dbcat: &mut GTensor<f32>,
        db: &mut [GTensor<f32>; 4],
        h: usize,
    ) {
        self.gpu.matmul().nn_into(ones, dg, dbcat, 0.0);
        let h_i = h as i32;
        let [db0, db1, db2, db3] = db;
        let f = self.gpu.kernels.get("slstm_unpack_db");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&dbcat.buf)
            .arg(&mut db0.buf)
            .arg(&mut db1.buf)
            .arg(&mut db2.buf)
            .arg(&mut db3.buf)
            .arg(&h_i);
        unsafe { lb.launch(self.gpu.elem_cfg((4 * h) as u32)) }.expect("slstm_unpack_db");
    }

    /// One fused forward step: add the biases, advance `(c,n,m,h)_state`, fill the
    /// saved slabs at `t` and write `out[:, t, :]`. `g`'s forget block is left holding
    /// the biased forget pre-activation for backward.
    #[allow(clippy::too_many_arguments)]
    pub fn step_fused(
        &self,
        g: &mut GTensor<f32>,
        gh: &GTensor<f32>,
        bcat: &GTensor<f32>,
        c_state: &mut GTensor<f32>,
        n_state: &mut GTensor<f32>,
        m_state: &mut GTensor<f32>,
        h_state: &mut GTensor<f32>,
        h_narrow: &mut SlabBuf,
        slabs: &mut SlstmSlabs,
        out: &mut GTensor<f32>,
        t: usize,
        first: bool,
    ) {
        let (b, h) = (c_state.rows(), c_state.cols());
        let bh = b * h;
        let big_t = out.shape[1];
        let (t_i, bigt_i, h_i, bh_i) = (t as i32, big_t as i32, h as i32, bh as i32);
        let first_i = i32::from(first);
        let f = self.gpu.kernels.get("slstm_step_fused");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut g.buf).arg(&gh.buf).arg(&bcat.buf);
        push_slab!(lb, slabs.h_prev);
        lb.arg(&mut c_state.buf)
            .arg(&mut n_state.buf)
            .arg(&mut m_state.buf)
            .arg(&mut h_state.buf);
        push_slab!(lb, *h_narrow);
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
            .arg(&bigt_i)
            .arg(&h_i)
            .arg(&bh_i)
            .arg(&first_i);
        unsafe { lb.launch(self.gpu.elem_cfg(bh as u32)) }.expect("slstm_step_fused");
    }

    /// One fused backward step of the sLSTM cell.
    #[allow(clippy::too_many_arguments)]
    pub fn step_fused_bwd(
        &self,
        d_out: &GTensor<f32>,
        gates: &mut GTensor<f32>,
        d_gates_flat: &mut SlabBuf,
        d_h_recur: &GTensor<f32>,
        slabs: &SlstmSlabs,
        d_c_recur: &mut GTensor<f32>,
        d_n_recur: &mut GTensor<f32>,
        t: usize,
        reset: bool,
    ) {
        let (b, h) = (d_c_recur.rows(), d_c_recur.cols());
        let bh = b * h;
        let big_t = d_out.shape[1];
        let (t_i, bigt_i, h_i, bh_i) = (t as i32, big_t as i32, h as i32, bh as i32);
        let reset_i = i32::from(reset);
        let f = self.gpu.kernels.get("slstm_step_fused_bwd");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&d_out.buf).arg(&mut gates.buf);
        push_slab!(lb, *d_gates_flat);
        lb.arg(&d_h_recur.buf);
        push_slab_ref!(lb, slabs.ot);
        push_slab_ref!(lb, slabs.c);
        push_slab_ref!(lb, slabs.n);
        push_slab_ref!(lb, slabs.c_entry);
        push_slab_ref!(lb, slabs.n_entry);
        push_slab_ref!(lb, slabs.zt);
        push_slab_ref!(lb, slabs.i_prime);
        push_slab_ref!(lb, slabs.f_prime);
        lb.arg(&mut d_c_recur.buf)
            .arg(&mut d_n_recur.buf)
            .arg(&t_i)
            .arg(&bigt_i)
            .arg(&h_i)
            .arg(&bh_i)
            .arg(&reset_i);
        unsafe { lb.launch(self.gpu.elem_cfg(bh as u32)) }.expect("slstm_step_fused_bwd");
    }
}
