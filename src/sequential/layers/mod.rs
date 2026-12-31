use iron_oxide::collections::Matrix;

pub mod causal_conv1d;
pub mod dropout;
pub mod embedding;
pub mod linear;
pub mod linear_nb;
pub mod lstm;
pub mod rms_norm;
pub mod silu_dense;
pub mod slstm;
pub mod soft_cap;
pub mod softmax;
pub mod swiglu;

/// How many backward steps of (xh, gate-delta) outer products are buffered
/// before being folded into the grad matrices. Amortizes the grad-matrix
/// read-modify-write traffic 1/GRAD_BLOCK; any leftover partial block is
/// flushed at the window-end hooks (accumulate_init_grad / reset_bptt_state)
pub const GRAD_BLOCK: usize = 16;

/// The layers' in-place vector kernels.
pub trait SliceOps {
    fn add_in_place(&mut self, y: &[f32]);
    fn outer_acc_block(&mut self, xh: &[f32], d: &[f32], n: usize, r: usize, h: usize);
}

impl SliceOps for [f32] {
    /// `self += y`.
    fn add_in_place(&mut self, y: &[f32]) {
        debug_assert_eq!(self.len(), y.len());
        self.iter_mut().zip(y).for_each(|(x, &y)| *x = x.algebraic_add(y));
    }

    /// `self += Σ_b xh_b ⊗ d_b` over the n pending steps. One gate at a time: the
    /// pending delta rows (≤ GRAD_BLOCK·h floats) stay cache-resident while `self` is
    /// streamed exactly once. Four steps per sweep — same shape as `MatrixOps::matvec_acc`:
    /// four independent multiply-add streams, exact-length zips, no bounds checks.
    fn outer_acc_block(&mut self, xh: &[f32], d: &[f32], n: usize, r: usize, h: usize) {
        let gw = self;
        for i in 0..r {
            let gw_r = &mut gw[i * h..i * h + h];
            let mut b = 0;
            while b + 4 <= n {
                let x0 = xh[b * r + i];
                let x1 = xh[(b + 1) * r + i];
                let x2 = xh[(b + 2) * r + i];
                let x3 = xh[(b + 3) * r + i];
                let d0 = &d[b * h..(b + 1) * h];
                let d1 = &d[(b + 1) * h..(b + 2) * h];
                let d2 = &d[(b + 2) * h..(b + 3) * h];
                let d3 = &d[(b + 3) * h..(b + 4) * h];
                for ((((g, &a), &bb), &c), &e) in gw_r.iter_mut().zip(d0).zip(d1).zip(d2).zip(d3) {
                    *g = g
                        .algebraic_add(x0.algebraic_mul(a))
                        .algebraic_add(x1.algebraic_mul(bb))
                        .algebraic_add(x2.algebraic_mul(c))
                        .algebraic_add(x3.algebraic_mul(e));
                }
                b += 4;
            }
            while b < n {
                let xi = xh[b * r + i];
                let db = &d[b * h..(b + 1) * h];
                for (g, &v) in gw_r.iter_mut().zip(db) {
                    *g = g.algebraic_add(xi.algebraic_mul(v));
                }
                b += 1;
            }
        }
    }
}

/// The layers' matrix-vector kernels on a row-major `[rows, cols]` matrix.
pub trait MatrixOps {
    fn matvec_acc(&self, x: &[f32], out: &mut [f32]);
    fn matvec_into(&self, x: &[f32], out: &mut [f32]);
    fn add_outer(&mut self, x: &[f32], d: &[f32]);
}

impl MatrixOps for Matrix {
    /// `out += selfᵀ x`, four input rows per sweep. Processing 4 rows per pass over
    /// `out` quarters the out load/store traffic and gives the backend four
    /// independent FMA streams; the zips are exact-length so no bounds checks.
    #[inline]
    fn matvec_acc(&self, x: &[f32], out: &mut [f32]) {
        let w = self;
        debug_assert_eq!(w.rows(), x.len());
        debug_assert_eq!(w.cols(), out.len());
        let rows = x.as_chunks::<4>();
        let mut i = 0;
        for x4 in rows.0 {
            let (r0, r1, r2, r3) = (&w[i], &w[i + 1], &w[i + 2], &w[i + 3]);
            for ((((o, &a), &b), &c), &e) in out.iter_mut().zip(r0).zip(r1).zip(r2).zip(r3) {
                *o = o
                    .algebraic_add(x4[0].algebraic_mul(a))
                    .algebraic_add(x4[1].algebraic_mul(b))
                    .algebraic_add(x4[2].algebraic_mul(c))
                    .algebraic_add(x4[3].algebraic_mul(e));
            }
            i += 4;
        }
        for &xi in rows.1 {
            for (o, &wv) in out.iter_mut().zip(&w[i]) {
                *o = o.algebraic_add(xi.algebraic_mul(wv));
            }
            i += 1;
        }
    }

    /// `out = selfᵀ x` (see [`matvec_acc`](Self::matvec_acc)).
    #[inline]
    fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        self.matvec_acc(x, out);
    }

    /// `self += x ⊗ d`, with `self` `[x.len(), d.len()]`.
    fn add_outer(&mut self, x: &[f32], d: &[f32]) {
        debug_assert_eq!(self.rows(), x.len());
        debug_assert_eq!(self.cols(), d.len());
        for (row, &xi) in self.as_slice_mut().chunks_exact_mut(d.len()).zip(x) {
            for (gv, &dv) in row.iter_mut().zip(d) {
                *gv = gv.algebraic_add(xi.algebraic_mul(dv));
            }
        }
    }
}
