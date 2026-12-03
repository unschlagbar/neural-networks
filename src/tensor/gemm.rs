//! Hand-written single-precision GEMM.

use rayon::prelude::*;

use super::Tensor;

/// Smallest product (`m·k·n`) worth splitting across threads.
const PAR_MIN: usize = 1 << 18;

/// Rows of C per task, or `None` when the product stays on the calling thread.
fn row_split(m: usize, k: usize, n: usize) -> Option<usize> {
    let threads = rayon::current_num_threads();
    if threads < 2 || m * k * n < PAR_MIN || m < 2 * MR * threads {
        return None;
    }
    Some(m.div_ceil(threads).next_multiple_of(MR))
}

/// C(M×N) = A·B + beta·C, all row-major. A is M×K, B is K×N.
pub fn gemm_nn(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32], beta: f32) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    let threads = rayon::current_num_threads();
    if let Some(rows) = row_split(m, k, n) {
        c.par_chunks_mut(rows * n)
            .zip(a.par_chunks(rows * k))
            .for_each(|(cc, ac)| nn_serial(cc.len() / n, k, n, ac, b, cc, beta));
    } else if threads > 1 && m * k * n >= PAR_MIN && k >= 2 * threads {
        let per = k.div_ceil(threads);
        let partial = (0..k.div_ceil(per))
            .into_par_iter()
            .map(|s| {
                let (p0, p1) = (s * per, ((s + 1) * per).min(k));
                let mut acc = vec![0.0; m * n];
                let mut a_slab = Vec::with_capacity(m * (p1 - p0));
                for i in 0..m {
                    a_slab.extend_from_slice(&a[i * k + p0..i * k + p1]);
                }
                nn_serial(m, p1 - p0, n, &a_slab, &b[p0 * n..p1 * n], &mut acc, 0.0);
                acc
            })
            .reduce_with(|mut x, y| {
                x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                x
            })
            .unwrap();
        scale_beta(c, beta);
        c.iter_mut().zip(&partial).for_each(|(c, p)| *c += p);
    } else {
        nn_serial(m, k, n, a, b, c, beta);
    }
}

/// C(M×N) = A·Bᵀ + beta·C. A is M×K, B is N×K (i.e. Bᵀ is K×N).
pub fn gemm_nt(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32], beta: f32) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(c.len(), m * n);
    match row_split(m, k, n) {
        Some(rows) => c
            .par_chunks_mut(rows * n)
            .zip(a.par_chunks(rows * k))
            .for_each(|(cc, ac)| nt_serial(cc.len() / n, k, n, ac, b, cc, beta)),
        None => nt_serial(m, k, n, a, b, c, beta),
    }
}

/// C(M×N) = Aᵀ·B + beta·C. A is K×M, B is K×N.
pub fn gemm_tn(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32], beta: f32) {
    debug_assert_eq!(a.len(), k * m);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    match row_split(m, k, n) {
        Some(rows) => c
            .par_chunks_mut(rows * n)
            .enumerate()
            .for_each(|(t, cc)| tn_rows(t * rows, cc.len() / n, m, k, n, a, b, cc, beta)),
        None => tn_rows(0, m, m, k, n, a, b, c, beta),
    }
}

/// Number of C rows a micro-kernel updates together. Each B row loaded from
/// memory is reused across `MR` output rows, cutting weight-matrix bandwidth by
/// `MR×`. The contiguous inner `n` loop auto-vectorizes, and algebraic ops let
/// it contract to FMA; an explicit register tile makes LLVM spill the accumulators.
const MR: usize = 4;

#[inline]
fn scale_beta(c: &mut [f32], beta: f32) {
    if beta == 0.0 {
        c.iter_mut().for_each(|x| *x = 0.0);
    } else if beta != 1.0 {
        c.iter_mut().for_each(|x| *x *= beta);
    }
}

/// Single-threaded `gemm_nn`.
fn nn_serial(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32], beta: f32) {
    scale_beta(c, beta);

    let mut i = 0;
    while i + MR <= m {
        // Disjoint mutable slices for the MR accumulator rows, held across the k loop.
        let (r0, rest) = c[i * n..(i + MR) * n].split_at_mut(n);
        let (r1, rest) = rest.split_at_mut(n);
        let (r2, r3) = rest.split_at_mut(n);
        for p in 0..k {
            let brow = &b[p * n..p * n + n];
            let a0 = a[i * k + p];
            let a1 = a[(i + 1) * k + p];
            let a2 = a[(i + 2) * k + p];
            let a3 = a[(i + 3) * k + p];
            for j in 0..n {
                let bj = brow[j];
                r0[j] = a0.algebraic_mul(bj).algebraic_add(r0[j]);
                r1[j] = a1.algebraic_mul(bj).algebraic_add(r1[j]);
                r2[j] = a2.algebraic_mul(bj).algebraic_add(r2[j]);
                r3[j] = a3.algebraic_mul(bj).algebraic_add(r3[j]);
            }
        }
        i += MR;
    }
    // Remainder rows (M not a multiple of MR).
    while i < m {
        vec_mat_acc(&a[i * k..(i + 1) * k], b, &mut c[i * n..(i + 1) * n]);
        i += 1;
    }
}

/// `acc += x · W` for one row `x` (`[k]`) and `W` (`[k, n]`). Four weight rows
/// per pass over `acc`, so its L1 traffic is a quarter of the weight stream's.
pub fn vec_mat_acc(x: &[f32], w: &[f32], acc: &mut [f32]) {
    let n = acc.len();
    debug_assert_eq!(w.len(), x.len() * n);
    let mut xs = x.chunks_exact(4);
    let mut ws = w.chunks_exact(4 * n);
    for (x4, w4) in (&mut xs).zip(&mut ws) {
        let (w0, rest) = w4.split_at(n);
        let (w1, rest) = rest.split_at(n);
        let (w2, w3) = rest.split_at(n);
        let (a0, a1, a2, a3) = (x4[0], x4[1], x4[2], x4[3]);
        for ((((o, &b0), &b1), &b2), &b3) in acc.iter_mut().zip(w0).zip(w1).zip(w2).zip(w3) {
            let s = a0.algebraic_mul(b0).algebraic_add(a1.algebraic_mul(b1));
            let t = a2.algebraic_mul(b2).algebraic_add(a3.algebraic_mul(b3));
            *o = o.algebraic_add(s.algebraic_add(t));
        }
    }
    for (&a, wr) in xs.remainder().iter().zip(ws.remainder().chunks_exact(n)) {
        for (o, &b) in acc.iter_mut().zip(wr) {
            *o = a.algebraic_mul(b).algebraic_add(*o);
        }
    }
}

/// Single-threaded `gemm_nt`.
fn nt_serial(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32], beta: f32) {
    let mut i = 0;
    while i + MR <= m {
        let a0 = &a[i * k..i * k + k];
        let a1 = &a[(i + 1) * k..(i + 1) * k + k];
        let a2 = &a[(i + 2) * k..(i + 2) * k + k];
        let a3 = &a[(i + 3) * k..(i + 3) * k + k];
        for j in 0..n {
            let brow = &b[j * k..j * k + k];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
            for p in 0..k {
                let bp = brow[p];
                s0 = a0[p].algebraic_mul(bp).algebraic_add(s0);
                s1 = a1[p].algebraic_mul(bp).algebraic_add(s1);
                s2 = a2[p].algebraic_mul(bp).algebraic_add(s2);
                s3 = a3[p].algebraic_mul(bp).algebraic_add(s3);
            }
            for (r, s) in [s0, s1, s2, s3].into_iter().enumerate() {
                let idx = (i + r) * n + j;
                c[idx] = if beta == 0.0 { s } else { beta * c[idx] + s };
            }
        }
        i += MR;
    }
    while i < m {
        let arow = &a[i * k..i * k + k];
        for j in 0..n {
            let brow = &b[j * k..j * k + k];
            let acc = super::dot(arow, brow);
            let idx = i * n + j;
            c[idx] = if beta == 0.0 {
                acc
            } else {
                beta * c[idx] + acc
            };
        }
        i += 1;
    }
}

/// Rows `i0..i0 + rows` of `gemm_tn`, written to `c` (those rows only).
#[allow(clippy::too_many_arguments)]
fn tn_rows(
    i0: usize,
    rows: usize,
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    beta: f32,
) {
    scale_beta(c, beta);

    let mut i = 0;
    while i + MR <= rows {
        let (r0, rest) = c[i * n..(i + MR) * n].split_at_mut(n);
        let (r1, rest) = rest.split_at_mut(n);
        let (r2, r3) = rest.split_at_mut(n);
        for p in 0..k {
            let brow = &b[p * n..p * n + n];
            let arow = &a[p * m + i0 + i..p * m + i0 + i + MR];
            let (a0, a1, a2, a3) = (arow[0], arow[1], arow[2], arow[3]);
            for j in 0..n {
                let bj = brow[j];
                r0[j] = a0.algebraic_mul(bj).algebraic_add(r0[j]);
                r1[j] = a1.algebraic_mul(bj).algebraic_add(r1[j]);
                r2[j] = a2.algebraic_mul(bj).algebraic_add(r2[j]);
                r3[j] = a3.algebraic_mul(bj).algebraic_add(r3[j]);
            }
        }
        i += MR;
    }
    while i < rows {
        let crow = &mut c[i * n..i * n + n];
        for p in 0..k {
            let akm = a[p * m + i0 + i];
            let brow = &b[p * n..p * n + n];
            for j in 0..n {
                crow[j] = akm.algebraic_mul(brow[j]).algebraic_add(crow[j]);
            }
        }
        i += 1;
    }
}

/// Transpose a row-major `rows×cols` matrix into `dst` (`cols×rows`).
/// Blocked to keep the strided writes cache-friendly.
pub fn transpose(rows: usize, cols: usize, src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert_eq!(dst.len(), rows * cols);
    const TILE: usize = 32;
    let mut i0 = 0;
    while i0 < rows {
        let i1 = (i0 + TILE).min(rows);
        let mut j0 = 0;
        while j0 < cols {
            let j1 = (j0 + TILE).min(cols);
            for i in i0..i1 {
                for j in j0..j1 {
                    dst[j * rows + i] = src[i * cols + j];
                }
            }
            j0 += TILE;
        }
        i0 += TILE;
    }
}

// Tensor-level convenience wrappers (fresh allocation)

/// Y = A · B for 2D tensors A(M×K), B(K×N).
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    let (m, ka) = (a.rows(), a.cols());
    let (kb, n) = (b.rows(), b.cols());
    assert_eq!(ka, kb, "matmul: inner dims {ka} != {kb}");
    let mut out = Tensor::zeros(&[m, n]);
    gemm_nn(m, ka, n, &a.data, &b.data, &mut out.data, 0.0);
    out
}

/// Y = A · Bᵀ for 2D tensors A(M×K), B(N×K).
pub fn matmul_nt(a: &Tensor, b: &Tensor) -> Tensor {
    let (m, ka) = (a.rows(), a.cols());
    let (n, kb) = (b.rows(), b.cols());
    assert_eq!(ka, kb, "matmul_nt: inner dims {ka} != {kb}");
    let mut out = Tensor::zeros(&[m, n]);
    gemm_nt(m, ka, n, &a.data, &b.data, &mut out.data, 0.0);
    out
}

/// Y = Aᵀ · B for 2D tensors A(K×M), B(K×N).
pub fn matmul_tn(a: &Tensor, b: &Tensor) -> Tensor {
    let (ka, m) = (a.rows(), a.cols());
    let (kb, n) = (b.rows(), b.cols());
    assert_eq!(ka, kb, "matmul_tn: outer dims {ka} != {kb}");
    let mut out = Tensor::zeros(&[m, n]);
    gemm_tn(m, ka, n, &a.data, &b.data, &mut out.data, 0.0);
    out
}

#[cfg(test)]
#[path = "../tests/tensor/gemm.rs"]
mod tests;
