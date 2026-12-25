//! The step-by-step cells and blocks the CPU model is built from.

use std::io;

use rayon::prelude::*;

use crate::tensor::activation::Activation;
use crate::tensor::{FloatSlice, gemm::Gemm};

const EPS: f32 = 1e-6;

/// Group RMS norm over rows of features.
pub(super) trait RmsRows {
    /// `x / rms(x) · γ` over groups of `group` features, in place on every row.
    fn rms_norm(&mut self, gamma: &[f32], group: usize);
}

impl RmsRows for [f32] {
    fn rms_norm(&mut self, gamma: &[f32], group: usize) {
        for row in self.chunks_mut(gamma.len()) {
            for (g, chunk) in row.chunks_mut(group).enumerate() {
                let ss = chunk.sum_sq();
                let inv = 1.0 / (ss / group as f32 + EPS).sqrt();
                let gm = &gamma[g * group..(g + 1) * group];
                for (v, &w) in chunk.iter_mut().zip(gm) {
                    *v *= inv * w;
                }
            }
        }
    }
}

pub(super) struct Linear {
    pub(super) inp: usize,
    pub(super) out: usize,
    /// `[inp, out]`
    pub(super) w: Vec<f32>,
    pub(super) b: Vec<f32>,
}

/// Fewest weight rows a task of a single-row product takes.
const SLAB_MIN: usize = 16;
/// Below this many weights a product runs on the calling thread.
pub(super) const PAR_MIN: usize = 1 << 16;

impl Gemm {
    /// `y = x · W` for `x` `[m, k]` and `W` `[k, n]`, overwriting `y`, spread
    /// over threads once the product is large enough.
    pub(super) fn par_nn(self, x: &[f32], w: &[f32], y: &mut [f32]) {
        let Gemm { m: rows, k, n } = self;
        debug_assert_eq!(x.len(), rows * k);
        debug_assert_eq!(w.len(), k * n);
        debug_assert_eq!(y.len(), rows * n);
        if k * n < PAR_MIN {
            Gemm::new(rows, k, n).nn(x, w, y, 0.0);
        } else if rows == 1 {
            // One slab per thread: finer slabs for work stealing measured slower.
            let per = k.div_ceil(rayon::current_num_threads()).max(SLAB_MIN);
            let partial = x
                .par_chunks(per)
                .zip(w.par_chunks(per * n))
                .map(|(xs, ws)| {
                    let mut acc = vec![0.0; n];
                    Gemm::vec_mat_acc(xs, ws, &mut acc);
                    acc
                })
                .reduce_with(|mut a, b| {
                    a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                    a
                })
                .unwrap();
            y.copy_from_slice(&partial);
        } else {
            let per = rows.div_ceil(rayon::current_num_threads()).max(1);
            y.par_chunks_mut(per * n)
                .zip(x.par_chunks(per * k))
                .for_each(|(yc, xc)| Gemm::new(xc.len() / k, k, n).nn(xc, w, yc, 0.0));
        }
    }
}

impl Linear {
    /// `y = x · W + b` over `rows` rows.
    pub(super) fn forward(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        Gemm::new(rows, self.inp, self.out).par_nn(x, &self.w, y);
        for row in y.chunks_mut(self.out) {
            for (o, &b) in row.iter_mut().zip(&self.b) {
                *o += b;
            }
        }
    }
}

pub(super) struct SLstm {
    pub(super) h: usize,
    /// `[in, 4H]`, gates z, i, f, o as column blocks.
    pub(super) wx: Vec<f32>,
    /// `[H, 4H]`
    pub(super) whr: Vec<f32>,
    /// `[4H]`
    pub(super) b: Vec<f32>,
    pub(super) post_gamma: Vec<f32>,
}

pub(super) struct MLstm {
    pub(super) heads: usize,
    pub(super) dqk: usize,
    pub(super) dhv: usize,
    /// `→ q ‖ k/√dqk ‖ v ‖ o`
    pub(super) qkvo: Linear,
    /// `→ ĩ ‖ f̃`, one per head
    pub(super) gates: Linear,
    pub(super) out: Linear,
    /// head-wise norm scale `[d]`, groups of `dhv`
    pub(super) gamma: Vec<f32>,
}

/// KronLSTM (arXiv 2610.26834), the step-by-step twin of `gpu::kron`.
pub(crate) struct KronLstm {
    pub(super) heads: usize,
    pub(super) dh: usize,
    /// SiLU on q, k, v before their L2 norm (`gpu::kron::KronLstm::silu`).
    pub(super) silu: bool,
    /// `→ q ‖ k ‖ v ‖ o`
    pub(super) qkvo: Linear,
    /// `→ β ‖ c` logits, one per head
    pub(super) bc: Linear,
    /// The decay's low-rank pair, `f2(f1(x))`.
    pub(super) f1: Linear,
    pub(super) f2: Linear,
    pub(super) out: Linear,
    pub(super) gamma: Vec<f32>,
    /// `[heads]`
    pub(super) a_log: Vec<f32>,
}

pub(super) enum Cell {
    S(SLstm),
    M(MLstm),
    K(KronLstm),
}

/// One block's recurrent state for `rows` independent sequences.
pub(super) enum State {
    S {
        h: Vec<f32>,
        c: Vec<f32>,
        n: Vec<f32>,
        m: Vec<f32>,
    },
    M {
        c: Vec<f32>,
        n: Vec<f32>,
        m: Vec<f32>,
    },
    /// `[rows, heads, dh, dh]`, rows of each matrix along the key.
    K { s: Vec<f32> },
}

impl SLstm {
    pub(super) fn step(&self, x: &[f32], rows: usize, st: &mut State, y: &mut [f32]) {
        let State::S { h, c, n, m } = st else { unreachable!() };
        let (hd, h4) = (self.h, 4 * self.h);
        let inp = x.len() / rows;
        let mut g = vec![0.0; rows * h4];
        let mut gh = vec![0.0; rows * h4];
        Gemm::new(rows, inp, h4).par_nn(x, &self.wx, &mut g);
        Gemm::new(rows, hd, h4).par_nn(h, &self.whr, &mut gh);
        for (a, b) in g.iter_mut().zip(&gh) {
            *a += b;
        }
        for r in 0..rows {
            let gr = &g[r * h4..(r + 1) * h4];
            for j in 0..hd {
                let k = r * hd + j;
                let z = (gr[j] + self.b[j]).tanh();
                let i_pre = gr[hd + j] + self.b[hd + j];
                let f_pre = gr[2 * hd + j] + self.b[2 * hd + j];
                let o = (gr[3 * hd + j] + self.b[3 * hd + j]).sigmoid();
                let fm = f_pre.log_sigmoid() + m[k];
                // n == 0 is a sequence's first step: m = ĩ makes i' exactly 1.
                let mn = if n[k] == 0.0 { i_pre } else { fm.max(i_pre) };
                let ip = (i_pre - mn).exp();
                let fp = (fm - mn).exp();
                c[k] = fp * c[k] + ip * z;
                n[k] = fp * n[k] + ip;
                m[k] = mn;
                h[k] = o * c[k] / n[k];
            }
        }
        y.copy_from_slice(h);
        y.rms_norm(&self.post_gamma, hd);
    }
}

impl MLstm {
    pub(super) fn d(&self) -> usize {
        self.heads * self.dhv
    }

    pub(super) fn step(&self, x: &[f32], rows: usize, st: &mut State, y: &mut [f32]) {
        let State::M { c, n, m } = st else { unreachable!() };
        let (heads, dqk, dhv, d) = (self.heads, self.dqk, self.dhv, self.d());
        let dq = heads * dqk;
        let w = self.qkvo.out;
        let mut proj = vec![0.0; rows * w];
        self.qkvo.forward(x, rows, &mut proj);
        let mut gates = vec![0.0; rows * 2 * heads];
        self.gates.forward(x, rows, &mut gates);

        let mut hcat = vec![0.0; rows * d];
        for r in 0..rows {
            let p = &proj[r * w..(r + 1) * w];
            let (q, rest) = p.split_at(dq);
            let (k, rest) = rest.split_at(dq);
            let (v, o) = rest.split_at(d);
            let gr = &gates[r * 2 * heads..(r + 1) * 2 * heads];
            for hh in 0..heads {
                let bh = r * heads + hh;
                let (i_pre, f_pre) = (gr[hh], gr[heads + hh]);
                let lf = f_pre.log_sigmoid() + m[bh];
                let mh = lf.max(i_pre);
                let ip = (i_pre - mh).exp();
                let fp = (lf - mh).exp();
                m[bh] = mh;
                let qh = &q[hh * dqk..(hh + 1) * dqk];
                let kh = &k[hh * dqk..(hh + 1) * dqk];
                let vh = &v[hh * dhv..(hh + 1) * dhv];
                let nh = &mut n[bh * dqk..(bh + 1) * dqk];
                let mut nq = 0.0;
                for j in 0..dqk {
                    nh[j] = fp.mul_add(nh[j], ip * kh[j]);
                    nq = nh[j].algebraic_mul(qh[j]).algebraic_add(nq);
                }
                // max(|n_trueᵀq|, 1) in stabilized terms
                let inv_psi = 1.0 / nq.abs().max((-mh).exp());
                let out = &mut hcat[r * d + hh * dhv..r * d + (hh + 1) * dhv];
                let ch = &mut c[bh * dhv * dqk..(bh + 1) * dhv * dqk];
                for i in 0..dhv {
                    let iv = ip * vh[i];
                    let row = &mut ch[i * dqk..(i + 1) * dqk];
                    let mut s = 0.0;
                    for j in 0..dqk {
                        row[j] = fp.mul_add(row[j], iv * kh[j]);
                        s = row[j].algebraic_mul(qh[j]).algebraic_add(s);
                    }
                    out[i] = s * inv_psi;
                }
            }
            let hr = &mut hcat[r * d..(r + 1) * d];
            hr.rms_norm(&self.gamma, dhv);
            for (hv, &ov) in hr.iter_mut().zip(o) {
                *hv *= ov.sigmoid();
            }
        }
        self.out.forward(&hcat, rows, y);
    }
}

impl KronLstm {
    /// Read from its tensors in `param_slots` order, `next(dims)` giving each one.
    pub(crate) fn read(
        h: usize,
        heads: usize,
        silu: bool,
        next: &mut impl FnMut(&[usize]) -> io::Result<Vec<f32>>,
    ) -> io::Result<Self> {
        let dh = h / heads;
        let mut linear = |inp: usize, out: usize| -> io::Result<Linear> {
            Ok(Linear {
                inp,
                out,
                w: next(&[inp, out])?,
                b: next(&[out])?,
            })
        };
        let (qkvo, bc, f1, f2, out) = (
            linear(h, 4 * h)?,
            linear(h, 2 * heads)?,
            linear(h, dh)?,
            linear(dh, h)?,
            linear(h, h)?,
        );
        Ok(Self {
            heads,
            dh,
            silu,
            qkvo,
            bc,
            f1,
            f2,
            out,
            gamma: next(&[h])?,
            a_log: next(&[heads])?,
        })
    }

    pub(crate) fn state_len(&self) -> usize {
        self.heads * self.dh * self.dh
    }

    /// One step of `rows` independent sequences; `s` holds `rows · state_len()`.
    pub(crate) fn step(&self, x: &[f32], rows: usize, s: &mut [f32], y: &mut [f32]) {
        let (heads, dh) = (self.heads, self.dh);
        let d = heads * dh;
        let mut proj = vec![0.0; rows * 4 * d];
        self.qkvo.forward(x, rows, &mut proj);
        let mut bc = vec![0.0; rows * 2 * heads];
        self.bc.forward(x, rows, &mut bc);
        let mut low = vec![0.0; rows * dh];
        self.f1.forward(x, rows, &mut low);
        let mut fpre = vec![0.0; rows * d];
        self.f2.forward(&low, rows, &mut fpre);

        let silu = self.silu;
        let unit = |v: &[f32]| -> Vec<f32> {
            let a: Vec<f32> = if silu {
                v.iter().map(|&x| x * x.sigmoid()).collect()
            } else {
                v.to_vec()
            };
            let inv = 1.0 / (a.sum_sq() + 1e-6).sqrt();
            a.iter().map(|x| x * inv).collect()
        };
        let softplus = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
        let mut hcat = vec![0.0; rows * d];
        for r in 0..rows {
            let p = &proj[r * 4 * d..(r + 1) * 4 * d];
            for hh in 0..heads {
                let at = |part: usize| &p[part * d + hh * dh..part * d + (hh + 1) * dh];
                let (q, k, v) = (unit(at(0)), unit(at(1)), unit(at(2)));
                let beta = bc[r * 2 * heads + hh].sigmoid();
                let c = bc[r * 2 * heads + heads + hh].sigmoid();
                let a = self.a_log[hh].exp();
                let f = &fpre[r * d + hh * dh..r * d + (hh + 1) * dh];
                let sm = &mut s[(r * heads + hh) * dh * dh..(r * heads + hh + 1) * dh * dh];
                let mut read = 0.0;
                for (i, row) in sm.chunks_mut(dh).enumerate() {
                    let decay = (-a * softplus(f[i])).exp();
                    let mut rv = 0.0;
                    for (e, &vj) in row.iter_mut().zip(&v) {
                        *e *= decay;
                        rv = e.algebraic_mul(vj).algebraic_add(rv);
                    }
                    read += k[i] * rv;
                }
                let u = c - beta * read;
                let out = &mut hcat[r * d + hh * dh..r * d + (hh + 1) * dh];
                out.fill(0.0);
                for (i, row) in sm.chunks_mut(dh).enumerate() {
                    let (uk, qi) = (u * k[i], q[i]);
                    for ((e, &vj), o) in row.iter_mut().zip(&v).zip(out.iter_mut()) {
                        *e = uk.mul_add(vj, *e);
                        *o = qi.algebraic_mul(*e).algebraic_add(*o);
                    }
                }
            }
            let hr = &mut hcat[r * d..(r + 1) * d];
            hr.rms_norm(&self.gamma, dh);
            for (hv, &ov) in hr.iter_mut().zip(&p[3 * d..]) {
                *hv *= ov.sigmoid();
            }
        }
        self.out.forward(&hcat, rows, y);
    }
}

/// Pre-norm residual block: `z = x + cell(norm1(x))`, `y = z + SwiGLU(norm2(z))`.
/// The sLSTM's post-cell norm is part of its [`SLstm::step`].
pub(super) struct Block {
    pub(super) norm1: Vec<f32>,
    pub(super) cell: Cell,
    pub(super) norm2: Vec<f32>,
    pub(super) gate: Linear,
    pub(super) value: Linear,
    pub(super) down: Linear,
}

impl Block {
    pub(super) fn hidden(&self) -> usize {
        self.norm1.len()
    }

    pub(super) fn state(&self, rows: usize) -> State {
        let z = |n: usize| vec![0.0; rows * n];
        match &self.cell {
            Cell::S(s) => State::S {
                h: z(s.h),
                c: z(s.h),
                n: z(s.h),
                m: z(s.h),
            },
            Cell::M(c) => State::M {
                c: z(c.heads * c.dhv * c.dqk),
                n: z(c.heads * c.dqk),
                m: z(c.heads),
            },
            Cell::K(k) => State::K { s: z(k.state_len()) },
        }
    }

    /// `x` `[rows, H]` in, the block's output written back into it.
    pub(super) fn step(&self, x: &mut [f32], rows: usize, st: &mut State) {
        let h = self.hidden();
        let mut xn = x.to_vec();
        xn.rms_norm(&self.norm1, h);
        let mut cell = vec![0.0; rows * h];
        match &self.cell {
            Cell::S(s) => s.step(&xn, rows, st, &mut cell),
            Cell::M(m) => m.step(&xn, rows, st, &mut cell),
            Cell::K(k) => {
                let State::K { s } = st else { unreachable!() };
                k.step(&xn, rows, s, &mut cell)
            }
        }
        for (z, c) in x.iter_mut().zip(&cell) {
            *z += c;
        }
        let mut zn = x.to_vec();
        zn.rms_norm(&self.norm2, h);
        let u = self.gate.out;
        let mut gate = vec![0.0; rows * u];
        let mut value = vec![0.0; rows * u];
        self.gate.forward(&zn, rows, &mut gate);
        self.value.forward(&zn, rows, &mut value);
        for (g, v) in gate.iter_mut().zip(&value) {
            *g = *g * (*g).sigmoid() * v;
        }
        self.down.forward(&gate, rows, &mut cell);
        for (z, d) in x.iter_mut().zip(&cell) {
            *z += d;
        }
    }

    /// Steps `blocks` in order, each with its own entry of `states`.
    pub(super) fn step_all(blocks: &[Block], x: &mut [f32], rows: usize, states: &mut [State]) {
        for (b, s) in blocks.iter().zip(states) {
            b.step(x, rows, s);
        }
    }
}
