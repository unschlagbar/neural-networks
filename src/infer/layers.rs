//! The step-by-step cells and blocks the CPU model is built from.

use std::io;

use rayon::prelude::*;

use super::scratch::{Buf, CellScratch, Scratch};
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

/// Fewest weight rows a task takes when a product is split along them.
const SLAB_MIN: usize = 16;
/// Below this many weights a product runs on the calling thread.
pub(super) const PAR_MIN: usize = 1 << 16;

impl Gemm {
    /// `y = x · W` for `x` `[m, k]` and `W` `[k, n]`, overwriting `y`, spread
    /// over threads once `W` is large enough.
    pub(super) fn par_nn(self, x: &[f32], w: &[f32], y: &mut [f32], partial: &mut Buf) {
        let Gemm { m: rows, k, n } = self;
        debug_assert_eq!(x.len(), rows * k);
        debug_assert_eq!(w.len(), k * n);
        debug_assert_eq!(y.len(), rows * n);
        let threads = rayon::current_num_threads();
        if k * n < PAR_MIN {
            self.nn_serial(x, w, y, 0.0);
        } else {
            // One slab per thread: finer slabs for work stealing measured slower.
            let per = k.div_ceil(threads).max(SLAB_MIN);
            let partial = partial.take(k.div_ceil(per) * rows * n);
            partial
                .par_chunks_mut(rows * n)
                .zip(w.par_chunks(per * n))
                .enumerate()
                .for_each(|(s, (acc, ws))| {
                    acc.fill(0.0);
                    let cols = s * per..s * per + ws.len() / n;
                    for (row, acc) in x.chunks_exact(k).zip(acc.chunks_exact_mut(n)) {
                        Gemm::vec_mat_acc(&row[cols.clone()], ws, acc);
                    }
                });
            let sum = |at: usize, y: &mut [f32]| {
                y.fill(0.0);
                for acc in partial.chunks_exact(rows * n) {
                    let acc = &acc[at..at + y.len()];
                    y.iter_mut().zip(acc).for_each(|(y, a)| *y += a);
                }
            };
            // A second fork costs one row more than the sum itself.
            if rows == 1 {
                sum(0, y);
            } else {
                let per = (rows * n).div_ceil(threads);
                y.par_chunks_mut(per)
                    .enumerate()
                    .for_each(|(i, y)| sum(i * per, y));
            }
        }
    }
}

impl Linear {
    /// `y = x · W + b` over `rows` rows.
    pub(super) fn forward(&self, x: &[f32], rows: usize, y: &mut [f32], partial: &mut Buf) {
        Gemm::new(rows, self.inp, self.out).par_nn(x, &self.w, y, partial);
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
    pub(super) fn step(
        &self,
        x: &[f32],
        rows: usize,
        st: &mut State,
        y: &mut [f32],
        tmp: &mut CellScratch,
    ) {
        let State::S { h, c, n, m } = st else {
            unreachable!()
        };
        let (hd, h4) = (self.h, 4 * self.h);
        let inp = x.len() / rows;
        let g = tmp.proj.take(rows * h4);
        let gh = tmp.recur.take(rows * h4);
        Gemm::new(rows, inp, h4).par_nn(x, &self.wx, g, &mut tmp.partial);
        Gemm::new(rows, hd, h4).par_nn(h, &self.whr, gh, &mut tmp.partial);
        for (a, b) in g.iter_mut().zip(gh.iter()) {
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

    pub(super) fn step(
        &self,
        x: &[f32],
        rows: usize,
        st: &mut State,
        y: &mut [f32],
        tmp: &mut CellScratch,
    ) {
        let State::M { c, n, m } = st else {
            unreachable!()
        };
        let (heads, dqk, dhv, d) = (self.heads, self.dqk, self.dhv, self.d());
        let dq = heads * dqk;
        let w = self.qkvo.out;
        let proj = tmp.proj.take(rows * w);
        self.qkvo.forward(x, rows, proj, &mut tmp.partial);
        let gates = tmp.gates.take(rows * 2 * heads);
        self.gates.forward(x, rows, gates, &mut tmp.partial);

        let hcat = tmp.heads.take(rows * d);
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
        self.out.forward(hcat, rows, y, &mut tmp.partial);
    }
}

impl KronLstm {
    /// Read from its tensors in `param_slots` order, `next(dims)` giving each one.
    pub(crate) fn read(
        h: usize,
        heads: usize,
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
    pub(crate) fn step(
        &self,
        x: &[f32],
        rows: usize,
        s: &mut [f32],
        y: &mut [f32],
        tmp: &mut CellScratch,
    ) {
        let (heads, dh) = (self.heads, self.dh);
        let d = heads * dh;

        let proj = tmp.proj.take(rows * 4 * d);
        self.qkvo.forward(x, rows, proj, &mut tmp.partial);
        let bc = tmp.gates.take(rows * 2 * heads);
        self.bc.forward(x, rows, bc, &mut tmp.partial);
        let low = tmp.low.take(rows * dh);
        self.f1.forward(x, rows, low, &mut tmp.partial);
        let fpre = tmp.decay.take(rows * d);
        self.f2.forward(low, rows, fpre, &mut tmp.partial);

        // SiLU, then the L2 norm.
        let unit = |v: &mut [f32]| {
            v.iter_mut().for_each(|x| *x *= x.sigmoid());
            let inv = 1.0 / (v.sum_sq() + 1e-6).sqrt();
            v.iter_mut().for_each(|x| *x *= inv);
        };
        let softplus = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
        let hcat = tmp.heads.take(rows * d);
        for r in 0..rows {
            let p = &mut proj[r * 4 * d..(r + 1) * 4 * d];
            p[..3 * d].chunks_exact_mut(dh).for_each(unit);
            for hh in 0..heads {
                let at = |part: usize| &p[part * d + hh * dh..part * d + (hh + 1) * dh];
                let (q, k, v) = (at(0), at(1), at(2));
                let beta = bc[r * 2 * heads + hh].sigmoid();
                let c = bc[r * 2 * heads + heads + hh].sigmoid();
                let a = self.a_log[hh].exp();
                let f = &fpre[r * d + hh * dh..r * d + (hh + 1) * dh];
                let sm = &mut s[(r * heads + hh) * dh * dh..(r * heads + hh + 1) * dh * dh];
                let mut read = 0.0;
                for (i, row) in sm.chunks_mut(dh).enumerate() {
                    let decay = (-a * softplus(f[i])).exp();
                    let mut rv = 0.0;
                    for (e, &vj) in row.iter_mut().zip(v) {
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
                    for ((e, &vj), o) in row.iter_mut().zip(v).zip(out.iter_mut()) {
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
        self.out.forward(hcat, rows, y, &mut tmp.partial);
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
        let mut st = match &self.cell {
            Cell::S(_) => State::S {
                h: Vec::new(),
                c: Vec::new(),
                n: Vec::new(),
                m: Vec::new(),
            },
            Cell::M(_) => State::M {
                c: Vec::new(),
                n: Vec::new(),
                m: Vec::new(),
            },
            Cell::K(_) => State::K { s: Vec::new() },
        };
        self.restart(rows, &mut st);
        st
    }

    /// Make `st` the state of `rows` sequences that have read nothing.
    pub(super) fn restart(&self, rows: usize, st: &mut State) {
        let zero = |v: &mut Vec<f32>, per_row: usize| {
            v.clear();
            v.resize(rows * per_row, 0.0);
        };
        match (&self.cell, st) {
            (Cell::S(cell), State::S { h, c, n, m }) => {
                for v in [h, c, n, m] {
                    zero(v, cell.h);
                }
            }
            (Cell::M(cell), State::M { c, n, m }) => {
                zero(c, cell.d() * cell.dqk);
                zero(n, cell.heads * cell.dqk);
                zero(m, cell.heads);
            }
            (Cell::K(cell), State::K { s }) => zero(s, cell.state_len()),
            _ => unreachable!(),
        }
    }

    /// `x` `[rows, H]` in, the block's output written back into it.
    pub(super) fn step(&self, x: &mut [f32], rows: usize, st: &mut State, tmp: &mut Scratch) {
        let h = self.hidden();
        let normed = tmp.normed.take(rows * h);
        let out = tmp.out.take(rows * h);
        normed.copy_from_slice(x);
        normed.rms_norm(&self.norm1, h);
        match &self.cell {
            Cell::S(s) => s.step(normed, rows, st, out, &mut tmp.cell),
            Cell::M(m) => m.step(normed, rows, st, out, &mut tmp.cell),
            Cell::K(k) => {
                let State::K { s } = st else { unreachable!() };
                k.step(normed, rows, s, out, &mut tmp.cell)
            }
        }
        for (z, c) in x.iter_mut().zip(out.iter()) {
            *z += c;
        }
        normed.copy_from_slice(x);
        normed.rms_norm(&self.norm2, h);
        let u = self.gate.out;
        let gate = tmp.gate.take(rows * u);
        let value = tmp.value.take(rows * u);
        let partial = &mut tmp.cell.partial;
        self.gate.forward(normed, rows, gate, partial);
        self.value.forward(normed, rows, value, partial);
        for (g, v) in gate.iter_mut().zip(value.iter()) {
            *g = *g * (*g).sigmoid() * v;
        }
        self.down.forward(gate, rows, out, partial);
        for (z, d) in x.iter_mut().zip(out.iter()) {
            *z += d;
        }
    }
}

/// A run of blocks and the recurrent state of each.
pub(super) struct Stage {
    blocks: Vec<Block>,
    states: Vec<State>,
}

impl Stage {
    pub(super) fn new(blocks: Vec<Block>) -> Self {
        let states = blocks.iter().map(|b| b.state(1)).collect();
        Self { blocks, states }
    }

    /// Start `rows` sequences that have read nothing.
    pub(super) fn restart(&mut self, rows: usize) {
        for (b, s) in self.blocks.iter().zip(&mut self.states) {
            b.restart(rows, s);
        }
    }

    /// Step the blocks in order on `x` `[rows, H]`, in place.
    pub(super) fn step(&mut self, x: &mut [f32], rows: usize, tmp: &mut Scratch) {
        for (b, s) in self.blocks.iter().zip(&mut self.states) {
            b.step(x, rows, s, tmp);
        }
    }
}
