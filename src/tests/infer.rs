use super::layers::{Block, Cell, MLstm, PAR_MIN, SLstm};
use super::scratch::Buf;
use super::*;
use crate::config::up_of;
use crate::cpu;
use crate::tensor::Tensor;
use crate::tensor::gemm::Gemm;

fn lin(l: &cpu::Linear) -> Linear {
    Linear {
        inp: l.w.rows(),
        out: l.w.cols(),
        w: l.w.data.clone(),
        b: l.b.data.clone(),
    }
}

/// The cpu cell's four `[in+H, H]` gate matrices packed the way the GPU stores them.
fn slstm(c: &cpu::SLstm, post: &[f32]) -> SLstm {
    let (inp, h) = (c.input_size, c.hidden_size);
    let h4 = 4 * h;
    let mut wx = vec![0.0; inp * h4];
    let mut whr = vec![0.0; h * h4];
    let mut b = vec![0.0; h4];
    for (g, (w, bias)) in [
        (&c.wz, &c.bz),
        (&c.wi, &c.bi),
        (&c.wf, &c.bf),
        (&c.wo, &c.bo),
    ]
    .into_iter()
    .enumerate()
    {
        for r in 0..inp + h {
            let (dst, dr) = if r < inp {
                (&mut wx, r)
            } else {
                (&mut whr, r - inp)
            };
            dst[dr * h4 + g * h..dr * h4 + (g + 1) * h]
                .copy_from_slice(&w.data[r * h..(r + 1) * h]);
        }
        b[g * h..(g + 1) * h].copy_from_slice(&bias.data);
    }
    SLstm {
        h,
        wx,
        whr,
        b,
        post_gamma: post.to_vec(),
    }
}

fn cat(parts: &[&Tensor], rows: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for r in 0..rows {
        for p in parts {
            let c = p.data.len() / rows;
            out.extend_from_slice(&p.data[r * c..(r + 1) * c]);
        }
    }
    out
}

fn mlstm(c: &cpu::MLstm) -> MLstm {
    let s = 1.0 / (c.dqk as f32).sqrt();
    let scaled = |t: &Tensor| Tensor::new(t.dims(), t.data.iter().map(|v| v * s).collect());
    let (wk, bk) = (scaled(&c.wk), scaled(&c.bk));
    let inp = c.input_size;
    MLstm {
        heads: c.heads,
        dqk: c.dqk,
        dhv: c.dhv,
        qkvo: Linear {
            inp,
            out: 2 * c.heads * c.dqk + 2 * c.d,
            w: cat(&[&c.wq, &wk, &c.wv, &c.wo], inp),
            b: cat(&[&c.bq, &bk, &c.bv, &c.bo], 1),
        },
        gates: Linear {
            inp,
            out: 2 * c.heads,
            w: cat(&[&c.wi, &c.wf], inp),
            b: cat(&[&c.bi, &c.bf], 1),
        },
        out: Linear {
            inp: c.d,
            out: c.d,
            w: c.w_out.data.clone(),
            b: c.b_out.data.clone(),
        },
        gamma: c.gamma.data.clone(),
    }
}

fn block<C: cpu::block::Cell>(b: &cpu::Block<C>, cell: Cell) -> Block {
    Block {
        norm1: b.pre_norm1.gamma.data.clone(),
        cell,
        norm2: b.pre_norm2.gamma.data.clone(),
        gate: lin(&b.lin_gate),
        value: lin(&b.lin_value),
        down: lin(&b.lin_down),
    }
}

fn randomize(t: &mut Tensor, scale: f32) {
    let r = Tensor::random(t.dims(), scale);
    t.data.iter_mut().zip(&r.data).for_each(|(a, b)| *a += b);
}

/// Stepping a block one position at a time reproduces cpu's whole-sequence
/// forward over `[B, T, H]`.
fn check(mut cpu: impl FnMut(&Tensor) -> Tensor, blk: &Block) {
    let (b, t, h) = (3, 7, blk.hidden());
    let x = Tensor::random(&[b, t, h], 1.0);
    let want = cpu(&x);
    let mut st = blk.state(b);
    let mut tmp = Scratch::default();
    let mut got = vec![0.0; b * t * h];
    for s in 0..t {
        let mut row: Vec<f32> = (0..b)
            .flat_map(|r| x.data[(r * t + s) * h..(r * t + s + 1) * h].to_vec())
            .collect();
        blk.step(&mut row, b, &mut st, &mut tmp);
        for r in 0..b {
            got[(r * t + s) * h..(r * t + s + 1) * h].copy_from_slice(&row[r * h..(r + 1) * h]);
        }
    }
    let err = got
        .iter()
        .zip(&want.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(err < 1e-4, "max |step - sequence| = {err}");
}

#[test]
fn slstm_block_steps_like_cpu() {
    let (h, up) = (16, up_of(16));
    let mut b = cpu::SLstmBlock::new_slstm(h, up);
    for t in [
        &mut b.cell.wz,
        &mut b.cell.wi,
        &mut b.cell.wf,
        &mut b.cell.wo,
    ] {
        randomize(t, 0.3);
    }
    let post = b.post_cell_norm.as_mut().unwrap();
    randomize(&mut post.gamma, 0.2);
    randomize(&mut b.pre_norm1.gamma, 0.2);
    let cell = Cell::S(slstm(
        &b.cell,
        &b.post_cell_norm.as_ref().unwrap().gamma.data,
    ));
    let blk = block(&b, cell);
    check(|x| b.forward(x), &blk);
}

#[test]
fn mlstm_block_steps_like_cpu() {
    let (h, up) = (16, up_of(16));
    let mut b = cpu::MLstmBlock::new_mlstm(h, up, 4, 4);
    randomize(&mut b.cell.wi, 0.5);
    randomize(&mut b.cell.wf, 0.5);
    randomize(&mut b.cell.bi, 2.0);
    randomize(&mut b.cell.gamma, 0.2);
    let blk = block(&b, Cell::M(mlstm(&b.cell)));
    check(|x| b.forward(x), &blk);
}

/// One row, fewer rows than threads, and more, all through one partial buffer.
#[test]
fn parallel_matmul() {
    let (k, n) = (1023, 97);
    assert!(k * n >= PAR_MIN);
    let mut partial = Buf::default();
    for m in [1, 3, 2 * rayon::current_num_threads() + 1] {
        let x = Tensor::random(&[m, k], 1.0);
        let w = Tensor::random(&[k, n], 1.0);
        let mut got = vec![f32::NAN; m * n];
        Gemm::new(m, k, n).par_nn(&x.data, &w.data, &mut got, &mut partial);
        for (at, g) in got.iter().enumerate() {
            let (r, j) = (at / n, at % n);
            let want: f64 = (0..k)
                .map(|p| x.data[r * k + p] as f64 * w.data[p * n + j] as f64)
                .sum();
            assert!(
                (*g as f64 - want).abs() < 1e-3 * want.abs().max(1.0),
                "{m} rows, {r},{j}: {g} vs {want}"
            );
        }
    }
}

#[test]
fn greedy_is_argmax() {
    let logits = [0.1, 2.0, -1.0, 1.9];
    assert_eq!(Nucleus::new(0.0, 0.9).sample(&logits), 1);
    assert_eq!(Nucleus::new(1e-4, 0.9).sample(&logits), 1);
}
