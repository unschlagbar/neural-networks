use super::*;

struct Ctx {
    cell: MLstm,
    x: Tensor,
    g: Tensor,
}

fn loss(c: &mut Ctx) -> f32 {
    let y = c.cell.forward(&c.x);
    y.data.iter().zip(&c.g.data).map(|(a, b)| a * b).sum()
}

fn check(
    state: &mut Ctx,
    grad: &[f32],
    name: &str,
    eps: f32,
    tol: f32,
    mut perturb: impl FnMut(&mut Ctx, f32, &[f32]),
) {
    let norm: f32 = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
    assert!(norm > 1e-6, "{name}: analytic grad ~zero");
    let u: Vec<f32> = grad.iter().map(|g| g / norm).collect();
    perturb(state, eps, &u);
    let plus = loss(state);
    perturb(state, -2.0 * eps, &u);
    let minus = loss(state);
    perturb(state, eps, &u);
    let fd = (plus - minus) / (2.0 * eps);
    assert!(
        (fd - norm).abs() <= tol * norm + 1e-3,
        "{name}: ‖G‖ {norm} vs fd {fd}"
    );
}

#[test]
fn backward_matches_finite_difference() {
    let (b, t, inp, d, heads, dqk) = (2, 3, 5, 8, 2, 4); // dhv = 4
    let mut ctx = Ctx {
        cell: MLstm::new(inp, d, heads, dqk),
        x: Tensor::random(&[b, t, inp], 0.5),
        g: Tensor::random(&[b, t, d], 1.0),
    };
    let _y = ctx.cell.forward(&ctx.x);
    let g = ctx.g.clone();
    let dx = ctx.cell.backward(&g);
    let dwq = ctx.cell.dwq.clone();
    let dwv = ctx.cell.dwv.clone();
    let dwo_out = ctx.cell.dw_out.clone();

    let eps = 2e-4;
    let tol = 0.3;

    check(&mut ctx, &dwq.data, "dwq", eps, tol, |c, s, u| {
        for (w, &ui) in c.cell.wq.data.iter_mut().zip(u) {
            *w += s * ui;
        }
    });
    check(&mut ctx, &dwv.data, "dwv", eps, tol, |c, s, u| {
        for (w, &ui) in c.cell.wv.data.iter_mut().zip(u) {
            *w += s * ui;
        }
    });
    check(&mut ctx, &dwo_out.data, "dw_out", eps, tol, |c, s, u| {
        for (w, &ui) in c.cell.w_out.data.iter_mut().zip(u) {
            *w += s * ui;
        }
    });
    check(&mut ctx, &dx.data, "dx", eps, tol, |c, s, u| {
        for (v, &ui) in c.x.data.iter_mut().zip(u) {
            *v += s * ui;
        }
    });
}

/// A reset step makes the sequence after it exactly a sequence of its own, in
/// the output and in the gradient its input receives, and nothing flows back
/// across it.
#[test]
fn reset_splits_the_sequence() {
    let (t, cut, inp, d, heads, dqk) = (SEGMENT + 9, SEGMENT - 3, 6, 8, 2, 4);
    let mut cell = MLstm::new(inp, d, heads, dqk);
    cell.wi = Tensor::random(&[inp, heads], 0.5);
    cell.bi = Tensor::random(&[heads], 1.0);
    let x = Tensor::random(&[1, t, inp], 0.7);
    let g = Tensor::random(&[1, t, d], 1.0);

    cell.set_resets(&[cut]);
    let y = cell.forward(&x);
    let dx = cell.backward(&g);

    let tail = |a: &Tensor, w: usize| Tensor::new(&[1, t - cut, w], a.data[cut * w..].to_vec());
    cell.set_resets(&[]);
    let y_tail = cell.forward(&tail(&x, inp));
    let dx_tail = cell.backward(&tail(&g, d));
    let close = |a: &[f32], b: &[f32], what: &str| {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= 1e-5 * y.abs().max(1.0),
                "{what}[{i}]: {x} vs {y}"
            );
        }
    };
    close(&y.data[cut * d..], &y_tail.data, "y");
    close(&dx.data[cut * inp..], &dx_tail.data, "dx");

    let mut g_tail_only = g.clone();
    g_tail_only.data[..cut * d].fill(0.0);
    cell.set_resets(&[cut]);
    cell.forward(&x);
    let dx = cell.backward(&g_tail_only);
    assert!(dx.data[..cut * inp].iter().all(|&v| v == 0.0));
}
