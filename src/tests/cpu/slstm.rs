use super::*;

/// Directional finite-difference check (whole-tensor projection along the
/// normalized analytic gradient): (L(p+εu) − L(p−εu)) / 2ε with u = G/‖G‖
/// must equal ‖G‖. This averages the per-element max-stabilizer kink noise
/// that makes element-wise FD undershoot by up to ~20% on stabilized sLSTM
/// cells (see the hierarchical FD tests). The loose tolerance still catches
/// routing/plumbing bugs, which miss by far more. `perturb` moves the chosen
/// parameter (or input) by a step along `u`; `loss` re-runs the forward.
struct Ctx {
    cell: SLstm,
    x: Tensor, // perturbed for the dx check, fixed otherwise
    g: Tensor,
}

fn check_direction<S>(
    state: &mut S,
    grad: &[f32],
    name: &str,
    eps: f32,
    tol: f32,
    mut perturb: impl FnMut(&mut S, f32, &[f32]),
    mut loss: impl FnMut(&mut S) -> f32,
) {
    let norm: f32 = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
    assert!(
        norm > 1e-6,
        "{name}: analytic gradient ~zero, check is vacuous"
    );
    let u: Vec<f32> = grad.iter().map(|g| g / norm).collect();

    perturb(state, eps, &u);
    let plus = loss(state);
    perturb(state, -2.0 * eps, &u);
    let minus = loss(state);
    perturb(state, eps, &u); // restore

    let fd = (plus - minus) / (2.0 * eps);
    assert!(
        (fd - norm).abs() <= tol * norm + 1e-3,
        "{name}: analytic ‖G‖ {norm} vs finite difference {fd}"
    );
}

// Loss L = Σ (Y ⊙ G); dL/dY = G, so backward(&g) yields the analytic grads.
fn loss(c: &mut Ctx) -> f32 {
    let y = c.cell.forward(&c.x);
    y.data.iter().zip(&c.g.data).map(|(a, b)| a * b).sum()
}

#[test]
fn backward_matches_finite_difference() {
    let (b, t, inp, h) = (2, 4, 4, 5);
    let mut ctx = Ctx {
        cell: SLstm::new(inp, h),
        x: Tensor::random(&[b, t, inp], 0.5),
        g: Tensor::random(&[b, t, h], 1.0),
    };

    let _y = ctx.cell.forward(&ctx.x);
    let g = ctx.g.clone();
    let dx = ctx.cell.backward(&g);
    let dwz = ctx.cell.dwz.clone();
    let dwf = ctx.cell.dwf.clone();

    let eps = 2e-4;
    let tol = 0.3; // stabilizer kinks — same tolerance as the hierarchical sLSTM FD tests

    check_direction(
        &mut ctx,
        &dwz.data,
        "dwz",
        eps,
        tol,
        |c, step, u| {
            for (w, &ui) in c.cell.wz.data.iter_mut().zip(u) {
                *w += step * ui;
            }
        },
        loss,
    );

    // Forget-gate weights, exercising the log-sigmoid / stabilizer path.
    check_direction(
        &mut ctx,
        &dwf.data,
        "dwf",
        eps,
        tol,
        |c, step, u| {
            for (w, &ui) in c.cell.wf.data.iter_mut().zip(u) {
                *w += step * ui;
            }
        },
        loss,
    );

    // dx: perturb the input along its gradient direction.
    check_direction(
        &mut ctx,
        &dx.data,
        "dx",
        eps,
        tol,
        |c, step, u| {
            for (v, &ui) in c.x.data.iter_mut().zip(u) {
                *v += step * ui;
            }
        },
        loss,
    );
}

/// A reset step makes the sequence after it exactly a sequence of its own, and
/// nothing flows back across it.
#[test]
fn reset_splits_the_sequence() {
    let (t, cut, inp, h) = (9, 4, 4, 5);
    let mut cell = SLstm::new(inp, h);
    let x = Tensor::random(&[2, t, inp], 0.7);
    let g = Tensor::random(&[2, t, h], 1.0);
    let tail = |a: &Tensor, w: usize| {
        let mut d = Vec::new();
        for b in 0..2 {
            d.extend_from_slice(&a.data[(b * t + cut) * w..(b + 1) * t * w]);
        }
        Tensor::new(&[2, t - cut, w], d)
    };

    cell.set_resets(&[cut]);
    let y = cell.forward(&x);
    let dx = cell.backward(&g);
    cell.set_resets(&[]);
    let y_tail = cell.forward(&tail(&x, inp));
    let dx_tail = cell.backward(&tail(&g, h));
    assert_eq!(tail(&y, h).data, y_tail.data);
    assert_eq!(tail(&dx, inp).data, dx_tail.data);

    let mut g_tail_only = g.clone();
    for b in 0..2 {
        g_tail_only.data[b * t * h..(b * t + cut) * h].fill(0.0);
    }
    cell.set_resets(&[cut]);
    cell.forward(&x);
    let dx = cell.backward(&g_tail_only);
    for b in 0..2 {
        assert!(
            dx.data[b * t * inp..(b * t + cut) * inp]
                .iter()
                .all(|&v| v == 0.0)
        );
    }
}
