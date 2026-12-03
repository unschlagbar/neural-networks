use super::*;

/// Directional whole-tensor FD across the full block (contains a recurrent
/// cell with stabilizer kinks, so loose tol like the cell tests).
fn check(
    cell_forward: impl Fn(&mut MLstmBlock, &Tensor) -> Tensor,
    grad_of: impl Fn(&MLstmBlock) -> Vec<f32>,
    mut perturb: impl FnMut(&mut MLstmBlock, f32, &[f32]),
    name: &str,
) {
    let (b, t, h, u) = (2, 3, 8, 12);
    let mut blk = MLstmBlock::new_mlstm(h, u, 2, 4);
    let x = Tensor::random(&[b, t, h], 0.5);
    let g = Tensor::random(&[b, t, h], 1.0);

    let _ = cell_forward(&mut blk, &x);
    let _dx = blk.backward(&g);
    let grad = grad_of(&blk);

    let norm: f32 = grad.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 1e-6, "{name}: analytic grad ~zero");
    let u_dir: Vec<f32> = grad.iter().map(|v| v / norm).collect();
    let loss = |blk: &mut MLstmBlock| -> f32 {
        let y = blk.forward(&x);
        y.data.iter().zip(&g.data).map(|(a, b)| a * b).sum()
    };
    let eps = 2e-4;
    perturb(&mut blk, eps, &u_dir);
    let plus = loss(&mut blk);
    perturb(&mut blk, -2.0 * eps, &u_dir);
    let minus = loss(&mut blk);
    perturb(&mut blk, eps, &u_dir);
    let fd = (plus - minus) / (2.0 * eps);
    assert!(
        (fd - norm).abs() <= 0.3 * norm + 1e-3,
        "{name}: ‖G‖ {norm} vs fd {fd}"
    );
}

#[test]
fn lin_down_grad_matches_fd() {
    check(
        |blk, x| blk.forward(x),
        |blk| blk.lin_down.dw.data.clone(),
        |blk, s, u| {
            for (w, &ui) in blk.lin_down.w.data.iter_mut().zip(u) {
                *w += s * ui;
            }
        },
        "lin_down.w",
    );
}

#[test]
fn pre_norm1_gamma_grad_matches_fd() {
    check(
        |blk, x| blk.forward(x),
        |blk| blk.pre_norm1.dgamma.data.clone(),
        |blk, s, u| {
            for (w, &ui) in blk.pre_norm1.gamma.data.iter_mut().zip(u) {
                *w += s * ui;
            }
        },
        "pre_norm1.gamma",
    );
}
