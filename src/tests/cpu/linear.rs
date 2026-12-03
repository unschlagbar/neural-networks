use super::*;

/// Central finite-difference check: for a scalar loss L = Σ (Y ⊙ G), the
/// analytic gradients dW, db, dX must match numeric perturbation.
#[test]
fn linear_backward_matches_finite_difference() {
    let (batch, input, output) = (4, 5, 3);
    let mut lin = Linear::new(input, output);

    // Deterministic-ish input and an arbitrary upstream grad G (dL/dY).
    let x = Tensor::random(&[batch, input], 1.0);
    let g = Tensor::random(&[batch, output], 1.0);

    // Analytic pass.
    let _y = lin.forward(&x);
    let dx = lin.backward(&g);
    let dw = lin.dw.clone();
    let db = lin.db.clone();

    // L(params) = Σ (forward(x) ⊙ G).
    let loss = |lin: &mut Linear, x: &Tensor| -> f32 {
        let y = lin.forward(x);
        y.data.iter().zip(&g.data).map(|(a, b)| a * b).sum()
    };

    let eps = 1e-3;
    let tol = 2e-2;

    // dW
    for i in 0..lin.w.data.len() {
        let orig = lin.w.data[i];
        lin.w.data[i] = orig + eps;
        let lp = loss(&mut lin, &x);
        lin.w.data[i] = orig - eps;
        let lm = loss(&mut lin, &x);
        lin.w.data[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (num - dw.data[i]).abs() < tol,
            "dW[{i}]: num {num} vs analytic {}",
            dw.data[i]
        );
    }

    // db
    for o in 0..output {
        let orig = lin.b.data[o];
        lin.b.data[o] = orig + eps;
        let lp = loss(&mut lin, &x);
        lin.b.data[o] = orig - eps;
        let lm = loss(&mut lin, &x);
        lin.b.data[o] = orig;
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (num - db.data[o]).abs() < tol,
            "db[{o}]: num {num} vs analytic {}",
            db.data[o]
        );
    }

    // dX
    let mut xp = x.clone();
    for i in 0..x.data.len() {
        let orig = x.data[i];
        xp.data[i] = orig + eps;
        let lp = loss(&mut lin, &xp);
        xp.data[i] = orig - eps;
        let lm = loss(&mut lin, &xp);
        xp.data[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (num - dx.data[i]).abs() < tol,
            "dX[{i}]: num {num} vs analytic {}",
            dx.data[i]
        );
    }
}
