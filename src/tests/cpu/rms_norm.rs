use super::*;

#[test]
fn backward_matches_finite_difference() {
    let (b, f) = (3, 6);
    let mut norm = RmsNorm::new(f);
    // Give gamma non-trivial values so its gradient is exercised.
    norm.gamma = Tensor::random(&[f], 0.5);
    for g in norm.gamma.data.iter_mut() {
        *g += 1.0;
    }

    let x = Tensor::random(&[b, f], 1.5);
    let g = Tensor::random(&[b, f], 1.0); // upstream dL/dY

    let _y = norm.forward(&x);
    let dx = norm.backward(&g);
    let dgamma = norm.dgamma.clone();

    let loss = |norm: &mut RmsNorm, x: &Tensor| -> f32 {
        let y = norm.forward(x);
        y.data.iter().zip(&g.data).map(|(a, b)| a * b).sum()
    };

    let eps = 1e-3;
    let tol = 2e-2;

    // dX
    let mut xp = x.clone();
    for i in 0..x.data.len() {
        let orig = x.data[i];
        xp.data[i] = orig + eps;
        let lp = loss(&mut norm, &xp);
        xp.data[i] = orig - eps;
        let lm = loss(&mut norm, &xp);
        xp.data[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (num - dx.data[i]).abs() < tol,
            "dX[{i}]: {num} vs {}",
            dx.data[i]
        );
    }

    // dgamma
    for i in 0..f {
        let orig = norm.gamma.data[i];
        norm.gamma.data[i] = orig + eps;
        let lp = loss(&mut norm, &x);
        norm.gamma.data[i] = orig - eps;
        let lm = loss(&mut norm, &x);
        norm.gamma.data[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (num - dgamma.data[i]).abs() < tol,
            "dgamma[{i}]: {num} vs {}",
            dgamma.data[i]
        );
    }
}
