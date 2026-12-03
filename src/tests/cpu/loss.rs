use super::*;

#[test]
fn softmax_rows_sum_to_one() {
    let logits = Tensor::new(&[2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.0, 1.0]);
    let p = softmax_rows(&logits);
    for row in p.data.chunks(3) {
        let s: f32 = row.iter().sum();
        assert!((s - 1.0).abs() < 1e-6, "row sums to {s}");
    }
}

/// dlogits from the fused path must match a finite-difference gradient of
/// the mean cross-entropy loss.
#[test]
fn ce_grad_matches_finite_difference() {
    let (b, c) = (3, 4);
    let mut logits = Tensor::random(&[b, c], 1.0);
    let targets = [0usize, 2, 1];

    let (_loss, grad) = softmax_cross_entropy(&logits, &targets);

    let only_loss = |lg: &Tensor| softmax_cross_entropy(lg, &targets).0;
    let eps = 1e-3;
    for i in 0..logits.data.len() {
        let orig = logits.data[i];
        logits.data[i] = orig + eps;
        let lp = only_loss(&logits);
        logits.data[i] = orig - eps;
        let lm = only_loss(&logits);
        logits.data[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (num - grad.data[i]).abs() < 1e-3,
            "grad[{i}]: num {num} vs {}",
            grad.data[i]
        );
    }
}
