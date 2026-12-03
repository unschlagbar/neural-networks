use super::Linear;
use super::loss::softmax_cross_entropy;
use crate::tensor::Tensor;

/// End-to-end batched training smoke test: a single Linear + softmax must
/// learn a linearly separable 3-class mapping, driving the loss down.
#[test]
fn linear_softmax_learns_toy_task() {
    let (batch, features, classes) = (30, 2, 3);
    let mut lin = Linear::new(features, classes);

    let mut xs = Vec::with_capacity(batch * features);
    let mut ys = Vec::with_capacity(batch);
    for i in 0..batch {
        let a = (i as f32 / batch as f32) * 6.0 - 3.0;
        let b = ((i * 7) % batch) as f32 / batch as f32 * 6.0 - 3.0;
        xs.push(a);
        xs.push(b);
        // Three bands by the value of a+b.
        let s = a + b;
        ys.push(if s < -1.0 {
            0
        } else if s < 1.0 {
            1
        } else {
            2
        });
    }
    let x = Tensor::new(&[batch, features], xs);

    let first = softmax_cross_entropy(&lin.forward(&x), &ys).0;
    for _ in 0..400 {
        let logits = lin.forward(&x);
        let (_loss, dlogits) = softmax_cross_entropy(&logits, &ys);
        lin.backward(&dlogits);
        lin.sgd_step(0.5);
    }
    let last = softmax_cross_entropy(&lin.forward(&x), &ys).0;

    assert!(
        last < first * 0.5,
        "loss did not fall enough: {first} -> {last}"
    );
    assert!(last < 0.7, "final loss too high: {last}");
}
