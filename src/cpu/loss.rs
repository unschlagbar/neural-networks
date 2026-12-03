//! Fused softmax + cross-entropy over a batch of logit rows.

use crate::tensor::Tensor;

/// Row-wise softmax of a `[B, C]` logits tensor (numerically stabilized).
pub fn softmax_rows(logits: &Tensor) -> Tensor {
    let c = logits.cols();
    let mut out = Tensor::zeros(&[logits.rows(), c]);
    for (row_in, row_out) in logits.data.chunks(c).zip(out.data.chunks_mut(c)) {
        let max = row_in.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for (o, &z) in row_out.iter_mut().zip(row_in) {
            let e = (z - max).exp();
            *o = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        row_out.iter_mut().for_each(|o| *o *= inv);
    }
    out
}

/// Cross-entropy of one row: writes `(softmax − onehot) · scale` into `grad` and
/// returns `−ln p_target`. The target's gradient is `−Σ_{j≠t} p_j`, not `p_t − 1`:
/// once every margin passes ~16.6 the fp32 `sum` rounds to 1 and `p_t − 1` would be
/// exactly 0 while the other entries stay positive.
pub fn ce_row(logits: &[f32], grad: &mut [f32], t: usize, scale: f32) -> f32 {
    debug_assert!(t < logits.len(), "target {t} out of range for {} classes", logits.len());
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut sum, mut off) = (0.0, 0.0);
    for (j, (g, &z)) in grad.iter_mut().zip(logits).enumerate() {
        let e = (z - max).exp();
        *g = e;
        sum += e;
        if j != t {
            off += e;
        }
    }
    let inv = 1.0 / sum;
    grad.iter_mut().for_each(|g| *g *= inv);
    grad[t] = -off * inv;
    grad.iter_mut().for_each(|g| *g *= scale);
    if logits[t] == max {
        off.ln_1p()
    } else {
        (max - logits[t]) + sum.ln()
    }
}

/// Mean cross-entropy loss and its gradient w.r.t. the logits.
pub fn softmax_cross_entropy(logits: &Tensor, targets: &[usize]) -> (f32, Tensor) {
    let (b, c) = (logits.rows(), logits.cols());
    assert_eq!(
        targets.len(),
        b,
        "softmax_cross_entropy — targets len != batch"
    );

    let mut grad = Tensor::zeros(&[b, c]);
    let inv_b = 1.0 / b as f32;
    let mut loss = 0.0;
    for ((row, g), &t) in logits.data.chunks(c).zip(grad.data.chunks_mut(c)).zip(targets) {
        loss += ce_row(row, g, t, inv_b);
    }
    (loss * inv_b, grad)
}

#[cfg(test)]
#[path = "../tests/cpu/loss.rs"]
mod tests;
