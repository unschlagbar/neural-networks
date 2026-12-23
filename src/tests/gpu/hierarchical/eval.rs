//! Forward-only evaluation against the training path.

use super::*;
use crate::cpu::optim::AdamCfg;
use std::range::Range;

/// A forward-only window must not leave anything on the host stack.
#[test]
fn eval_loss_parks_nothing_on_the_host() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 9,
        hc: 16,
        wh: 24,
        enc_blocks: 1,
        bb_blocks: 2,
        dec_blocks: 1,
        heads: 2,
        dqk: 8,
        w_token: 8,
        cap: 30.0,
    };
    let mut model = Hierarchical::new(&gpu, cfg);
    model.set_offload(&gpu, true);

    let window = |n: usize| {
        let mut tokens = Vec::new();
        let mut words = Vec::new();
        for w in 0..n {
            let start = tokens.len();
            for k in 0..2 + w % 3 {
                tokens.push(1 + (w + k) % 7);
            }
            words.push(Range {
                start,
                end: tokens.len(),
            });
        }
        (tokens, words)
    };

    let (t1, w1) = window(6);
    let (t2, w2) = window(9);
    let _ = model.eval_loss(&gpu, &t1, &w1);
    let _ = model.eval_loss(&gpu, &t2, &w2);
    let steady = model.parked_host_bytes();
    for _ in 0..3 {
        let _ = model.eval_loss(&gpu, &t1, &w1);
        let _ = model.eval_loss(&gpu, &t2, &w2);
    }
    assert_eq!(
        model.parked_host_bytes(),
        steady,
        "eval_loss is leaving parked host memory behind"
    );
}

/// `eval_loss` must report exactly what `forward_backward` reports — it is the
/// same forward, and a validation number that drifts from the training one is
/// worse than no number. Also pins that it leaves no gradient behind: a step
/// taken after an eval-only window must not move the weights.
#[test]
fn eval_loss_matches_forward_backward_and_leaves_no_grad() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 9,
        hc: 16,
        wh: 24,
        enc_blocks: 1,
        bb_blocks: 2,
        dec_blocks: 1,
        heads: 2,
        dqk: 8,
        w_token: 8,
        cap: 30.0,
    };
    let mut model = Hierarchical::new(&gpu, cfg);
    let tokens = vec![1usize, 2, 3, 4, 5, 6, 7, 1, 2, 3];
    let words = vec![
        Range { start: 0, end: 3 },
        Range { start: 3, end: 5 },
        Range { start: 5, end: 8 },
        Range { start: 8, end: 10 },
    ];

    // A trained-on model, so the comparison is not between two untrained noises.
    let mut opt = AdamCfg::new(5e-3, 0.0);
    for _ in 0..20 {
        let _ = model.forward_backward(&gpu, &tokens, &words);
        opt.t += 1;
        model.step(&gpu, &opt);
    }

    // The loop ended on a step, so the accumulators are empty here.
    let before = model.grad_signature(&gpu);
    let eval = model.eval_loss(&gpu, &tokens, &words);
    let eval_words = model.last_word_loss();
    let eval_rows = model.last_rows();
    assert_eq!(
        model.grad_signature(&gpu),
        before,
        "eval_loss wrote into the gradient accumulators"
    );

    // Same weights: only `step` moves them, and none is taken in between.
    let train = model.forward_backward(&gpu, &tokens, &words);
    assert_eq!(eval, train, "eval loss differs from the training forward");
    assert_eq!(model.last_word_loss(), eval_words, "word loss differs");
    assert_eq!(model.last_rows(), eval_rows, "scored row count differs");
}
