//! Documents packed into one window against each in its own window.

use super::*;
use std::range::Range;

/// A window packing two documents must decode the second exactly as a window
/// holding that document alone does.
#[test]
fn packed_document_decodes_like_its_own_window() {
    packed_vs_own_window(usize::MAX, false);
}

/// The same with the backbone chunked, the shape the real config runs: the border
/// then falls inside a chunk, among chunk borders that must keep carrying, and
/// the chunks are short enough that the sLSTM takes its per-step loop.
#[test]
fn packed_document_decodes_like_its_own_window_chunked() {
    packed_vs_own_window(8, false);
}

/// A packed document restarts KronLSTM blocks too, unchunked and chunked.
#[test]
fn packed_document_decodes_like_its_own_window_kron() {
    packed_vs_own_window(usize::MAX, true);
    packed_vs_own_window(8, true);
}

fn packed_vs_own_window(chunk: usize, kron: bool) {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 12,
        hc: 16,
        wh: 24,
        enc_blocks: 1,
        // Five, so block 4 is an sLSTM: both cells restart at the border.
        bb_blocks: 5,
        dec_blocks: 1,
        heads: 2,
        dqk: 8,
        w_token: 11,
        cap: 30.0,
    };
    // Two documents of `a` and `b` words packed back to back, two tokens per word.
    let (a, b) = (20, 24);
    let tokens: Vec<usize> = (0..(a + b) * 2).map(|i| 1 + i % 9).collect();
    let words: Vec<Range<usize>> = (0..a + b)
        .map(|w| Range {
            start: w * 2,
            end: w * 2 + 2,
        })
        .collect();
    let second: Vec<Range<usize>> = words[a..]
        .iter()
        .map(|w| Range {
            start: w.start - a * 2,
            end: w.end - a * 2,
        })
        .collect();

    let seed = std::env::temp_dir().join(format!("gpu_packed_docs_seed_{chunk}_{kron}.hier"));
    let seed = seed.to_str().unwrap();
    Hierarchical::with_layout(&gpu, cfg, layout_of(&cfg, kron))
        .save(&gpu, seed)
        .expect("save seed");
    let fresh = || {
        let mut m = Hierarchical::load(&gpu, seed, cfg.w_token).expect("load seed");
        // Per-instance, so this test does not race the rest of the suite.
        m.bb_chunk = Some(chunk);
        m
    };

    let mut own_model = fresh();
    let own = own_model.forward_backward(&gpu, &tokens[a * 2..], &second);
    let own_grads = own_model.grad_values(&gpu);
    let mask: Vec<bool> = (0..words.len() - 1).map(|w| w >= a).collect();

    let run = |declare: bool| -> (f32, Vec<(String, Vec<f32>)>) {
        let mut model = fresh();
        if declare {
            model.set_doc_starts(&[0, a]);
        }
        let loss = model.train_window(&gpu, Window::new(&tokens, &words).mask(Some(&mask)));
        (loss, model.grad_values(&gpu))
    };
    let (packed, packed_grads) = run(true);
    let (unbroken, _) = run(false);

    let by_hand: Vec<bool> = (0..words.len() - 1)
        .map(|w| w + 1 != a && w + 2 != a)
        .collect();
    let derived = {
        let mut model = fresh();
        model.set_doc_starts(&[0, a]);
        model.forward_backward(&gpu, &tokens, &words)
    };
    let spelled = {
        let mut model = fresh();
        model.set_doc_starts(&[0, a]);
        model.train_window(&gpu, Window::new(&tokens, &words).mask(Some(&by_hand)))
    };

    let slab = if gpu.kernels.slab_bf16 { 8.0 } else { 1.0 };
    let drift = (packed - own).abs();
    assert!(
        drift < 2e-4 * slab,
        "packed document loss {packed} != own-window loss {own}"
    );
    assert!(
        (unbroken - own).abs() > 10.0 * drift.max(1e-6),
        "leaving the border undeclared changed nothing ({unbroken} vs {own}) — \
             the reset cannot be what the first assert measured"
    );
    assert!(
        (spelled - derived).abs() < 2e-4 * slab,
        "spelling the border mask out changed the loss ({spelled} vs {derived}) — \
             `doc_starts` does not mask everything at the border"
    );
    for ((name, got), (_, want)) in packed_grads.iter().zip(&own_grads) {
        let scale = got
            .iter()
            .chain(want)
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(1e-12);
        let worst = got
            .iter()
            .zip(want)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max)
            / scale;
        assert!(
            worst < 2e-2 * slab,
            "{name}: packed gradient differs from the own window's by {worst} of {scale}"
        );
    }
}
