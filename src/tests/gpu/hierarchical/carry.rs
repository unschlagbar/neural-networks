//! State carried from one window into the next.

use super::*;
use crate::tensor::Tensor;
use std::range::Range;

/// Two windows run back to back with the state carried must decode the second one
/// exactly as one long window decodes its tail.
#[test]
fn carried_window_decodes_like_one_long_window() {
    carry_vs_long_window(usize::MAX, false);
}

/// The same with a backbone chunked *inside* each window, which is the shape the
/// real config runs: the carry then has to cross a window border whose two sides
/// are already carrying across chunk borders of their own.
#[test]
fn carried_window_decodes_like_one_long_window_chunked() {
    carry_vs_long_window(8, false);
}

/// The carried window with KronLSTM blocks in every stage, chunked so a call
/// starts inside a carried sweep.
#[test]
fn carried_window_decodes_like_one_long_window_kron() {
    carry_vs_long_window(8, true);
}

/// Rows handed in that are exactly what the text encoder makes decode the
/// window exactly as the encoder alone, and their gradient is the one the
/// backbone sends to those rows when everything is given.
#[test]
fn mixed_rows_from_the_encoder_change_nothing() {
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
    let tokens = vec![1usize, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5];
    let words: Vec<Range<usize>> = (0..6)
        .map(|w| Range {
            start: w * 2,
            end: w * 2 + 2,
        })
        .collect();
    let all = model.encode_embeds(&gpu, &tokens, &words);
    let all_host = all.to_host(&gpu).data;
    let rows = [1usize, 3, 4];
    let picked: Vec<f32> = rows
        .iter()
        .flat_map(|&r| all_host[r * 16..(r + 1) * 16].to_vec())
        .collect();
    let picked = GTensor::from_host(&gpu, &Tensor::new(&[3, 16], picked));

    let plain = model.eval_loss(&gpu, &tokens, &words);
    let mut d = GTensor::zeros(&gpu, &[3, 16]);
    let mixed = model.train_window(
        &gpu,
        Window::new(&tokens, &words).given(Given::Rows {
            embeds: &picked,
            rows: &rows,
            d: Some(&mut d),
        }),
    );
    assert_eq!(mixed, plain, "encoder rows handed back decode differently");

    let mut d_all = GTensor::zeros(&gpu, &[5, 16]);
    model.train_window(
        &gpu,
        Window::new(&tokens, &words).given(Given::All(&all, Some(&mut d_all))),
    );
    let (d, d_all) = (d.to_host(&gpu).data, d_all.to_host(&gpu).data);
    for (i, &r) in rows.iter().enumerate() {
        assert_eq!(
            &d[i * 16..(i + 1) * 16],
            &d_all[r * 16..(r + 1) * 16],
            "row {r}"
        );
    }
}

/// A window of another sequence run between two carried windows, with the
/// carried state stashed around it, leaves the second window's loss exactly
/// as it was — and without the stash, it does not.
#[test]
fn a_stashed_window_in_between_leaves_the_carry_alone() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 12,
        hc: 16,
        wh: 24,
        enc_blocks: 1,
        bb_blocks: 3,
        dec_blocks: 1,
        heads: 2,
        dqk: 8,
        w_token: 11,
        cap: 30.0,
    };
    let words = |n: usize| -> Vec<Range<usize>> {
        (0..n)
            .map(|w| Range {
                start: w * 2,
                end: w * 2 + 2,
            })
            .collect()
    };
    let a: Vec<usize> = (0..40).map(|i| 1 + i % 9).collect();
    let b: Vec<usize> = (0..40).map(|i| 1 + (i * 5) % 9).collect();
    let other: Vec<usize> = (0..30).map(|i| 1 + (i * 7) % 10).collect();
    let seed = std::env::temp_dir().join("gpu_stash_carry_seed.hier");
    let seed = seed.to_str().unwrap();
    Hierarchical::new(&gpu, cfg)
        .save(&gpu, seed)
        .expect("save seed");
    let run = |between: Option<bool>| -> f32 {
        let mut m = Hierarchical::load(&gpu, seed, cfg.w_token).expect("load seed");
        m.set_stateful(true);
        let _ = m.forward_backward(&gpu, &a, &words(20));
        if let Some(stash) = between {
            let saved = stash.then(|| m.stash_carried(&gpu));
            let _ = m.forward_backward(&gpu, &other, &words(15));
            if let Some(saved) = saved {
                m.restore_carried(saved);
            }
        }
        m.set_continues(true);
        m.forward_backward(&gpu, &b, &words(20))
    };
    let direct = run(None);
    let stashed = run(Some(true));
    let clobbered = run(Some(false));
    assert_eq!(
        stashed, direct,
        "the stashed window changed the carried state"
    );
    assert_ne!(
        clobbered, direct,
        "the window in between never touched the state"
    );
}

fn carry_vs_long_window(chunk: usize, kron: bool) {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 12,
        hc: 16,
        wh: 24,
        enc_blocks: 1,
        bb_blocks: 3,
        dec_blocks: 1,
        heads: 2,
        dqk: 8,
        w_token: 11,
        cap: 30.0,
    };
    // Two `n`-word windows overlapping by one, two tokens per word.
    let n = 24;
    let total = 2 * n - 1;
    let tokens: Vec<usize> = (0..total * 2).map(|i| 1 + i % 9).collect();
    let words: Vec<Range<usize>> = (0..total)
        .map(|w| Range {
            start: w * 2,
            end: w * 2 + 2,
        })
        .collect();
    let second: Vec<Range<usize>> = words[n - 1..]
        .iter()
        .map(|w| Range {
            start: w.start - (n - 1) * 2,
            end: w.end - (n - 1) * 2,
        })
        .collect();

    let seed = std::env::temp_dir().join(format!("gpu_window_carry_seed_{chunk}_{kron}.hier"));
    let seed = seed.to_str().unwrap();
    let mask: Vec<bool> = (0..words.len() - 1).map(|w| w >= n - 1).collect();
    let slab = if gpu.kernels.slab_bf16 { 8.0 } else { 1.0 };

    // The init is random, and some draws barely use the carry: those cannot show
    // that it was the carry the first assert measured, so draw again.
    let mut effect = (0.0, 0.0, 0.0);
    for _ in 0..4 {
        Hierarchical::with_layout(&gpu, cfg, layout_of(&cfg, kron))
            .save(&gpu, seed)
            .expect("save seed");
        let fresh = || {
            let mut m = Hierarchical::load(&gpu, seed, cfg.w_token).expect("load seed");
            // Per-instance, so this test does not race the rest of the suite.
            m.bb_chunk = Some(chunk);
            m
        };
        let whole = fresh().train_window(&gpu, Window::new(&tokens, &words).mask(Some(&mask)));
        let run = |stateful: bool| -> f32 {
            let mut model = fresh();
            model.set_stateful(stateful);
            let _ = model.forward_backward(&gpu, &tokens[..n * 2], &words[..n]);
            model.set_continues(true);
            model.forward_backward(&gpu, &tokens[(n - 1) * 2..], &second)
        };
        let carried = run(true);
        let restarted = run(false);

        let drift = (carried - whole).abs();
        assert!(
            drift < 2e-4 * slab,
            "carried window loss {carried} != masked whole-window loss {whole}"
        );
        effect = (restarted, whole, drift);
        if (restarted - whole).abs() > 10.0 * drift.max(1e-6) {
            break;
        }
    }
    let _ = std::fs::remove_file(seed);
    let (restarted, whole, drift) = effect;
    assert!(
        (restarted - whole).abs() > 10.0 * drift.max(1e-6),
        "restarting the backbone changed nothing ({restarted} vs {whole}) — \
             the carry cannot be what the first assert measured"
    );
}
