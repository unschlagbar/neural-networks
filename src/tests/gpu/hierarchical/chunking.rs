//! A chunked backbone and capped groups against the plain path.

use super::*;
use crate::gpu::mlstm::FUSED_MAX_L;
use std::range::Range;

/// Chunking the backbone's word axis is a pure memory change: the recurrent state
/// crosses the chunk borders forwards and the BPTT state crosses them backwards, so
/// the arithmetic is the unchunked sweep's, refactored.
#[test]
fn backbone_chunked_matches_unchunked() {
    chunked_vs_unchunked(12, 4);
}

/// The same comparison with each backbone chunk *longer* than the mLSTM's `L`, so
/// a cell call runs several internal chunks and the state crossing the call border
/// is a scanned one: the path the real config takes.
#[test]
fn backbone_chunked_matches_unchunked_multi_mlstm_chunk() {
    let chunk = FUSED_MAX_L * 3 / 2;
    chunked_vs_unchunked(chunk * 3, chunk);
}

fn chunked_vs_unchunked(nwords: usize, chunk: usize) {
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
    let tokens: Vec<usize> = (0..nwords * 2).map(|i| 1 + i % 9).collect();
    let words: Vec<Range<usize>> = (0..nwords)
        .map(|w| Range {
            start: w * 2,
            end: w * 2 + 2,
        })
        .collect();

    let run = |chunk: usize| -> (f32, Vec<f32>, Vec<f32>) {
        let mut model = Hierarchical::new(&gpu, cfg);
        let seed = std::env::temp_dir().join(format!("gpu_chunk_seed_{nwords}.hier"));
        let seed = seed.to_str().unwrap();
        if chunk != usize::MAX {
            model.save(&gpu, seed).expect("save seed");
        } else {
            model = Hierarchical::load(&gpu, seed, cfg.w_token).expect("load seed");
        }
        model.bb_chunk = Some(chunk);
        let loss = model.forward_backward(&gpu, &tokens, &words);
        let table: Vec<f32> = model.dtable.to_host(&gpu).data.to_vec();
        let mut bb: Vec<f32> = Vec::new();
        for blk in model.bb_blocks.iter_mut() {
            for g in blk.grads() {
                bb.extend_from_slice(&g.to_host(&gpu).data);
            }
        }
        (loss, table, bb)
    };

    let (loss_c, table_c, front_c) = run(chunk);
    let (loss_u, table_u, front_u) = run(usize::MAX);

    let slab = if gpu.kernels.slab_bf16 { 8.0 } else { 1.0 };
    assert!(
        (loss_c - loss_u).abs() < 2e-4 * slab,
        "chunked loss {loss_c} != unchunked loss {loss_u}"
    );
    let check = |c: &Vec<f32>, u: &Vec<f32>, what: &str| {
        let scale = c
            .iter()
            .chain(u.iter())
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(1e-12);
        let worst = c
            .iter()
            .zip(u)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
            / scale;
        assert!(
            worst < 2e-2 * slab,
            "{what} gradient diverged: worst {worst} relative to magnitude {scale}"
        );
    };
    check(&table_c, &table_u, "tied table");
    check(&front_c, &front_u, "backbone blocks");
}

/// A backbone sweep of three or more chunks must give the same gradients as one.
#[test]
fn backbone_three_chunks_match_unchunked() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 64,
        hc: 256,
        wh: 768,
        enc_blocks: 1,
        // Block 0 is sLSTM under the `i % 4` rule — the cell with the fused loop.
        bb_blocks: 2,
        dec_blocks: 1,
        heads: 8,
        dqk: 96,
        w_token: 63,
        cap: 30.0,
    };
    // 384 decoded words in chunks of 128: three chunks, each well over FUSED_MIN_T.
    let words_n = 385;
    let tokens: Vec<usize> = (0..words_n * 2).map(|i| 1 + i % 9).collect();
    let words: Vec<Range<usize>> = (0..words_n)
        .map(|w| Range {
            start: w * 2,
            end: w * 2 + 2,
        })
        .collect();

    let run = |chunk: usize| -> (f32, Vec<f32>, Vec<f32>) {
        let mut model = Hierarchical::new(&gpu, cfg);
        let seed = std::env::temp_dir().join("gpu_three_chunk_seed.hier");
        let seed = seed.to_str().unwrap();
        if chunk != usize::MAX {
            model.save(&gpu, seed).expect("save seed");
        } else {
            model = Hierarchical::load(&gpu, seed, cfg.w_token).expect("load seed");
        }
        model.bb_chunk = Some(chunk);
        let loss = model.forward_backward(&gpu, &tokens, &words);
        let table: Vec<f32> = model.dtable.to_host(&gpu).data.to_vec();
        let front: Vec<f32> = model.bb_front.dw.to_host(&gpu).data.to_vec();
        (loss, table, front)
    };

    let (loss_c, table_c, front_c) = run(128);
    let (loss_u, table_u, front_u) = run(usize::MAX);

    assert!(
        loss_c.is_finite() && table_c.iter().all(|v| v.is_finite()),
        "three-chunk sweep produced a non-finite loss/gradient (loss {loss_c})"
    );
    let slab = if gpu.kernels.slab_bf16 { 8.0 } else { 1.0 };
    // Relative and loose: what must be caught is a NaN or an order-of-magnitude miss.
    assert!(
        (loss_c - loss_u).abs() < 1e-3 * slab * loss_u.abs().max(1.0),
        "three-chunk loss {loss_c} != unchunked loss {loss_u}"
    );
    let check = |c: &Vec<f32>, u: &Vec<f32>, what: &str| {
        assert!(
            c.iter().all(|v| v.is_finite()),
            "{what} gradient has a non-finite entry"
        );
        let norm = |v: &Vec<f32>| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let (nc, nu) = (norm(c), norm(u));
        let rel = (nc - nu).abs() / nu.max(1e-12);
        assert!(
            rel < 5e-2 * slab,
            "{what} gradient norm diverged: {nc} vs {nu} ({rel} relative)"
        );
    };
    check(&table_c, &table_u, "tied table");
    check(&front_c, &front_u, "bb_front");
}

/// Capping a group's rows is a pure batching change: splitting one length group
/// into several same-shape rectangles must give the same loss AND the same
/// gradients as running it whole.
#[test]
fn group_cap_matches_uncapped() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 12,
        hc: 16,
        wh: 24,
        enc_blocks: 1,
        bb_blocks: 2,
        dec_blocks: 1,
        heads: 2,
        dqk: 8,
        w_token: 11,
        cap: 30.0,
    };
    let tokens: Vec<usize> = (0..48).map(|i| 1 + i % 9).collect();
    let words: Vec<Range<usize>> = (0..24)
        .map(|w| Range {
            start: w * 2,
            end: w * 2 + 2,
        })
        .collect();

    let run = |cap: usize| -> (f32, Vec<f32>) {
        let mut model = Hierarchical::new(&gpu, cfg);
        let seed = std::env::temp_dir().join("gpu_groupcap_seed.hier");
        let seed = seed.to_str().unwrap();
        if cap == 0 {
            model.save(&gpu, seed).expect("save seed");
        } else {
            model = Hierarchical::load(&gpu, seed, cfg.w_token).expect("load seed");
        }
        model.group_cap = Some(cap);
        let loss = model.forward_backward(&gpu, &tokens, &words);
        let g: Vec<f32> = model.dtable.to_host(&gpu).data.to_vec();
        (loss, g)
    };

    let (loss_whole, g_whole) = run(0); // uncapped: one group
    let (loss_split, g_split) = run(9); // forces several pieces per group

    assert!(
        (loss_whole - loss_split).abs() < 1e-5,
        "capped loss {loss_split} != uncapped {loss_whole}"
    );
    let scale = g_whole
        .iter()
        .chain(g_split.iter())
        .fold(0.0f32, |m, v| m.max(v.abs()))
        .max(1e-12);
    let worst = g_whole
        .iter()
        .zip(&g_split)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / scale;
    assert!(worst < 1e-4, "capped gradient diverged by {worst}");
}
