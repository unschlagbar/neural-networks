//! Training end to end: memorizing, checkpoints, determinism and the per-word loss.

use super::*;
use crate::checkpoint::BlockKind;
use crate::cpu::optim::AdamCfg;
use std::range::Range;

/// The GPU hierarchical stack must actually learn: memorize one tiny window,
/// driving the decode loss down. Exercises the full wiring — tied char table
/// (encoder input + decoder char slots), backbone context injection at the
/// decoder's slot 0, the [W]-step readout, masked CE and AdamW across stages.
#[test]
fn hierarchical_memorizes_and_checkpoints() {
    memorizes_and_checkpoints(false);
}

/// The same with a KronLSTM in the backbone and as the decoder's block.
#[test]
fn hierarchical_memorizes_and_checkpoints_kron() {
    memorizes_and_checkpoints(true);
}

fn memorizes_and_checkpoints(kron: bool) {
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
    // A mixed backbone, so the checkpoint has to carry more than the config.
    let mut layout = Layout::standard(&cfg);
    layout.backbone[0] = BlockKind::SLstm;
    if kron {
        // Both tags: with and without the SiLU on q, k, v.
        layout.backbone[1] = BlockKind::KronLstm {
            heads: cfg.heads,
            silu: true,
        };
        layout.decoder[0] = BlockKind::KronLstm {
            heads: crate::checkpoint::CHAR_HEADS,
            silu: false,
        };
    }
    let mut model = Hierarchical::with_layout(&gpu, cfg, layout);

    let tokens = vec![1usize, 2, 3, 4, 5, 6, 7, 1, 2, 3];
    let words = vec![
        Range { start: 0, end: 3 },
        Range { start: 3, end: 5 },
        Range { start: 5, end: 8 },
        Range { start: 8, end: 10 },
    ];

    let mut opt = AdamCfg::new(5e-3, 0.0);
    let first = model.forward_backward(&gpu, &tokens, &words);
    for _ in 0..250 {
        let _ = model.forward_backward(&gpu, &tokens, &words);
        opt.t += 1;
        model.step(&gpu, &opt);
    }
    let last = model.forward_backward(&gpu, &tokens, &words);
    assert!(
        last < first * 0.4,
        "decode loss did not fall: {first} -> {last}"
    );

    let path = std::env::temp_dir().join(format!("gpu_hier_test_{kron}.ckpt"));
    let path = path.to_str().unwrap();
    model.seen.add_pretrain(tokens.len(), words.len());
    model.seen.add_sft(10, 4, 6, 2);
    model.save(&gpu, path).expect("save");
    let mut back = Hierarchical::load(&gpu, path, cfg.w_token).expect("load");
    assert_eq!(back.cfg, cfg, "config did not survive the round-trip");
    assert_eq!(
        back.layout, model.layout,
        "layout did not survive the round-trip"
    );
    assert_eq!(back.step_count, model.step_count, "step count lost");
    assert_eq!(back.seen, model.seen, "data counters lost");
    let bits = |m: &mut Hierarchical| -> Vec<Vec<u32>> {
        m.param_slots()
            .iter()
            .map(|s| {
                s.param
                    .to_host(&gpu)
                    .data
                    .iter()
                    .map(|x| x.to_bits())
                    .collect()
            })
            .collect()
    };
    assert!(
        bits(&mut back) == bits(&mut model),
        "a parameter changed in the round-trip"
    );
    let reloaded = back.forward_backward(&gpu, &tokens, &words);
    // `last` left gradients in `model`; `back` starts from none.
    model.zero_grad(&gpu);
    let again = model.forward_backward(&gpu, &tokens, &words);
    assert_eq!(
        reloaded.to_bits(),
        again.to_bits(),
        "reloaded model gives a different loss: {again} -> {reloaded}"
    );

    assert_eq!(back.adam_t, 0, "load alone must not restore moments");
    assert_eq!(back.load_moments(&gpu, path).expect("moments"), Some(opt.t));
    let moments = |m: &Hierarchical| -> Vec<u8> {
        let mut out = Vec::new();
        for (_, a) in m.arenas.as_ref().unwrap().stages() {
            a.write_moments(&gpu, &mut out).unwrap();
        }
        out
    };
    assert!(
        moments(&back) == moments(&model),
        "a moment changed in the round-trip"
    );
    opt.t += 1;
    model.step(&gpu, &opt);
    back.step(&gpu, &opt);
    assert!(
        bits(&mut back) == bits(&mut model),
        "a resumed step differs"
    );

    assert!(
        Hierarchical::load(&gpu, path, cfg.w_token + 1).is_err(),
        "[W] mismatch accepted"
    );
    let _ = std::fs::remove_file(path);
}

/// The same window, run twice, must give bit-identical losses.
#[test]
fn repeated_forward_backward_is_deterministic() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 12,
        hc: 256,
        wh: 768,
        enc_blocks: 4,
        bb_blocks: 8,
        dec_blocks: 4,
        heads: 8,
        dqk: 96,
        w_token: 11,
        cap: 30.0,
    };
    let mut tokens: Vec<usize> = Vec::new();
    let mut words: Vec<Range<usize>> = Vec::new();
    for w in 0..1024 {
        let s = tokens.len();
        let len = 1 + (w * 7 + w / 3) % 16;
        for k in 0..len {
            tokens.push(1 + (k + w) % 9);
        }
        words.push(Range {
            start: s,
            end: tokens.len(),
        });
    }

    let mut model = Hierarchical::new(&gpu, cfg);
    let first = model.forward_backward(&gpu, &tokens, &words);
    for rep in 1..4 {
        let got = model.forward_backward(&gpu, &tokens, &words);
        assert_eq!(
            got.to_bits(),
            first.to_bits(),
            "rep {rep}: loss {got} != {first} — nondeterministic forward/backward"
        );
    }
}

/// `word_loss` is the window's summed NLL re-averaged over words instead of
/// rows, so it must equal the char loss scaled by the true rows-per-word ratio.
#[test]
fn word_loss_is_char_loss_rescaled_by_rows_per_word() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 12,
        hc: 32,
        wh: 48,
        enc_blocks: 2,
        bb_blocks: 2,
        dec_blocks: 2,
        heads: 4,
        dqk: 8,
        w_token: 11,
        cap: 30.0,
    };
    let mut tokens: Vec<usize> = Vec::new();
    let mut words: Vec<Range<usize>> = Vec::new();
    for w in 0..32 {
        let s = tokens.len();
        let len = 1 + (w * 5) % 7;
        for k in 0..len {
            tokens.push(1 + (k + w) % 9);
        }
        words.push(Range {
            start: s,
            end: tokens.len(),
        });
    }

    let mut model = Hierarchical::new(&gpu, cfg);
    let char_loss = model.forward_backward(&gpu, &tokens, &words);
    let word_loss = model.last_word_loss();

    // Word 0 is encode-only; every decoded word contributes its chars plus [W].
    let decoded = &words[1..];
    let rows: usize = decoded.iter().map(|r| r.end - r.start + 1).sum();
    let expect = char_loss * rows as f32 / decoded.len() as f32;
    assert!(
        (word_loss - expect).abs() <= 1e-4 * expect.abs().max(1.0),
        "word_loss {word_loss} != {expect} (char {char_loss}, {rows} rows, {} words)",
        decoded.len()
    );
    assert_eq!(model.last_rows(), rows);
    assert_eq!(model.last_scored_tokens(), tokens.len() - words[0].end);

    let starts = [0usize, 9, 21, 32];
    let scored: Vec<&Range<usize>> = (0..decoded.len())
        .filter(|&w| !starts.iter().any(|&d| w + 1 == d || w + 2 == d))
        .map(|w| &decoded[w])
        .collect();
    model.set_doc_starts(&starts);
    let char_loss = model.forward_backward(&gpu, &tokens, &words);
    let rows: usize = scored.iter().map(|r| r.end - r.start + 1).sum();
    let bytes: usize = scored.iter().map(|r| r.end - r.start).sum();
    assert_eq!(scored.len(), decoded.len() - 5, "borders mask 5 words here");
    assert_eq!(model.last_rows(), rows);
    assert_eq!(model.last_scored_tokens(), bytes);
    let expect = char_loss * rows as f32 / scored.len() as f32;
    let word_loss = model.last_word_loss();
    assert!(
        (word_loss - expect).abs() <= 1e-4 * expect.abs().max(1.0),
        "bordered word_loss {word_loss} != {expect}"
    );
}
