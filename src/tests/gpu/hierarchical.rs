use super::*;

/// The stage split must be a partition of the model, in the order the flat
/// enumeration reports. A slot that lands in two stages is stepped twice a step;
/// one that lands in none is never stepped at all and never has its gradient
/// cleared — and neither shows up as anything but slightly wrong training.
#[test]
fn the_stage_split_partitions_the_model() {
    let Some(gpu) = super::super::test_gpu() else {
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

    let lens =
        |slots: Vec<ParamSlot<'_>>| -> Vec<usize> { slots.iter().map(|s| s.param.len()).collect() };
    let StageSlots {
        encoder,
        backbone,
        decoder,
    } = model.param_slots_by_stage();
    let (enc, bb, dec) = (lens(encoder), lens(backbone), lens(decoder));
    for (name, stage) in [("encoder", &enc), ("backbone", &bb), ("decoder", &dec)] {
        assert!(!stage.is_empty(), "{name} owns no parameters");
    }

    let split: Vec<usize> = enc.iter().chain(&bb).chain(&dec).copied().collect();
    assert_eq!(split, lens(model.param_slots()));
}

/// A stage takes its own rate and decay off the schedule and nothing else: the
/// moments' betas and the step count bias correction reads are shared, so the
/// three stages stay on one curve.
#[test]
fn stage_cfg_changes_the_rate_and_the_decay_only() {
    let mut base = AdamCfg::new(1e-4, 0.03);
    base.t = 7;
    let scaled = stage_cfg(&base, 4.0, 0.01);
    assert_eq!(scaled.lr, 4e-4);
    assert_eq!(scaled.weight_decay, 0.01);
    assert_eq!(scaled.beta1, base.beta1);
    assert_eq!(scaled.beta2, base.beta2);
    assert_eq!(scaled.eps, base.eps);
    assert_eq!(scaled.clip, base.clip);
    assert_eq!(scaled.t, base.t);
}

/// A forward-only window must not leave anything on the host stack.
#[test]
fn eval_loss_parks_nothing_on_the_host() {
    let Some(gpu) = super::super::test_gpu() else {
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
    let Some(gpu) = super::super::test_gpu() else {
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

/// `encode_embeds` hands back what the window itself would encode, and a
/// student distilled from a teacher reading the very same input sees its
/// gradient scaled by `1 − α`: there `p_t = p_s`, so the soft target only
/// moves `y` towards the student's own prediction.
#[test]
fn encode_embeds_and_distillation_from_an_identical_teacher() {
    let Some(gpu) = super::super::test_gpu() else {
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
    let tokens = vec![1usize, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4];
    let words = vec![
        Range { start: 0, end: 3 },
        Range { start: 3, end: 5 },
        Range { start: 5, end: 8 },
        Range { start: 8, end: 9 },
        Range { start: 9, end: 11 },
    ];
    let mask = [false, true, true, true];

    let text = model.eval_loss_masked(&gpu, &tokens, &words, Some(&mask));
    let embeds = model.encode_embeds(&gpu, &tokens, &words);
    let given = model.eval_loss_embeds(&gpu, &embeds, &tokens, &words, Some(&mask));
    assert_eq!(text, given, "encoded embeddings decode differently");

    let mut plain = GTensor::zeros(&gpu, &[4, 16]);
    model.forward_backward_embeds(&gpu, &embeds, &tokens, &words, Some(&mask), &mut plain);
    let alpha = 0.25;
    model.record_distill();
    model.eval_loss_masked(&gpu, &tokens, &words, Some(&mask));
    let targets = model.take_distill();
    model.apply_distill(targets, alpha);
    let mut distilled = GTensor::zeros(&gpu, &[4, 16]);
    let loss =
        model.forward_backward_embeds(&gpu, &embeds, &tokens, &words, Some(&mask), &mut distilled);
    model.end_distill();
    assert_eq!(
        loss, text,
        "the reported loss is the CE against the transcript"
    );

    let (plain, distilled) = (plain.to_host(&gpu).data, distilled.to_host(&gpu).data);
    let norm = plain.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(norm > 0.0);
    let err = plain
        .iter()
        .zip(&distilled)
        .map(|(p, d)| (p * (1.0 - alpha) - d).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!(
        err < 1e-2 * norm,
        "distilled gradient off by {err} (norm {norm})"
    );
}

/// A window distilled towards its own reading has no distance to it, and
/// for a perturbed input the gradient the state term sends back is a
/// descent direction: a small step along it brings the backbone's context
/// closer to the teacher's.
#[test]
fn state_distillation_pulls_the_backbone_context_towards_the_teacher() {
    let Some(gpu) = super::super::test_gpu() else {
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
    let tokens = vec![1usize, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4];
    let words = vec![
        Range { start: 0, end: 3 },
        Range { start: 3, end: 5 },
        Range { start: 5, end: 8 },
        Range { start: 8, end: 9 },
        Range { start: 9, end: 11 },
    ];
    let embeds = model.encode_embeds(&gpu, &tokens, &words);
    model.record_state();
    model.eval_loss_embeds(&gpu, &embeds, &tokens, &words, None);
    let target = model.take_state();
    let copy = |t: &GTensor<f32>| {
        let mut c = GTensor::zeros(&gpu, t.dims());
        c.copy_from(&gpu, t);
        c
    };

    model.apply_state(copy(&target), 1.0);
    model.eval_loss_embeds(&gpu, &embeds, &tokens, &words, None);
    model.end_state();
    assert!(
        model.last_state_mse() < 1e-8,
        "own reading at {}",
        model.last_state_mse()
    );

    let base = embeds.to_host(&gpu).data;
    let student: Vec<f32> = base
        .iter()
        .enumerate()
        .map(|(i, x)| x + 0.5 * ((i as f32 * 0.37).sin()))
        .collect();
    let dims = embeds.dims().to_vec();
    let student_t = GTensor::from_host(&gpu, &Tensor::new(&dims, student.clone()));
    let mut d = GTensor::zeros(&gpu, &dims);
    model.apply_state(copy(&target), 1000.0);
    model.forward_backward_embeds(&gpu, &student_t, &tokens, &words, None, &mut d);
    model.end_state();
    let before = model.last_state_mse();
    assert!(before > 0.0);
    let d = d.to_host(&gpu).data;
    let norm = d.iter().map(|x| x * x).sum::<f32>().sqrt();
    let gap = student
        .iter()
        .zip(&base)
        .map(|(s, b)| (s - b).powi(2))
        .sum::<f32>()
        .sqrt();
    let step = 0.02 * gap / norm;
    let moved: Vec<f32> = student.iter().zip(&d).map(|(s, g)| s - step * g).collect();
    let moved = GTensor::from_host(&gpu, &Tensor::new(&dims, moved));
    model.apply_state(target, 1000.0);
    model.eval_loss_embeds(&gpu, &moved, &tokens, &words, None);
    model.end_state();
    let after = model.last_state_mse();
    assert!(after < before, "state distance {before} -> {after}");
}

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
    let Some(gpu) = super::super::test_gpu() else {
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
        layout.backbone[1] = BlockKind::KronLstm { heads: cfg.heads };
        layout.decoder[0] = BlockKind::KronLstm { heads: crate::checkpoint::CHAR_HEADS };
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
    let Some(gpu) = super::super::test_gpu() else {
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
    let Some(gpu) = super::super::test_gpu() else {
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
    let chunk = crate::gpu::ops::FUSED_MAX_L * 3 / 2;
    chunked_vs_unchunked(chunk * 3, chunk);
}

fn chunked_vs_unchunked(nwords: usize, chunk: usize) {
    let Some(gpu) = super::super::test_gpu() else {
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
    let Some(gpu) = super::super::test_gpu() else {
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
    let mixed = model.forward_backward_mixed(&gpu, &tokens, &words, &picked, &rows, &mut d);
    assert_eq!(mixed, plain, "encoder rows handed back decode differently");

    let mut d_all = GTensor::zeros(&gpu, &[5, 16]);
    model.forward_backward_embeds(&gpu, &all, &tokens, &words, None, &mut d_all);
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
    let Some(gpu) = super::super::test_gpu() else {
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
    let Some(gpu) = super::super::test_gpu() else {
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
    Hierarchical::with_layout(&gpu, cfg, layout_of(&cfg, kron))
        .save(&gpu, seed)
        .expect("save seed");
    let fresh = || {
        let mut m = Hierarchical::load(&gpu, seed, cfg.w_token).expect("load seed");
        // Per-instance, so this test does not race the rest of the suite.
        m.bb_chunk = Some(chunk);
        m
    };

    let mask: Vec<bool> = (0..words.len() - 1).map(|w| w >= n - 1).collect();
    let whole = fresh().forward_backward_masked(&gpu, &tokens, &words, &mask);

    let run = |stateful: bool| -> f32 {
        let mut model = fresh();
        model.set_stateful(stateful);
        let _ = model.forward_backward(&gpu, &tokens[..n * 2], &words[..n]);
        model.set_continues(true);
        model.forward_backward(&gpu, &tokens[(n - 1) * 2..], &second)
    };
    let carried = run(true);
    let restarted = run(false);

    let slab = if gpu.kernels.slab_bf16 { 8.0 } else { 1.0 };
    let drift = (carried - whole).abs();
    assert!(
        drift < 2e-4 * slab,
        "carried window loss {carried} != masked whole-window loss {whole}"
    );
    assert!(
        (restarted - whole).abs() > 10.0 * drift.max(1e-6),
        "restarting the backbone changed nothing ({restarted} vs {whole}) — \
             the carry cannot be what the first assert measured"
    );
}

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

/// The standard layout, or with `kron` every mLSTM swapped for a KronLSTM of the
/// same heads.
fn layout_of(cfg: &ModelCfg, kron: bool) -> Layout {
    let mut layout = Layout::standard(cfg);
    if kron {
        for b in layout
            .encoder
            .iter_mut()
            .chain(&mut layout.backbone)
            .chain(&mut layout.decoder)
        {
            if let BlockKind::MLstm { heads, .. } = *b {
                *b = BlockKind::KronLstm { heads };
            }
        }
    }
    layout
}

fn packed_vs_own_window(chunk: usize, kron: bool) {
    let Some(gpu) = super::super::test_gpu() else {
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
        let loss = model.forward_backward_masked(&gpu, &tokens, &words, &mask);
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
        model.forward_backward_masked(&gpu, &tokens, &words, &by_hand)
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

/// A backbone sweep of three or more chunks must give the same gradients as one.
#[test]
fn backbone_three_chunks_match_unchunked() {
    let Some(gpu) = super::super::test_gpu() else {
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
    let Some(gpu) = super::super::test_gpu() else {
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
