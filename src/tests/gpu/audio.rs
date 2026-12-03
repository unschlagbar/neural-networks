use super::*;
use crate::audio::ctc::Ctc;
use crate::audio::segments::{Bce, BoundaryTargets, Segment};

fn tiny() -> AudioCfg {
    AudioCfg {
        feats: 6,
        stack: 3,
        stride: 2,
        hidden: 32,
        blocks: 4,
        heads: 2,
        dqk: 16,
        seg_blocks: 2,
        delay: 2,
        out: 16,
        ctc: 2 * CtcAlphabet::SIZE,
        seg_slstm: 0b01,
        seg_word: true,
        seg_max: 6,
    }
}

#[test]
fn checkpoint_round_trips() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let mut enc = AudioEncoder::new(&gpu, tiny());
    let path = std::env::temp_dir().join(format!("aen1-{}", std::process::id()));
    let path = path.to_str().unwrap();
    let ck = AudioCheckpoint {
        step: 7,
        seconds: 12.5,
        stats: FeatureStats {
            mean: vec![1.0, 2.0],
            std: vec![3.0, 4.0],
        },
    };
    enc.save(&gpu, path, &ck).unwrap();
    let (mut back, ck2) = AudioEncoder::load(&gpu, path).unwrap();
    std::fs::remove_file(path).ok();
    assert_eq!(
        (ck2.step, ck2.seconds, ck2.stats.std),
        (7, 12.5, vec![3.0, 4.0])
    );
    let a: Vec<Vec<f32>> = enc
        .param_slots()
        .iter()
        .map(|s| s.param.to_host(&gpu).data)
        .collect();
    let b: Vec<Vec<f32>> = back
        .param_slots()
        .iter()
        .map(|s| s.param.to_host(&gpu).data)
        .collect();
    assert_eq!(a, b);
}

/// A word's embedding is the same whatever else is in the batch: no state
/// crosses from one word to the next and padding to a longer neighbour
/// changes nothing, with and without `[W]`, and a word longer than
/// `seg_max` keeps only its last frames.
#[test]
fn a_word_embeds_as_it_does_alone() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let seg = |s: usize, e: usize| Segment { start: s, end: e };
    for seg_word in [true, false] {
        let cfg = AudioCfg { seg_word, ..tiny() };
        let (batch, t_in) = (2, 64);
        let t_out = cfg.stem().frames(t_in);
        let segments = vec![
            WordSegments(vec![seg(0, 2), seg(2, 11), seg(14, 15)]),
            WordSegments(vec![seg(3, 7), seg(7, 9)]),
        ];
        let feats = Tensor::random_seeded(&[batch, t_in, cfg.feats], 0.5, 7).data;
        let mut enc = AudioEncoder::new(&gpu, cfg);
        let cache = enc.training_cache(&gpu, batch * t_out, t_out, 8);
        let embed = |enc: &mut AudioEncoder, segs: &[WordSegments]| {
            let out = enc.forward(&gpu, &feats, batch, t_in, segs, &cache);
            let e = out.embeddings.as_ref().unwrap().to_host(&gpu).data;
            enc.discard();
            e
        };
        let all = embed(&mut enc, &segments);
        let mut k = 0;
        for (b, utt) in segments.iter().enumerate() {
            for i in 0..utt.0.len() {
                let mut alone = vec![WordSegments::default(); batch];
                alone[b] = WordSegments(utt.0[i.saturating_sub(1)..=i].to_vec());
                let one = embed(&mut enc, &alone);
                let one = &one[one.len() - cfg.out..];
                let got = &all[k * cfg.out..(k + 1) * cfg.out];
                let diff = got
                    .iter()
                    .zip(one)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(
                    diff < 1e-4,
                    "seg_word {seg_word}: word {k} differs by {diff}"
                );
                k += 1;
            }
        }
    }
}

/// End to end on a fixed batch: both losses must fall, so every gradient
/// reaches its parameters with the right sign. Feature 0 marks each word's
/// last encoder frame, which makes the boundaries learnable from the input.
#[test]
fn fits_boundaries_and_embeddings_on_a_fixed_batch() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let cfg = tiny();
    let (batch, t_in) = (2, 64);
    let t_out = cfg.stem().frames(t_in);
    let seg = |s: usize, e: usize| Segment { start: s, end: e };
    let segments = vec![
        WordSegments(vec![
            seg(0, 4),
            seg(4, 9),
            seg(12, 15),
            seg(15, 22),
            seg(25, 30),
        ]),
        WordSegments(vec![seg(2, 6), seg(6, 8), seg(10, 18), seg(20, 31)]),
    ];
    let n_seg: usize = segments.iter().map(WordSegments::len).sum();

    let mut feats = Tensor::random(&[batch, t_in, cfg.feats], 0.5).data;
    for (b, segs) in segments.iter().enumerate() {
        for s in &segs.0 {
            for i in s.last() * cfg.stride..s.end * cfg.stride {
                feats[(b * t_in + i) * cfg.feats] = 3.0;
            }
        }
    }
    let targets = BoundaryTargets::concat(
        segments
            .iter()
            .map(|s| BoundaryTargets::new(s, t_out, cfg.delay, 1)),
    );
    let bce = Bce { pos_weight: 4.0 };
    let want = Tensor::random(&[n_seg, cfg.out], 1.0).data;
    let ctc = Ctc {
        vocab: CtcAlphabet::SIZE,
    };
    let ctc_targets = [
        CtcAlphabet::encode("a cab").unwrap(),
        CtcAlphabet::encode("bee").unwrap(),
    ];

    let cache = TrainingCache::for_shape(&gpu, 256, cfg.hidden);
    let mut enc = AudioEncoder::new(&gpu, cfg);
    let mut adam = AdamCfg::new(3e-3, 0.0);
    let mut losses = Vec::new();
    for step in 0..150 {
        let out = enc.forward(&gpu, &feats, batch, t_in, &segments, &cache);
        let logits = out.boundary.to_host(&gpu).data;
        let (b_loss, d_logits) = bce.loss_and_grad(&logits, &targets);
        let e = out.embeddings.as_ref().unwrap().to_host(&gpu).data;
        let mse = e
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / e.len() as f32;
        let d_e: Vec<f32> = e
            .iter()
            .zip(&want)
            .map(|(a, b)| 2.0 * (a - b) / e.len() as f32)
            .collect();
        let chars = out.ctc.to_host(&gpu).data;
        let mut d_ctc = vec![0.0; chars.len()];
        let mut c_loss = 0.0;
        for (b, target) in ctc_targets.iter().enumerate() {
            let rows = b * t_out * cfg.ctc..(b + 1) * t_out * cfg.ctc;
            let (l, g) = ctc.loss_and_grad(&chars[rows.clone()], target).unwrap();
            c_loss += l;
            d_ctc[rows].copy_from_slice(&g);
        }
        losses.push((b_loss, mse, c_loss));

        let d_logits = GTensor::from_host(
            &gpu,
            &Tensor::new(&[batch * t_out, cfg.delay + 1], d_logits),
        );
        let d_e = GTensor::from_host(&gpu, &Tensor::new(&[n_seg, cfg.out], d_e));
        let d_ctc = GTensor::from_host(&gpu, &Tensor::new(&[batch * t_out, cfg.ctc], d_ctc));
        enc.backward(&gpu, &d_logits, Some(&d_e), Some((&d_ctc, 1.0)), &cache);
        if step == 0 {
            let stem_grad: f32 = enc.stem.dw.to_host(&gpu).data.iter().map(|g| g.abs()).sum();
            assert!(stem_grad > 0.0, "no gradient reached the stem");
            let word_grad: f32 = enc.d_word.to_host(&gpu).data.iter().map(|g| g.abs()).sum();
            assert!(word_grad > 0.0, "no gradient reached [W]");
        }
        adam.t += 1;
        enc.step(&gpu, &adam);
    }
    let (first, last) = (losses[0], *losses.last().unwrap());
    assert!(
        last.0 < 0.5 * first.0,
        "boundary loss {first:?} -> {last:?}"
    );
    assert!(
        last.1 < 0.5 * first.1,
        "embedding loss {first:?} -> {last:?}"
    );
}
