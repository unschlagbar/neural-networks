use super::cfg::SpeechCfg;
use super::decoder::SpeechDecoder;
use super::flow::FlowDraws;
use super::generate::Sampling;
use crate::audio::speakers::PatchBatch;
use crate::cpu::optim::AdamCfg;

fn tiny(cond: usize) -> SpeechCfg {
    SpeechCfg {
        patch: 12,
        hidden: 32,
        heads: 2,
        blocks: 2,
        slstm: 0b10,
        voice_blocks: 2,
        head_width: 32,
        head_up: 64,
        head_layers: 2,
        time_feats: 8,
        cond,
    }
}

/// Two voices, each a fixed smooth pattern: learnable from the previous patch.
/// With conditions, every three patches make a word, its condition a
/// one-hot of the word's position.
fn batch(cfg: &SpeechCfg, steps: usize) -> PatchBatch {
    let p = cfg.patch;
    let mut target = Vec::new();
    for v in 0..2 {
        for t in 0..steps {
            target.extend((0..p).map(|i| ((t + i) as f32 * 0.3 + v as f32).sin()));
        }
    }
    let mut input = Vec::new();
    for v in 0..2 {
        input.extend(std::iter::repeat_n(0.0, p));
        input.extend_from_slice(&target[v * steps * p..(v * steps + steps - 1) * p]);
    }
    let (mut context, mut embed, mut done) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..2 {
        for t in 0..steps {
            done.push((t % 3 == 2) as u8 as f32);
            if cfg.cond > 0 {
                let mut row = vec![0.0; cfg.cond];
                row[(t / 3) % cfg.cond] = 1.0;
                context.extend_from_slice(&row);
                embed.extend_from_slice(&row);
            }
        }
    }
    let reference = (0..2).flat_map(|v| target[v * steps * p..(v * steps + 4) * p].to_vec()).collect();
    PatchBatch {
        target,
        input,
        context,
        embed,
        done,
        reference,
        reference_steps: 4,
        batch: 2,
        steps,
    }
}

fn fits(cond: usize) -> SpeechDecoder {
    let gpu = super::super::test_gpu().unwrap();
    let cfg = tiny(cond);
    let steps = 12;
    let b = batch(&cfg, steps);
    let mut dec = SpeechDecoder::new(&gpu, cfg);
    let cache = dec.training_cache(&gpu, 2, steps, 4, steps + 4);
    let mut draws = FlowDraws::new(0, 4, cfg.time_feats);
    let mut adam = AdamCfg::new(3e-3, 0.0);
    let first = dec.loss(&gpu, &b, &mut FlowDraws::new(9, 4, cfg.time_feats), &cache);
    for _ in 0..300 {
        dec.train(&gpu, &b, &mut draws, &cache);
        adam.t += 1;
        dec.step(&gpu, &adam);
    }
    let last = dec.loss(&gpu, &b, &mut FlowDraws::new(9, 4, cfg.time_feats), &cache);
    assert!(last.flow < 0.5 * first.flow, "flow loss {} -> {}", first.flow, last.flow);
    assert!(last.done < 0.5 * first.done, "done loss {} -> {}", first.done, last.done);
    let s = Sampling {
        ode_steps: 8,
        temperature: 1.0,
    };
    if cond == 0 {
        let out = dec.babble(&gpu, &b.reference[..4 * cfg.patch], &b.target[..4 * cfg.patch], 3, s, &mut draws, &cache);
        assert_eq!(out.len(), 3 * cfg.patch);
        assert!(out.iter().all(|x| x.is_finite()));
    } else {
        // Three words and the silence row, two conditions each.
        let script: Vec<f32> = (0..4).flat_map(|w| {
            let mut row = vec![0.0; 2 * cond];
            row[w % cond] = 1.0;
            row[cond + w % cond] = 1.0;
            row
        }).collect();
        let out = dec.speak(&gpu, &b.reference[..4 * cfg.patch], &script, steps + 4, s, &mut draws, &cache);
        assert_eq!(out.patches.len(), out.words.len() * cfg.patch);
        assert!(out.words.windows(2).all(|w| w[1] == w[0] || w[1] == w[0] + 1));
        assert!(out.patches.iter().all(|x| x.is_finite()));
    }
    dec
}

#[test]
fn decoder_fits_a_fixed_batch() {
    if super::super::test_gpu().is_none() {
        return;
    }
    fits(0);
}

#[test]
fn conditioned_decoder_fits_and_speaks() {
    if super::super::test_gpu().is_none() {
        return;
    }
    fits(6);
}

#[test]
fn checkpoint_round_trips() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let mut dec = SpeechDecoder::new(&gpu, tiny(6));
    let path = std::env::temp_dir().join(format!("spd-{}", std::process::id()));
    let path = path.to_str().unwrap();
    let ck = super::checkpoint::SpeechCheckpoint {
        step: 5,
        stats: crate::audio::frontend::FeatureStats::identity(),
        voices: vec!["a".into(), "b".into()],
    };
    dec.save(&gpu, path, &ck).unwrap();
    let (mut back, ck2) = SpeechDecoder::load(&gpu, path).unwrap();
    std::fs::remove_file(path).ok();
    assert_eq!(back.cfg, dec.cfg);
    assert_eq!((ck2.step, ck2.voices), (5, ck.voices));
    let a: Vec<Vec<f32>> = dec.param_slots().iter().map(|s| s.param.to_host(&gpu).data).collect();
    let b: Vec<Vec<f32>> = back.param_slots().iter().map(|s| s.param.to_host(&gpu).data).collect();
    assert_eq!(a, b);
}
