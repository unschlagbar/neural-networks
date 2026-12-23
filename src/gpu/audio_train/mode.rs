//! Modes `ae2` and `ae2e`: train the audio encoder against a frozen text model, or only validate a checkpoint.

use super::corpus::Corpus;
use super::trainer::E2Trainer;
use super::{PACK_WORDS, TTS_VAL};
use crate::audio::segments::Bce;
use crate::config::{
    AUDIO_E2_FROM, AUDIO_E2_STEPS, AUDIO_SEG_MAX_FRAMES, AUDIO_TAKE_DIRS, BOUNDARY_POS_WEIGHT,
};
use crate::gpu::audio::{AudioCfg, AudioCheckpoint, AudioEncoder};
use crate::gpu::hierarchical::Hierarchical;
use crate::gpu::{GTensor, Gpu};
use crate::tensor::Tensor;
use crate::tokenizer_utf8::Utf8Tokenizer;
use std::time::Instant;

/// The `ae2*` modes, all run against one text model checkpoint.
pub struct E2Mode<'a> {
    pub model_path: &'a str,
}

impl<'a> E2Mode<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    /// Mode `ae2`: trains `<model>.ae2`.
    pub fn train(&self) {
        self.run(None);
    }

    /// Mode `ae2e`: the validation lines of an audio encoder checkpoint, never a
    /// training step. `encoder` is its file; empty means `<model>.ae2`.
    pub fn eval(&self) {
        let model_path = self.model_path;
        print!("Encoder checkpoint (empty = {model_path}.ae2): ");
        std::io::Write::flush(&mut std::io::stdout()).ok();
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).ok();
        let path = match line.trim() {
            "" => format!("{model_path}.ae2"),
            p => p.to_string(),
        };
        self.run(Some(&path));
    }

    /// Trains `<model>.ae2`, or with `evaluate` only validates that checkpoint.
    pub(super) fn run(&self, evaluate: Option<&str>) {
        let model_path = self.model_path;
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("No CUDA GPU available ({e}).");
                return;
            }
        };
        let tok = Utf8Tokenizer::new();
        let mut model = match Hierarchical::load(&gpu, model_path, tok.w_token() as usize) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Could not load the text model '{model_path}': {e}");
                return;
            }
        };
        model.set_offload(&gpu, false);
        model.set_bb_chunk(Some(if evaluate.is_some() { 128 } else { PACK_WORDS }));

        let save_path = evaluate.map_or_else(|| format!("{model_path}.ae2"), str::to_string);
        let mut resumed = AudioEncoder::load(&gpu, &save_path).ok().or_else(|| {
            let from = (evaluate.is_none() && !AUDIO_E2_FROM.is_empty()).then_some(AUDIO_E2_FROM)?;
            let (enc, mut ck) = AudioEncoder::load(&gpu, from).ok()?;
            println!("Starting {save_path} from {from} (its step {}), at step 0.", ck.step);
            ck.step = 0;
            Some((enc, ck))
        });
        if evaluate.is_some() && resumed.is_none() {
            eprintln!("Could not load {save_path}.");
            return;
        }
        if let Some((enc, _)) = resumed.as_mut().filter(|_| evaluate.is_none()) {
            if enc.cfg.seg_max != AUDIO_SEG_MAX_FRAMES {
                println!("segment encoder reads {} frames per word, was {}", AUDIO_SEG_MAX_FRAMES, enc.cfg.seg_max);
                enc.cfg.seg_max = AUDIO_SEG_MAX_FRAMES;
            }
        }
        let cfg = resumed
            .as_ref()
            .map_or_else(|| AudioCfg::from_config(model.cfg.hc), |(e, _)| e.cfg);
        assert_eq!(
            cfg.out, model.cfg.hc,
            "{save_path} was trained against a different text model width"
        );

        let t0 = Instant::now();
        let mut corpus = Corpus::load(&tok, cfg.stride);
        println!(
            "{} of {} utterances map one to one ({:.1?})",
            corpus.items.len(),
            corpus.total,
            t0.elapsed()
        );
        let (mut enc, mut ck) = match resumed {
            Some((enc, ck)) => {
                println!(
                    "Resuming {save_path} at step {} ({:.1} h of audio heard).",
                    ck.step,
                    ck.seconds / 3600.0
                );
                if !enc.missing.is_empty() {
                    println!(
                        "  not in the checkpoint, starting fresh: {}",
                        enc.missing.join(", ")
                    );
                }
                (enc, ck)
            }
            None => {
                println!("No {save_path} yet — starting a new audio encoder.");
                let ck = AudioCheckpoint {
                    step: 0,
                    seconds: 0.0,
                    stats: corpus.train_stats(),
                };
                let mut enc = AudioEncoder::new(&gpu, cfg);
                enc.missing = vec!["output scale"];
                (enc, ck)
            }
        };
        corpus.stats = ck.stats.clone();
        if enc.missing.contains(&"output scale") {
            let scale = corpus.text_scale(model_path);
            let norm = scale.iter().map(|s| s * s).sum::<f32>().sqrt();
            println!("output scale from the text encoder: {norm:.2} per embedding");
            enc.out_norm.gamma = GTensor::from_host(&gpu, &Tensor::new(&[scale.len()], scale));
        }

        let cache = corpus.training_cache(&gpu, &enc);
        let mut trainer = E2Trainer {
            gpu,
            model,
            enc,
            cache,
            bce: Bce {
                pos_weight: BOUNDARY_POS_WEIGHT,
            },
            teacher: vec![None; corpus.items.len()],
            state_mse: 0.0,
            state_n: 0,
            embed_mse: 0.0,
            embed_n: 0,
        };
        corpus.report(&mut trainer);
        if evaluate.is_some() || ck.step as usize >= AUDIO_E2_STEPS {
            let val: Vec<usize> = corpus.val().iter().map(|p| p.index).collect();
            println!("  val       | {}", trainer.validate(&corpus, &val).summary());
            let voice_val: Vec<usize> = corpus.voice(true).iter().map(|p| p.index).collect();
            if !voice_val.is_empty() {
                println!("  val voice | {}", trainer.validate(&corpus, &voice_val).summary());
            }
            let voice_train: Vec<usize> = corpus.voice(false).iter().map(|p| p.index).collect();
            if evaluate.is_some() && !voice_train.is_empty() {
                println!("  voice trained | {}", trainer.validate(&corpus, &voice_train).summary());
            }
            // Each take set on its own held-out takes (`tts_held_out`).
            if evaluate.is_some() {
                for (dir, range) in AUDIO_TAKE_DIRS.iter().zip(&corpus.take_sets) {
                    let held: Vec<usize> = corpus.items[range.clone()]
                        .iter()
                        .filter(|p| p.tts_held_out())
                        .take(TTS_VAL)
                        .map(|p| p.index)
                        .collect();
                    if !held.is_empty() {
                        let name = dir.rsplit('/').next().unwrap_or(dir);
                        println!("  val {name} ({}) | {}", held.len(), trainer.validate(&corpus, &held).summary());
                    }
                }
            }
            if evaluate.is_some() && !voice_train.is_empty() {
                println!("  the user's words heard wrong (all voice takes):");
                let mut voice_all = voice_train.clone();
                voice_all.extend(&voice_val);
                if let Some(encoder) = evaluate {
                    trainer.misheard_report(&corpus, &voice_all, &format!("{encoder}.misheard.tsv"));
                }
            }
            if evaluate.is_some() {
                println!("  LibriSpeech val, words cut three ways:");
                trainer.segmentation_report(&corpus, &val);
                println!("  LibriSpeech val:");
                trainer.context_report(&corpus, &val);
                println!("  voice, held out:");
                trainer.context_report(&corpus, &voice_val);
            }
            if evaluate.is_none() {
                println!(
                    "Already at step {} of AUDIO_E2_STEPS = {AUDIO_E2_STEPS}; raise it to train on.",
                    ck.step
                );
            }
            return;
        }
        trainer.run(&corpus, &mut ck, &save_path);
    }
}
