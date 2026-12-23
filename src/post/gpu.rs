//! Mode `hqg`: SFT fine-tuning on the GPU.

use std::time::Instant;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use crate::checkpoint::AsyncSaver;
use crate::config::{
    SFT_BATCH_SIZE, SFT_DATA, SFT_EPOCHS, SFT_LR,
    SFT_MAX_TOKENS, SFT_WARMUP_WINDOWS,
};
use crate::cpu::optim::AdamCfg;
use crate::gpu::Gpu;
use crate::gpu::audio_train::SftAudio;
use crate::gpu::hierarchical::{Hierarchical, Window};
use crate::post::progress::SftProgress;
use crate::tokenizer_utf8::Utf8Tokenizer;
use crate::pretrain::state::TrainingState;

/// GPU supervised fine-tuning (Q-A instruction tuning) of a pretrained
/// hierarchical model.
pub struct GpuSft<'a> {
    pub model_path: &'a str,
}

impl<'a> GpuSft<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    pub fn run(&self) {
        let model_path = self.model_path;
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("No CUDA GPU available ({e}).");
                return;
            }
        };

        let tokenizer = Utf8Tokenizer::new();
        let vocab = tokenizer.vocab_size();
        let w_token = tokenizer.w_token() as usize;

        let mut model = match Hierarchical::load(&gpu, model_path, w_token) {
            Ok(m) => {
                println!(
                    "Loaded GPU hierarchical model from '{model_path}' (step {}).",
                    m.step_count
                );
                println!("Trained on so far:");
                print!("{}", m.seen.report());
                m
            }
            Err(e) => {
                eprintln!(
                    "Could not load '{model_path}' ({e}). SFT fine-tunes an existing \
                     pretrained model — train one with 'hg' first."
                );
                return;
            }
        };

        if model.cfg.vocab != vocab {
            eprintln!(
                "This is an older checkpoint: its vocab is {} but the tokenizer now has \
                 {vocab}: it predates the SFT markers and cannot be fine-tuned.",
                model.cfg.vocab
            );
            return;
        }

        let mut audio = SftAudio::open(&gpu, model_path, model.cfg.hc);
        let heard = |id: &str| audio.as_ref().and_then(|a| a.heard_tokens(id));
        // `SFT_DATA` in the environment overrides the configured set.
        let data = std::env::var("SFT_DATA").unwrap_or_else(|_| SFT_DATA.to_string());
        let mut examples = match crate::post::sft::SftFile::new(&data, SFT_MAX_TOKENS).load_heard(&tokenizer, &heard) {
            Ok(e) if !e.is_empty() => e,
            Ok(_) => {
                eprintln!("SFT set '{data}' produced no trainable examples.");
                return;
            }
            Err(e) => {
                eprintln!("Could not read SFT set '{data}': {e}");
                return;
            }
        };

        let spoken = examples.iter().filter(|e| !e.heard.is_empty()).count();
        if let Some(a) = audio.as_mut() {
            println!(
                "SFT: {spoken} of {} examples have a heard user turn ({:.1}%)",
                examples.len(),
                100.0 * spoken as f64 / examples.len() as f64
            );
            a.reserve(
                &gpu,
                examples.iter().map(|e| e.heard.len()).max().unwrap_or(0),
            );
        }

        // Size the caches to the longest example (word count + token span).
        let max_words = examples.iter().map(|e| e.words.len()).max().unwrap();
        let max_tokens = examples.iter().map(|e| e.tokens.len()).max().unwrap();
        println!(
            "SFT: {} examples, longest {max_words} words / {max_tokens} tokens. \
             {SFT_EPOCHS} epochs, LR={SFT_LR} over {SFT_WARMUP_WINDOWS} warmup windows, \
             batch={SFT_BATCH_SIZE} windows.",
            examples.len()
        );

        let mut state = TrainingState::from_step(model.step_count);
        state.lr = SFT_LR;
        state.batch_size = SFT_BATCH_SIZE;
        state.init_log(&format!("{model_path}_sft"), &["resp_ppl"]);
        state.set_defer_log_flush(true);
        let mut saver = AsyncSaver::default();

        let mut opt = AdamCfg::new(SFT_LR, crate::config::BACKBONE_WEIGHT_DECAY);
        // A pretrained model's moments describe pretraining; only a resumed SFT run reuses them.
        if model.progress.get::<SftProgress>().is_some() {
            if let Some(t) = model.resume_moments(&gpu, model_path) {
                opt.t = t;
            }
        }

        let mut progress = SftProgress::resume(
            model.progress.get::<SftProgress>().as_ref(),
            examples.len(),
            model.step_count,
            SFT_EPOCHS,
        );
        state.schedule = crate::pretrain::state::LrSchedule::sft(progress.origin);
        let start_epoch = progress.epoch;
        let start_done = progress.done;

        for epoch in start_epoch..=SFT_EPOCHS {
            println!("── SFT epoch {epoch}/{SFT_EPOCHS} ──");
            let mut rng = StdRng::seed_from_u64(
                progress.seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            examples.shuffle(&mut rng);

            // Only the resumed epoch skips; later epochs run whole.
            let skip = if epoch == start_epoch { start_done } else { 0 };
            if skip > 0 {
                println!("  skipping {skip} examples already trained this epoch");
            }
            progress.epoch = epoch;
            progress.done = skip;

            let epoch_start = Instant::now();
            let mut tokens_since_print = 0usize;
            let mut time = Instant::now();

            for ex in examples.iter().skip(skip) {
                progress.done += 1;

                let tokens: Vec<usize> = ex.tokens.iter().map(|&t| t as usize).collect();
                let words = &ex.words;
                if words.len() < 2 {
                    continue;
                }
                let word_loss: Vec<bool> = ex.loss[1..].to_vec();

                let loss = match audio.as_mut().filter(|_| !ex.heard.is_empty()) {
                    Some(a) => a.example(&gpu, &mut model, &tokens, words, &word_loss, &ex.heard),
                    None => {
                        model.train_window(&gpu, Window::new(&tokens, words).mask(Some(&word_loss)))
                    }
                };
                let (resp_chars, resp_words) = ex.response_extent();
                model
                    .seen
                    .add_sft(tokens.len(), words.len(), resp_chars, resp_words);
                tokens_since_print += tokens.len();
                state.log_tokens(tokens.len());
                state.log_metric("resp_ppl", loss.exp());

                if let Some(lr) = state.step(loss) {
                    opt.lr = lr;
                    opt.t += 1;
                    model.step(&gpu, &opt);
                }
                model.step_count = state.step;

                if state.print() {
                    let loss = state.get_loss();
                    println!(
                        "{} | resp loss {:.3} | ppl {:.3} | lr {:.2e} | {} tok | {:.1?}",
                        state.step,
                        loss,
                        loss.exp(),
                        opt.lr,
                        tokens_since_print,
                        time.elapsed(),
                    );
                    if let Some(line) = audio.as_mut().and_then(|a| a.report()) {
                        println!("{line}");
                    }
                    tokens_since_print = 0;
                    time = Instant::now();
                }
                if state.save() {
                    if let Some(a) = audio.as_mut() {
                        a.save(&gpu);
                    }
                    model.progress.set(&progress);
                    state.flush_log();
                    let report = vec![format!("  trained on: {}", model.seen.save_line())];
                    model.queue_save(&gpu, &mut saver, model_path, report);
                }
            }
            println!("SFT epoch {epoch} took {:.1?}", epoch_start.elapsed());
            if let Some(a) = audio.as_mut() {
                a.save(&gpu);
            }
            progress.epoch = epoch + 1;
            progress.done = 0;
            model.progress.set(&progress);
            state.flush_log();
            let report = vec![format!("  trained on: {}", model.seen.save_line())];
            model.queue_save(&gpu, &mut saver, model_path, report);
        }

        if let Some(a) = audio.as_mut() {
            a.save(&gpu);
        }
        // Every epoch done: the next run starts a new fine-tune.
        model.progress.clear::<SftProgress>();
        state.flush_log();
        let report = vec![
            "  (final SFT save)".to_string(),
            format!("  trained on: {}", model.seen.save_line()),
        ];
        model.queue_save(&gpu, &mut saver, model_path, report);
        if !saver.wait() {
            eprintln!("final save failed");
        }
    }
}
