//! Mode `hq`: SFT fine-tuning on the CPU.

use crate::pretrain::state::{LrSchedule, TrainingState};
use std::time::Instant;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use crate::{
    config::{
        SFT_BATCH_SIZE, SFT_DATA,
        SFT_EPOCHS, SFT_LR, SFT_MAX_TOKENS, SFT_WARMUP_WINDOWS,
    },
    cpu::{hierarchical::Hierarchical, optim::AdamCfg},
    post::progress::SftProgress,
    tokenizer_utf8::Utf8Tokenizer,
};

/// Q-A / instruction fine-tuning on the CPU (mode `hq`), the twin of
/// `gpu::train::train_sft_gpu` without heard turns: the whole (small) SFT set in
/// memory, the loss counted only on the response words.
pub struct CpuSft<'a> {
    pub model_path: &'a str,
}

impl<'a> CpuSft<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    pub fn run(&self) {
        let model_path = self.model_path;
        let tokenizer = Utf8Tokenizer::new();
        let vocab = tokenizer.vocab_size();

        let mut model = match Hierarchical::load(model_path) {
            Ok(m) => {
                println!("Loaded '{model_path}' (step {}).", m.step_count);
                println!("Trained on so far:");
                print!("{}", m.seen.report());
                m
            }
            Err(e) => {
                eprintln!(
                    "Could not load '{model_path}' ({e}). SFT fine-tunes an existing \
                     pretrained model — train one with 'h' first."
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

        let data = std::env::var("SFT_DATA").unwrap_or_else(|_| SFT_DATA.to_string());
        let mut examples = match crate::post::sft::SftFile::new(&data, SFT_MAX_TOKENS).load(&tokenizer) {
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
        let max_words = examples.iter().map(|e| e.words.len()).max().unwrap();
        let max_tokens = examples.iter().map(|e| e.tokens.len()).max().unwrap();
        println!(
            "SFT (CPU): {} examples, longest {max_words} words / {max_tokens} tokens. \
             {SFT_EPOCHS} epochs, LR={SFT_LR} over {SFT_WARMUP_WINDOWS} warmup windows, \
             batch={SFT_BATCH_SIZE} windows.",
            examples.len()
        );

        let mut state = TrainingState::from_step(model.step_count);
        state.lr = SFT_LR;
        state.batch_size = SFT_BATCH_SIZE;
        state.init_log(&format!("{model_path}_sft"), &["resp_ppl"]);
        state.set_defer_log_flush(true);
        let mut opt = AdamCfg::new(SFT_LR, crate::config::BACKBONE_WEIGHT_DECAY);

        let mut progress = SftProgress::resume(
            model.progress.get::<SftProgress>().as_ref(),
            examples.len(),
            model.step_count,
            SFT_EPOCHS,
        );
        // Warmup counts from where this fine-tune began, not from the checkpoint's step.
        state.schedule = LrSchedule::sft(progress.origin);
        let start_epoch = progress.epoch;
        let start_done = progress.done;

        for epoch in start_epoch..=SFT_EPOCHS {
            println!("── SFT epoch {epoch}/{SFT_EPOCHS} ──");
            let mut rng = StdRng::seed_from_u64(
                progress.seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            examples.shuffle(&mut rng);
            let skip = if epoch == start_epoch { start_done } else { 0 };
            if skip > 0 {
                println!("  skipping {skip} examples already trained this epoch");
            }
            progress.epoch = epoch;
            progress.done = skip;

            let epoch_start = Instant::now();
            let mut tokens_since_print = 0;
            let mut time = Instant::now();
            for ex in examples.iter().skip(skip) {
                progress.done += 1;
                let tokens: Vec<usize> = ex.tokens.iter().map(|&t| t as usize).collect();
                let words = &ex.words;
                if words.len() < 2 {
                    continue;
                }
                // One flag per DECODED word: word w decodes words[w + 1].
                let loss = model.forward_backward_masked(&tokens, words, &ex.loss[1..]);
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
                    model.step(&opt);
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
                    tokens_since_print = 0;
                    time = Instant::now();
                }
                if state.save() {
                    model.save_sft(model_path, &mut state, &progress);
                }
            }
            println!("SFT epoch {epoch} took {:.1?}", epoch_start.elapsed());
            // The recorded position is the START of the next epoch.
            progress.epoch = epoch + 1;
            progress.done = 0;
            model.save_sft(model_path, &mut state, &progress);
        }
    }
}

/// Save the weights with the SFT position in the header. Once every epoch is done
/// the position is dropped, so the next run starts a new fine-tune.
impl Hierarchical {
    /// Save the fine-tune to `path`; once every epoch is done the checkpoint
    /// drops its SFT progress, so the next run starts a new fine-tune.
    fn save_sft(&mut self, path: &str, state: &mut TrainingState, progress: &SftProgress) {
        if progress.epoch > SFT_EPOCHS {
            self.progress.clear::<SftProgress>();
        } else {
            self.progress.set(progress);
        }
        match self.save(path) {
            Ok(()) => {
                state.flush_log();
                println!("saved -> {path}");
                println!("  trained on: {}", self.seen.save_line());
            }
            Err(e) => eprintln!("save failed: {e}"),
        }
    }
}
