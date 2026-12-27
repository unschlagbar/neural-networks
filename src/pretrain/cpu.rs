//! Mode `h`: pretraining the hierarchical model on the CPU.

use crate::pretrain::state::{LrSchedule, TrainingState};
use std::time::Instant;
use crate::{
    data::batches::ChunkedWordDataSet,
    checkpoint::ModelCfg,
    config::{
        BATCH_SIZE, CHUNK_BYTES, EPOCHS, GRAD_CLIP_NORM, LOG_EVERY, LR, MAX_WINDOW_TOKENS,
        MIN_WORDS_PER_SEQ, TRAIN_DATA, WORDS_PER_SEQ,
    },
    cpu::{hierarchical::Hierarchical, optim::AdamCfg},
    pretrain::progress::{Corpus, PretrainProgress, Resume},
    tokenizer_utf8::Utf8Tokenizer,
};

/// Pretraining on the CPU (mode `h`): the loop of `gpu::train::train_hierarchical_gpu`
/// without the audio stage, and without carrying the backbone state from one window
/// into the next.
pub struct CpuPretrain<'a> {
    pub model_path: &'a str,
}

impl<'a> CpuPretrain<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    pub fn run(&self) {
        let model_path = self.model_path;
        let tokenizer = Utf8Tokenizer::new();
        let cfg = ModelCfg::configured(tokenizer.vocab_size(), tokenizer.w_token() as usize);

        let (mut model, loaded) = match Hierarchical::load(model_path) {
            Ok(m) => {
                println!("Loaded '{model_path}' (step {}).", m.step_count);
                println!("Trained on so far:");
                print!("{}", m.seen.report());
                (m, true)
            }
            Err(e) => {
                println!("Could not load '{model_path}' ({e}) — creating a new model.");
                (Hierarchical::new(cfg), false)
            }
        };
        if model.cfg != cfg {
            eprintln!(
                "WARNING: checkpoint architecture {:?} differs from config.rs {:?} — \
                 continuing with the checkpoint's.",
                model.cfg, cfg
            );
        }

        // A resumed run already knows which corpus it walks; only a new one asks.
        let cursor = model.progress.get::<PretrainProgress>();
        let resume = Resume::new(cursor.as_ref(), EPOCHS);
        let corpus_root = resume.corpus_root(TRAIN_DATA);
        let corpus = match Corpus::open(&corpus_root) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Cannot read corpus '{corpus_root}': {e}");
                std::process::exit(1);
            }
        };
        println!(
            "Corpus '{}': {} file(s), streamed in {CHUNK_BYTES}-byte chunks",
            corpus.root,
            corpus.len()
        );
        println!(
            "Training on CPU: {EPOCHS} epochs, LR={LR}, batch={BATCH_SIZE} windows, log every {LOG_EVERY} steps"
        );

        let mut state = TrainingState::from_step(model.step_count);
        if loaded {
            state.schedule = LrSchedule::pretrain_resumed(model.step_count);
        }
        state.init_log(model_path, &["word_loss", "grad_norm"]);
        // The log on disk never gets ahead of the checkpoint: rows flush on save.
        state.set_defer_log_flush(true);
        let mut opt = AdamCfg::new(LR, crate::config::BACKBONE_WEIGHT_DECAY).for_batch(BATCH_SIZE);

        let start = resume.start(&corpus);
        let mut progress = start.progress;
        let start_epoch = progress.epoch;
        let start_file = start.file;
        let start_done = progress.done;
        if start_epoch > EPOCHS {
            return;
        }

        for epoch in start_epoch..=EPOCHS {
            println!("── Epoch {epoch} ───────────────────────────────────────");
            let epoch_start = Instant::now();
            let first_file = if epoch == start_epoch { start_file } else { 0 };

            for file_index in first_file..corpus.len() {
                let path = corpus.path_of(file_index).display().to_string();
                println!(
                    "── File {}/{}: {path} ─────────────────",
                    file_index + 1,
                    corpus.len()
                );
                let mut data = ChunkedWordDataSet::open(
                    tokenizer,
                    &path,
                    WORDS_PER_SEQ,
                    MIN_WORDS_PER_SEQ,
                    MAX_WINDOW_TOKENS,
                    CHUNK_BYTES,
                );
                let mut skip = if epoch == start_epoch && file_index == start_file {
                    start_done
                } else {
                    0
                };
                let t0 = Instant::now();
                let total = data.count_windows();
                println!(
                    "  {total} windows (counting pass took {:.1?})",
                    t0.elapsed()
                );
                if skip > 0 && progress.windows != 0 && total != progress.windows {
                    println!(
                        "  file has {total} windows but the progress file recorded {} — \
                         starting this file from the beginning.",
                        progress.windows
                    );
                    skip = 0;
                }
                if skip > 0 {
                    println!("  Resuming from window {skip} (step {})", model.step_count);
                }
                progress.epoch = epoch;
                progress.files_done = file_index;
                progress.file = corpus.name_of(file_index);
                progress.windows = total;
                progress.done = skip;

                let mut tokens_since_print = 0;
                let mut time = Instant::now();
                data.rewind();
                while let Some(chunk) = data.next_chunk() {
                    if skip >= chunk.len() {
                        skip -= chunk.len();
                        continue;
                    }
                    for batch in chunk.iter().skip(skip) {
                        progress.done += 1;
                        let tokens: Vec<usize> = batch.tokens.iter().map(|&t| t as usize).collect();
                        let words = &batch.words;
                        if words.len() < 2 {
                            continue;
                        }
                        model.set_doc_starts(&batch.doc_starts);
                        let loss = model.forward_backward(&tokens, words);
                        model.seen.add_pretrain(tokens.len(), words.len());
                        tokens_since_print += tokens.len();
                        state.log_tokens(tokens.len());
                        state.log_metric("word_loss", model.last_word_loss());
                        state.log_bpb(
                            loss,
                            model.last_rows(),
                            model.last_scored_tokens(),
                            model.last_scored_words(),
                        );

                        if let Some(lr) = state.step(loss) {
                            opt.lr = lr;
                            opt.t += 1;
                            let batch = BATCH_SIZE as f32;
                            let norm = model.clip_grad_norm(GRAD_CLIP_NORM * batch);
                            state.log_metric("grad_norm", norm / batch);
                            model.step(&opt);
                        }
                        model.step_count = state.step;

                        if state.print() {
                            let word_loss = state.metric_mean("word_loss");
                            let loss = state.get_loss();
                            println!(
                                "{} | char loss {:.3} | word loss {:.3} | lr {:.1e} | {} bytes | {:.1?}",
                                state.step,
                                loss,
                                word_loss,
                                opt.lr,
                                tokens_since_print,
                                time.elapsed(),
                            );
                            tokens_since_print = 0;
                            time = Instant::now();
                        }
                        if state.save() {
                            model.save_pretrain(&mut state, &progress);
                        }
                    }
                    skip = 0;
                }
                // The recorded position is the START of the next file.
                progress.files_done = file_index + 1;
                progress.file = corpus.name_of(file_index + 1);
                progress.done = 0;
                progress.windows = 0;
            }

            println!("Epoch {epoch} took {:.1?}", epoch_start.elapsed());
            progress.epoch = epoch + 1;
            progress.files_done = 0;
            progress.file = corpus.name_of(0);
            progress.done = 0;
        }

        model.save_pretrain(&mut state, &progress);
        println!(
            "Run complete — the checkpoint records '{}' as finished; point the next run \
             at another corpus.",
            corpus.root
        );
    }
}

/// Save the weights with the corpus position in the header, then the log rows,
/// so the log never runs ahead of the checkpoint.
impl Hierarchical {
    /// Save the run's checkpoint with its `progress`, then report it.
    fn save_pretrain(&mut self, state: &mut TrainingState, progress: &PretrainProgress) {
        self.progress.set(progress);
        match self.save(state.save_path()) {
            Ok(()) => {
                state.flush_log();
                println!("saved -> {}", state.save_path());
                for line in state.pretrain_report(&self.seen) {
                    println!("{line}");
                }
            }
            Err(e) => eprintln!("save failed: {e}"),
        }
    }
}
