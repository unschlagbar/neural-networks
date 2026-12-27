//! GPU training loop for the hierarchical model.

use std::time::Instant;


use crate::data::batches::ChunkedWordDataSet;
use crate::checkpoint::AsyncSaver;
use crate::config::{
    AUDIO_STAGE_LR, BATCH_SIZE, CARRY_WINDOW_STATE, CHUNK_BYTES, EPOCHS, GRAD_CLIP_NORM, LOG_EVERY,
    LR, MAX_WINDOW_TOKENS, MIN_WORDS_PER_SEQ, TRAIN_DATA, WORDS_PER_SEQ, tiny,
};
use crate::cpu::optim::AdamCfg;
use crate::gpu::Gpu;
use crate::gpu::audio_train::AudioPretrain;
use crate::checkpoint::Layout;
use crate::gpu::hierarchical::{Hierarchical, ModelCfg};
use crate::pretrain::tiny::{Bench, TinyValidate};
use crate::pretrain::progress::{Corpus, PretrainProgress, Resume};
use crate::tokenizer_utf8::Utf8Tokenizer;
use crate::pretrain::state::TrainingState;

/// What a GPU pretraining run trains on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    /// `TRAIN_DATA` (mode `hg`).
    Text,
    /// The stage after text pretraining: the same loop, with audio windows
    /// among the text ones (`AudioPretrain`) and the backbone at the constant
    /// `AUDIO_STAGE_LR`, on a copy `<model>_audio` of the model (mode `hga`).
    Audio,
    /// The TinyStories bench (mode `hgt`, `gpu::tiny`): the `tiny::MODEL`
    /// trained on `tiny::TRAIN`, fully validated at the end.
    Tiny,
}

/// GPU pretraining (modes `hg`, `hga`, `hgt`) of the checkpoint at `model_path`.
pub struct GpuPretrain<'a> {
    pub model_path: &'a str,
    pub stage: Stage,
}

impl<'a> GpuPretrain<'a> {
    pub fn new(model_path: &'a str, stage: Stage) -> Self {
        Self { model_path, stage }
    }

    /// The checkpoint the run trains: the audio stage works on a copy
    /// `<model>_audio`, made on its first run. `None` if the copy failed.
    fn checkpoint_path(&self) -> Option<String> {
        let model_path = self.model_path;
        if self.stage != Stage::Audio {
            return Some(model_path.to_string());
        }
        let stage_path = format!("{model_path}_audio");
        if !std::path::Path::new(&stage_path).exists() {
            println!("Copying '{model_path}' to '{stage_path}' for the audio stage.");
            if let Err(e) = std::fs::copy(model_path, &stage_path) {
                eprintln!("Cannot copy '{model_path}' to '{stage_path}': {e}");
                return None;
            }
        }
        Some(stage_path)
    }

    /// The architecture a fresh model of this stage gets.
    fn configured(&self, vocab: usize, w_token: usize) -> (ModelCfg, Layout) {
        if self.stage == Stage::Tiny {
            return tiny::MODEL.model(vocab, w_token);
        }
        let cfg = ModelCfg::configured(vocab, w_token);
        let layout = if crate::config::KRON_BACKBONE {
            Layout::kron_backbone(&cfg)
        } else {
            Layout::standard(&cfg)
        };
        (cfg, layout)
    }

    pub fn run(&self) {
        let audio = self.stage == Stage::Audio;
        let is_tiny = self.stage == Stage::Tiny;
        let Some(stage_path) = self.checkpoint_path() else {
            return;
        };
        let model_path = stage_path.as_str();
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("No CUDA GPU available ({e}). Use 'h' for the CPU trainer.");
                return;
            }
        };

        let tokenizer = Utf8Tokenizer::new();
        let vocab = tokenizer.vocab_size();
        let w_token = tokenizer.w_token() as usize;

        let (cfg, layout) = self.configured(vocab, w_token);
        let (lr, batch_size, words_per_seq, epochs) = if is_tiny {
            (tiny::LR, tiny::BATCH_SIZE, tiny::WORDS_PER_SEQ, tiny::EPOCHS)
        } else {
            (LR, BATCH_SIZE, WORDS_PER_SEQ, EPOCHS)
        };

        let (mut model, loaded) = match Hierarchical::load(&gpu, model_path, w_token) {
            Ok(m) => {
                println!(
                    "Loaded GPU hierarchical model from '{model_path}' (step {}).",
                    m.step_count
                );
                println!("Trained on so far:");
                print!("{}", m.seen.report());
                (m, true)
            }
            Err(e) => {
                println!("Could not load '{model_path}' ({e}) — creating new GPU model.");
                (Hierarchical::with_layout(&gpu, cfg, layout), false)
            }
        };
        if model.cfg != cfg {
            eprintln!(
                "WARNING: checkpoint architecture {:?} differs from the configured {:?} — \
                 continuing with the checkpoint's.",
                model.cfg, cfg
            );
        }

        // A TinyStories model's frames fit on the device many times over; offloading them
        // only costs PCIe time.
        if is_tiny {
            model.set_offload(&gpu, false);
        }
        let cursor = model.progress.get::<PretrainProgress>();
        let resume = Resume::new(cursor.as_ref(), epochs);
        let corpus_root = if is_tiny {
            tiny::TRAIN.to_string()
        } else {
            resume.corpus_root(TRAIN_DATA)
        };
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
        let mut bench = if is_tiny {
            match Bench::open(model_path) {
                Ok(b) => Some(b),
                Err(e) => {
                    eprintln!("Cannot set up the TinyStories validation: {e}");
                    std::process::exit(1);
                }
            }
        } else {
            None
        };
        println!(
            "Training on GPU: {epochs} epochs, LR={lr}, batch={batch_size} windows of \
             {words_per_seq} words, log every {LOG_EVERY} steps"
        );
        println!("Model: {}", model.describe());

        let mut state = TrainingState::from_step(model.step_count);
        state.lr = lr;
        state.batch_size = batch_size;
        let mut opt = AdamCfg::new(lr, crate::config::BACKBONE_WEIGHT_DECAY).for_batch(batch_size);
        if is_tiny {
            opt.beta2 = tiny::BETA2;
        }
        if loaded {
            match model.resume_moments(&gpu, model_path) {
                Some(t) => opt.t = t,
                None => {
                    state.schedule = crate::pretrain::state::LrSchedule::pretrain_resumed(model.step_count)
                }
            }
        }
        if is_tiny {
            state.schedule.warmup_windows = tiny::WARMUP_WINDOWS;
            state.schedule.decay_floor = tiny::FINAL_LR_SCALE;
        }
        state.init_log(model_path, &["word_loss", "grad_norm"]);
        state.set_defer_log_flush(true);
        let mut saver = AsyncSaver::default();
        let mut capture = crate::gpu::profile::Capture::from_env();
        let mut audio = if audio {
            let a = AudioPretrain::open(&gpu, model_path, model.cfg.hc);
            if a.is_none() {
                eprintln!("The audio stage needs an audio encoder; nothing to train.");
                return;
            }
            a
        } else {
            None
        };
        let mut text_windows = 0usize;

        model.set_stateful(CARRY_WINDOW_STATE);

        let start = resume.start(&corpus);
        let mut progress = start.progress;
        let start_epoch = progress.epoch;
        let start_file = start.file;
        let start_done = progress.done;
        if start_epoch > epochs {
            return;
        }

        'run: for epoch in start_epoch..=epochs {
            println!("── Epoch {epoch} ───────────────────────────────────────");
            let epoch_start = Instant::now();
            // Only the resumed epoch resumes mid-corpus; later epochs run whole.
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
                    words_per_seq,
                    MIN_WORDS_PER_SEQ,
                    MAX_WINDOW_TOKENS,
                    CHUNK_BYTES,
                );
                // Only the file the run stopped inside skips; the rest run whole.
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
                if let Some(b) = bench.as_mut() {
                    b.start_at(epoch, total, skip);
                    // The run's last optimizer step, where the decay reaches its floor.
                    state.schedule.decay_end = b.target() / batch_size * batch_size;
                }

                let mut tokens_since_print = 0;
                let mut time = Instant::now();
                data.rewind();

                while let Some(chunk) = data.next_chunk() {
                    if skip >= chunk.len() {
                        skip -= chunk.len();
                        continue;
                    }
                    let mut ran_prev = false;
                    for batch in chunk.iter().skip(skip) {
                        if is_tiny && tiny::WINDOWS > 0 && state.step >= tiny::WINDOWS {
                            break 'run;
                        }
                        progress.done += 1;

                        // The dataset speaks u16 / Range; the model takes usize / (start, end).
                        let tokens: Vec<usize> = batch.tokens.iter().map(|&t| t as usize).collect();
                        let words = &batch.words;
                        if words.len() < 2 {
                            ran_prev = false;
                            continue; // no decoded word in this window
                        }
                        model.set_continues(batch.continues && ran_prev);
                        model.set_doc_starts(&batch.doc_starts);
                        ran_prev = true;

                        if let Some(c) = capture.as_mut() {
                            c.before_window(&gpu);
                        }
                        let loss = model.forward_backward(&gpu, &tokens, words);
                        text_windows += 1;
                        if let Some(a) = audio.as_mut().filter(|_| AudioPretrain::due(text_windows)) {
                            a.window(&gpu, &mut model);
                        }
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
                            opt.lr = if audio.is_some() { AUDIO_STAGE_LR } else { lr };
                            opt.t += 1;
                            let batch = batch_size as f32;
                            model.clip_grad_norm(&gpu, GRAD_CLIP_NORM * batch);
                            state.log_metric("grad_norm", model.grad_norm(&gpu) / batch);
                            model.step(&gpu, &opt);
                            if let Some(b) = bench.as_mut()
                                && state.step >= b.last_step + tiny::VAL_EVERY
                            {
                                b.validate(&gpu, &mut model, state.step);
                                ran_prev = false;
                            }
                        }
                        model.step_count = state.step;
                        if let Some(c) = capture.as_mut() {
                            c.after_window(&gpu);
                        }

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
                            if let Some(line) = audio.as_mut().and_then(AudioPretrain::report) {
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
                            let mut report = state.pretrain_report(&model.seen);
                            if let Some(b) = bench.as_ref() {
                                report.push(b.progress_line(epoch, progress.done));
                            }
                            model.queue_save(&gpu, &mut saver, state.save_path(), report);
                        }
                    }
                    skip = 0;
                }
                progress.files_done = file_index + 1;
                progress.file = corpus.name_of(file_index + 1);
                progress.done = 0;
                progress.windows = 0;
            } // files

            println!("Epoch {epoch} took {:.1?}", epoch_start.elapsed());
            progress.epoch = epoch + 1;
            progress.files_done = 0;
            progress.file = corpus.name_of(0);
            progress.done = 0;
        }

        if let Some(a) = audio.as_mut() {
            a.save(&gpu);
        }
        model.progress.set(&progress);
        state.flush_log();
        let report = state.pretrain_report(&model.seen);
        model.queue_save(&gpu, &mut saver, state.save_path(), report);
        if !saver.wait() {
            eprintln!("final save failed");
        }
        if let Some(b) = bench.as_ref() {
            println!("Bench run done at step {}: {}", state.step, b.summary());
            TinyValidate::new(model_path).full(&gpu, &mut model, state.step);
            println!("Any saved checkpoint: mode 'hvt' runs this full validation.");
            return;
        }
        println!(
            "Run complete — the checkpoint records '{}' as finished; point the next run \
             at another corpus.",
            corpus.root
        );
    }
}
